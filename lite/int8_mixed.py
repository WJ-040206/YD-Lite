#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
MPDet-Lite S4b：INT8 混合精度量化（prune_M）
==============================================
变体：
  v1: 纯 INT8（entropy 校准，500 帧）——改进版 PTQ 基线
  v2: INT8 + P2 通路(6,38)与检测头(48) 保留 FP16
  v3: INT8 + P2 通路(6,38)、检测头(48)、MEM-Fusion(27,28,29) 保留 FP16

用法：
    python -u lite/int8_mixed.py --mode v1
输出：runs/quant/int8_mix/<mode>.engine + metrics.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

FILE = Path(__file__).resolve()
ROOT = FILE.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(FILE.parent))

from train_mpdet26 import load_config, _build_model  # noqa: E402
from mpdet_utils.datasets import SequenceIndex, load_img12  # noqa: E402
from val_mpdet26 import evaluate  # noqa: E402
from export_bench import ExportWrap, MotionFrontEnd, EngineLike, bench  # noqa: E402

ONNX = ROOT / 'runs' / 'quant' / 'prune_M' / 'prune_M.onnx'
FP16_KEEP = {
    'v1': [],
    'v2': ['/layers.6/', '/layers.38/', '/layers.48/'],
    'v3': ['/layers.6/', '/layers.38/', '/layers.48/',
           '/layers.27/', '/layers.28/', '/layers.29/'],
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', default='v1', choices=list(FP16_KEEP))
    ap.add_argument('--calib_frames', type=int, default=500)
    ap.add_argument('--weights',
                    default='runs/prune/prune_M/weights/best.pt')
    ap.add_argument('--onnx', default=None,
                    help='ONNX 路径（默认取 runs/quant/prune_M/prune_M.onnx）')
    ap.add_argument('--tag', default='pruneM', help='输出文件命名前缀')
    ap.add_argument('--rgb_ratio', type=float, default=None)
    ap.add_argument('--ir_ratio', type=float, default=None)
    args = ap.parse_args()

    cfg = load_config('configs/mpdet26_v2.yaml')
    device = torch.device('cuda')
    imgsz = cfg['data']['imgsz']
    out_dir = ROOT / 'runs' / 'quant' / 'int8_mix'
    out_dir.mkdir(parents=True, exist_ok=True)

    model = _build_model(cfg, 'weights/teacher_s0.pt', torch.device('cpu')).float()
    sd = torch.load(ROOT / args.weights, map_location='cpu', weights_only=False)
    # 复现剪枝结构后载入（与 export_bench 相同流程）
    from prune_finetune import prune_safe_zone
    example = torch.randn(1, 12, imgsz, imgsz)
    prune_safe_zone(model, 1.0, example,
                    rgb_ratio=args.rgb_ratio, ir_ratio=args.ir_ratio)
    model.load_state_dict(sd['model_state'], strict=True)
    model = model.to(device).eval()
    frontend = MotionFrontEnd(model)

    import tensorrt as trt
    logger = trt.Logger(trt.Logger.WARNING)

    idx_c = SequenceIndex(cfg['data']['root'], split='val')
    stems = idx_c.all_stems()[::max(1, len(idx_c.all_stems())
                                  // args.calib_frames)]
    root = Path(cfg['data']['root'])
    cache = out_dir / f'calib_{args.mode}.cache'

    class Calib(trt.IInt8EntropyCalibrator2):
        def __init__(self):
            super().__init__()
            self.pos = 0

        def get_batch_size(self):
            return 1

        def get_batch(self, names):
            if self.pos >= len(stems):
                return None
            img12, _ = load_img12(root, idx_c.scenes, stems[self.pos], imgsz)
            self.pos += 1
            img12 = img12.unsqueeze(0).to(device)
            with torch.no_grad():
                g = frontend(img12)
                self._buf = torch.cat([img12[:, 0:3], img12[:, 3:6], g],
                                      dim=1).contiguous()
            return [int(self._buf.data_ptr())]

        def read_calibration_cache(self):
            return cache.read_bytes() if cache.exists() else None

        def write_calibration_cache(self, c):
            cache.write_bytes(c)

    onnx_path = Path(args.onnx) if args.onnx else ONNX

    builder = trt.Builder(logger)
    net = builder.create_network()
    parser = trt.OnnxParser(net, logger)
    if not parser.parse(onnx_path.read_bytes()):
        raise RuntimeError('ONNX 解析失败')

    keep = FP16_KEEP[args.mode]
    n_keep = 0
    for i in range(net.num_layers):
        layer = net.get_layer(i)
        # 只对卷积层强制 FP16（常量/变换层强制会报类型错误）
        if layer.type != trt.LayerType.CONVOLUTION:
            continue
        if any(k in layer.name for k in keep):
            layer.precision = trt.DataType.HALF
            for j in range(layer.num_outputs):
                layer.set_output_type(j, trt.DataType.HALF)
            n_keep += 1
    print(f'[int8] 模式 {args.mode}: 保留 FP16 的层 {n_keep} 个', flush=True)

    cb = builder.create_builder_config()
    cb.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 4 << 30)
    cb.set_flag(trt.BuilderFlag.FP16)
    cb.set_flag(trt.BuilderFlag.INT8)
    if keep and hasattr(trt.BuilderFlag, 'OBEY_PRECISION_CONSTRAINTS'):
        cb.set_flag(trt.BuilderFlag.OBEY_PRECISION_CONSTRAINTS)
    cb.int8_calibrator = Calib()

    t0 = time.time()
    eb = builder.build_serialized_network(net, cb)
    (out_dir / f'{args.tag}_{args.mode}.engine').write_bytes(eb)
    print(f'[int8] 引擎构建完成 ({time.time()-t0:.0f}s)', flush=True)

    runtime = trt.Runtime(logger)
    engine = runtime.deserialize_cuda_engine(eb)
    ctx = engine.create_execution_context()
    d_in = torch.empty(1, 7, imgsz, imgsz, device=device)
    d_out = torch.empty(1, 300, 6, device=device)
    ctx.set_tensor_address('img7', int(d_in.data_ptr()))
    ctx.set_tensor_address('dets', int(d_out.data_ptr()))

    def infer7(t):
        d_in.copy_(t)
        torch.cuda.synchronize()
        ctx.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        torch.cuda.synchronize()
        return d_out.cpu().numpy().copy()

    lat = round(bench(infer7, torch.randn(1, 7, imgsz, imgsz, device=device)), 3)
    eng = EngineLike(infer7, frontend, device)
    res = {}
    for split in ('val', 'test'):
        ap50, _, _ = evaluate(eng, SequenceIndex(cfg['data']['root'],
                                                 split=split),
                              cfg['data']['root'], imgsz, device)
        res[split] = round(ap50, 4)
        print(f'[int8] {args.mode} {split}: AP50={ap50:.4f}', flush=True)

    metrics = {'mode': args.mode, 'tag': args.tag, 'fp16_keep_layers': n_keep,
               'latency_ms': lat, 'val_AP50': res['val'], 'test_AP50': res['test']}
    with open(out_dir / f'{args.tag}_{args.mode}_metrics.json', 'w') as f:
        json.dump(metrics, f, indent=1, ensure_ascii=False)
    print(f'[done] {json.dumps(metrics, ensure_ascii=False)}', flush=True)
    print('[done] ALL DONE', flush=True)


if __name__ == '__main__':
    main()

