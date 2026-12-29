#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""最终模型选层对照（M2 完全通过版）：Prune-M-rev（29.8%）真机结构。

变体（同 868 帧验证集校准、同一构建流程）：
  probe[6,38,48]×3, rand_s1[26,4,32,48]×3, rand_s2[47,4,9,10,48]×1,
  head_only[48]×1, p2_only[6,38]×1
记录：val/test AP50 + AP50:95、FP16 卷积数、引擎精确字节、延迟、构建秒数。
"""
import json
import sys
import time
from pathlib import Path

import torch

FILE = Path(__file__).resolve()
ROOT = FILE.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(FILE.parent))

from train_mpdet26 import load_config, _build_model  # noqa: E402
from mpdet_utils.datasets import SequenceIndex, load_img12  # noqa: E402
from val_mpdet26 import evaluate  # noqa: E402
from export_bench import MotionFrontEnd, EngineLike, bench  # noqa: E402
from prune_finetune import prune_safe_zone  # noqa: E402

import tensorrt as trt  # noqa: E402

WEIGHTS = 'runs/prune/prune_M_rev/weights/best.pt'
ONNX = ROOT / 'runs/quant/prune_M_rev/prune_M_rev.onnx'
OUT_DIR = ROOT / 'runs/quant' / 'int8_mix'
CALIB_FRAMES = 500

BUILDS = [
    ('ctrlF_probe', [6, 38, 48]),
    ('ctrlF_probe_r2', [6, 38, 48]),
    ('ctrlF_probe_r3', [6, 38, 48]),
    ('ctrlF_rand_s1', [26, 4, 32, 48]),
    ('ctrlF_rand_s1_r2', [26, 4, 32, 48]),
    ('ctrlF_rand_s1_r3', [26, 4, 32, 48]),
    ('ctrlF_rand_s2', [47, 4, 9, 10, 48]),
    ('ctrlF_head_only', [48]),
    ('ctrlF_p2_only', [6, 38]),
]


def main():
    cfg = load_config('configs/mpdet26_v2.yaml')
    device = torch.device('cuda')
    imgsz = cfg['data']['imgsz']
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    logger = trt.Logger(trt.Logger.WARNING)

    model = _build_model(cfg, 'weights/teacher_s0.pt', torch.device('cpu')).float()
    sd = torch.load(ROOT / WEIGHTS, map_location='cpu', weights_only=False)
    example = torch.randn(1, 12, imgsz, imgsz)
    prune_safe_zone(model, 1.0, example, rgb_ratio=0.5, ir_ratio=0.3)
    missing, unexpected = model.load_state_dict(sd['model_state'], strict=False)
    assert not missing and not unexpected, f'结构不匹配: {missing[:3]} {unexpected[:3]}'
    print('[ctrlF] 结构校验通过 (4258115)', flush=True)
    model = model.to(device).eval()
    frontend = MotionFrontEnd(model)
    onnx_bytes = ONNX.read_bytes()

    idx_c = SequenceIndex(cfg['data']['root'], split='val')
    stems = idx_c.all_stems()[::max(1, len(idx_c.all_stems()) // CALIB_FRAMES)]
    root = Path(cfg['data']['root'])
    cache = OUT_DIR / 'calib_v2_500.cache'

    def eval_engine(eng_bytes):
        runtime = trt.Runtime(logger)
        engine = runtime.deserialize_cuda_engine(eng_bytes)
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
            ap50, ap5095, _ = evaluate(eng, SequenceIndex(cfg['data']['root'],
                                                          split=split),
                                       cfg['data']['root'], imgsz, device)
            res[split] = {'ap50': round(float(ap50), 4),
                          'ap50_95': round(float(ap5095), 4)}
        return lat, res

    for tag, layers in BUILDS:
        keep = [f'/layers.{i}/' for i in layers]
        builder = trt.Builder(logger)
        net = builder.create_network()
        parser = trt.OnnxParser(net, logger)
        assert parser.parse(onnx_bytes)
        n_keep = 0
        for i in range(net.num_layers):
            layer = net.get_layer(i)
            if layer.type != trt.LayerType.CONVOLUTION:
                continue
            if any(k in layer.name for k in keep):
                layer.precision = trt.DataType.HALF
                for j in range(layer.num_outputs):
                    layer.set_output_type(j, trt.DataType.HALF)
                n_keep += 1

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

        cb = builder.create_builder_config()
        cb.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 4 << 30)
        cb.set_flag(trt.BuilderFlag.FP16)
        cb.set_flag(trt.BuilderFlag.INT8)
        if hasattr(trt.BuilderFlag, 'OBEY_PRECISION_CONSTRAINTS'):
            cb.set_flag(trt.BuilderFlag.OBEY_PRECISION_CONSTRAINTS)
        cb.int8_calibrator = Calib()

        t0 = time.time()
        eb = builder.build_serialized_network(net, cb)
        eng_path = OUT_DIR / f'{tag}.engine'
        eng_path.write_bytes(eb)
        eng_bytes = eng_path.stat().st_size
        lat, res = eval_engine(eb)
        metrics = {'variant': tag, 'keep_layers': layers, 'fp16_convs': n_keep,
                   'engine_bytes': eng_bytes, 'build_seconds': round(time.time() - t0),
                   'latency_ms': lat,
                   'val_AP50': res['val']['ap50'], 'val_AP50_95': res['val']['ap50_95'],
                   'test_AP50': res['test']['ap50'], 'test_AP50_95': res['test']['ap50_95']}
        (OUT_DIR / f'{tag}_metrics.json').write_text(
            json.dumps(metrics, indent=1, ensure_ascii=False))
        print(f'[ctrlF] {tag}: {eng_bytes}B ({time.time()-t0:.0f}s) '
              f'val={res["val"]["ap50"]:.4f}/{res["val"]["ap50_95"]:.4f} '
              f'test={res["test"]["ap50"]:.4f}/{res["test"]["ap50_95"]:.4f} '
              f'{lat}ms', flush=True)
    print('[done] ALL DONE', flush=True)


if __name__ == '__main__':
    main()
