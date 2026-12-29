#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""选层对照补评与重复构建：
1) 对 ctrl_probe/rand_s1/rand_s2/head_only/p2_only 五个引擎补评 AP50:95；
2) probe 与 rand_s1 各再构建 2 次（r2/r3），量化同配置构建噪声，
   检验 probe-rand 的 0.4-0.5 分差是否超过构建噪声。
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

WEIGHTS = 'runs/prune/prune_M_rev_s1/weights/best.pt'
ONNX = ROOT / 'runs/quant/prune_M_rev_s1/prune_M_rev_s1.onnx'
OUT_DIR = ROOT / 'runs' / 'quant' / 'int8_mix'
KEEP = {'probe': [6, 38, 48], 'rand_s1': [26, 4, 32, 48]}
CALIB_FRAMES = 500


def main():
    cfg = load_config('configs/mpdet26_v2.yaml')
    device = torch.device('cuda')
    imgsz = cfg['data']['imgsz']
    logger = trt.Logger(trt.Logger.WARNING)

    model = _build_model(cfg, 'weights/teacher_s0.pt', torch.device('cpu')).float()
    sd = torch.load(ROOT / WEIGHTS, map_location='cpu', weights_only=False)
    example = torch.randn(1, 12, imgsz, imgsz)
    prune_safe_zone(model, 1.0, example, rgb_ratio=0.5, ir_ratio=0.3)
    model.load_state_dict(sd['model_state'], strict=True)
    model = model.to(device).eval()
    frontend = MotionFrontEnd(model)
    onnx_bytes = ONNX.read_bytes()

    def make_ctx(engine_bytes):
        runtime = trt.Runtime(logger)
        engine = runtime.deserialize_cuda_engine(engine_bytes)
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
        return infer7

    def eval_engine(path):
        infer7 = make_ctx(Path(path).read_bytes())
        eng = EngineLike(infer7, frontend, device)
        res = {}
        for split in ('val', 'test'):
            ap50, ap5095, _ = evaluate(eng, SequenceIndex(cfg['data']['root'],
                                                          split=split),
                                       cfg['data']['root'], imgsz, device)
            res[split] = {'ap50': round(float(ap50), 4),
                          'ap50_95': round(float(ap5095), 4)}
        return res

    # ---- Part 1: AP50:95 for the 5 ctrl engines ----
    for tag in ('probe', 'rand_s1', 'rand_s2', 'head_only', 'p2_only'):
        mj = OUT_DIR / f'ctrl_{tag}_metrics.json'
        m = json.loads(mj.read_text())
        res = eval_engine(OUT_DIR / f'ctrl_{tag}.engine')
        m['val_AP50_95'] = res['val']['ap50_95']
        m['test_AP50_95'] = res['test']['ap50_95']
        m['val_AP50_check'] = res['val']['ap50']
        m['test_AP50_check'] = res['test']['ap50']
        mj.write_text(json.dumps(m, indent=1, ensure_ascii=False))
        print(f'[ap5095] {tag}: val {res["val"]}, test {res["test"]}', flush=True)

    # ---- Part 2: repeat builds (probe, rand_s1) x (r2, r3) ----
    idx_c = SequenceIndex(cfg['data']['root'], split='val')
    stems = idx_c.all_stems()[::max(1, len(idx_c.all_stems()) // CALIB_FRAMES)]
    root = Path(cfg['data']['root'])
    cache = OUT_DIR / 'calib_v2_500.cache'

    for variant, layers in KEEP.items():
        keep = [f'/layers.{i}/' for i in layers]
        for rep in (2, 3):
            tag = f'{variant}_r{rep}'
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
            eng_path = OUT_DIR / f'ctrl_{tag}.engine'
            eng_path.write_bytes(eb)
            eng_mb = round(eng_path.stat().st_size / 1e6, 1)
            res = eval_engine(eng_path)
            metrics = {'variant': tag, 'keep_layers': layers,
                       'fp16_convs': n_keep, 'engine_MB': eng_mb,
                       'build_seconds': round(time.time() - t0),
                       'val_AP50': res['val']['ap50'], 'val_AP50_95': res['val']['ap50_95'],
                       'test_AP50': res['test']['ap50'], 'test_AP50_95': res['test']['ap50_95']}
            (OUT_DIR / f'ctrl_{tag}_metrics.json').write_text(
                json.dumps(metrics, indent=1, ensure_ascii=False))
            print(f'[repeat] {tag}: {eng_mb}MB val={res["val"]} test={res["test"]}',
                  flush=True)

    # 校准缓存哈希归档
    import hashlib
    h = hashlib.md5(cache.read_bytes()).hexdigest() if cache.exists() else 'N/A'
    (OUT_DIR / 'ctrl_calib_cache.md5').write_text(h + '\n')
    print(f'[done] calib cache md5: {h}', flush=True)
    print('[done] ALL DONE', flush=True)


if __name__ == '__main__':
    main()
