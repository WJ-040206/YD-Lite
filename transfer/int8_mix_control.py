#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""INT8 混合精度选层对照实验（回应审稿：探针选层是否优于等预算替代方案）。

模型：prune_M_rev（最终部署配置，rgb 0.5 / ir 0.3）。变体共享同一 500 帧校准：
  probe     : P2 通路(6,38) + 检测头(48)（= 论文 mix-A，探针选层，复测基线）
  rand_s1   : 随机层索引（seed 101，排除 6/38），卷积数与 probe 尽量相等 + 检测头
  rand_s2   : 随机层索引（seed 202，同上）
  head_only : 仅检测头(48)
  p2_only   : 仅 P2 通路(6,38)
输出：runs/quant/int8_mix/ctrl_<variant>_metrics.json + ctrl_summary.json
"""
import json
import random
import re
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
from export_bench import MotionFrontEnd, EngineLike, bench  # noqa: E402
from prune_finetune import prune_safe_zone  # noqa: E402

WEIGHTS = 'runs/prune/prune_M_rev_s1/weights/best.pt'
ONNX = ROOT / 'runs/quant/prune_M_rev_s1/prune_M_rev_s1.onnx'
RGB_R, IR_R = 0.5, 0.3
OUT_DIR = ROOT / 'runs' / 'quant' / 'int8_mix'
PROBE_SET = [6, 38, 48]
CALIB_FRAMES = 500

import tensorrt as trt  # noqa: E402


def convs_per_layer(net):
    counts = {}
    for i in range(net.num_layers):
        layer = net.get_layer(i)
        if layer.type != trt.LayerType.CONVOLUTION:
            continue
        m = re.search(r'/layers\.(\d+)/', layer.name)
        if m:
            idx = int(m.group(1))
            counts[idx] = counts.get(idx, 0) + 1
    return counts


def make_variants(counts):
    target = sum(counts.get(i, 0) for i in PROBE_SET)
    head = counts.get(48, 0)
    variants = {'probe': PROBE_SET}
    pool = [i for i in sorted(counts) if i not in (6, 38) and counts[i] > 0 and i != 48]
    for tag, sd in (('rand_s1', 101), ('rand_s2', 202)):
        rng = random.Random(sd)
        cand = pool.copy()
        rng.shuffle(cand)
        chosen, total = [], 0
        for i in cand:
            chosen.append(i)
            total += counts[i]
            if total >= target - head:
                break
        variants[tag] = chosen + [48]
    variants['head_only'] = [48]
    variants['p2_only'] = [6, 38]
    return variants, target


def main():
    cfg = load_config('configs/mpdet26_v2.yaml')
    device = torch.device('cuda')
    imgsz = cfg['data']['imgsz']
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    logger = trt.Logger(trt.Logger.WARNING)

    model = _build_model(cfg, 'weights/teacher_s0.pt', torch.device('cpu')).float()
    sd = torch.load(ROOT / WEIGHTS, map_location='cpu', weights_only=False)
    example = torch.randn(1, 12, imgsz, imgsz)
    prune_safe_zone(model, 1.0, example, rgb_ratio=RGB_R, ir_ratio=IR_R)
    model.load_state_dict(sd['model_state'], strict=True)
    model = model.to(device).eval()
    frontend = MotionFrontEnd(model)

    onnx_bytes = ONNX.read_bytes()
    tmp_net = trt.Builder(logger).create_network()
    tmp_parser = trt.OnnxParser(tmp_net, logger)
    assert tmp_parser.parse(onnx_bytes), 'ONNX parse failed'
    counts = convs_per_layer(tmp_net)
    variants, target = make_variants(counts)
    print(f'[ctrl] probe 目标卷积数: {target}', flush=True)
    for k, v in variants.items():
        n = sum(counts.get(i, 0) for i in v)
        print(f'[ctrl] {k}: layers={v} convs={n}', flush=True)

    idx_c = SequenceIndex(cfg['data']['root'], split='val')
    stems = idx_c.all_stems()[::max(1, len(idx_c.all_stems()) // CALIB_FRAMES)]
    root = Path(cfg['data']['root'])
    cache = OUT_DIR / 'calib_v2_500.cache'

    summary = {}
    for tag, layers in variants.items():
        keep = [f'/layers.{i}/' for i in layers]
        builder = trt.Builder(logger)
        net = builder.create_network()
        parser = trt.OnnxParser(net, logger)
        assert parser.parse(onnx_bytes), 'ONNX parse failed'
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
        print(f'[ctrl] {tag}: engine built ({time.time()-t0:.0f}s, '
              f'{eng_mb}MB, FP16 convs={n_keep})', flush=True)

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
        metrics = {'variant': tag, 'keep_layers': layers, 'fp16_convs': n_keep,
                   'engine_MB': eng_mb, 'latency_ms': lat,
                   'val_AP50': res['val'], 'test_AP50': res['test']}
        with open(OUT_DIR / f'ctrl_{tag}_metrics.json', 'w') as f:
            json.dump(metrics, f, indent=1, ensure_ascii=False)
        summary[tag] = metrics
        print(f'[ctrl] {tag}: val={res["val"]:.4f} test={res["test"]:.4f} '
              f'{lat}ms', flush=True)
        with open(OUT_DIR / 'ctrl_summary.json', 'w') as f:
            json.dump(summary, f, indent=1, ensure_ascii=False)
    print('[done] ALL DONE', flush=True)


if __name__ == '__main__':
    main()
