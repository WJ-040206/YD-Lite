#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
MPDet-Lite S4：ONNX / TensorRT 导出、延迟与精度验证（拆分部署版）
====================================================================
部署拆分（论证见论文）：运动分支（GMC 相位相关 FFT + 三帧差分 + Mamba 提纯）
含 ONNX 不支持的算子（fft_rfft2 / mamba_ssm 自定义 kernel），且其参数仅占
0.2%，部署时作为前置预处理（CPU/OpenCV，与 GPU 主网络异步并行）。

本脚本导出的主网络输入为 7 通道 [RGB_t(3) | IR_t(3) | 运动引导场(1)]，
绕过原模型的 0~3 层（InputSplitter/TriFrameMotion/MotionMamba26/
ModalitySelector），手动重放 4~末层前向。

用法：
    python -u lite/export_bench.py --tag prune_M --scale 1.0 \
        --weights runs/prune/prune_M/weights/best.pt --int8
    python -u lite/export_bench.py --tag baseline --scale 0 \
        --weights weights/teacher_s0.pt --int8
输出：runs/quant/<tag>/ 下的 onnx/engine 与 metrics.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

FILE = Path(__file__).resolve()
ROOT = FILE.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(FILE.parent))

from train_mpdet26 import load_config, _build_model  # noqa: E402
from mpdet_utils.datasets import SequenceIndex, load_img12  # noqa: E402
from val_mpdet26 import evaluate  # noqa: E402
from prune_finetune import prune_safe_zone  # noqa: E402


class MotionFrontEnd:
    """运动分支前端：img12 [B,12,H,W] → 运动引导场 [B,1,H,W]（部署时跑 CPU）。"""
    def __init__(self, model):
        self.splitter, self.tri, self.mamba = (model.model[0], model.model[1],
                                               model.model[2])

    @torch.no_grad()
    def __call__(self, img12):
        parts = self.splitter(img12)
        motion = self.tri(parts)
        return self.mamba(motion)


class ExportWrap(nn.Module):
    """主网络包装器：7 通道输入 [RGB|IR|guide]，手动重放 4~末层。"""
    def __init__(self, model):
        super().__init__()
        self.layers = model.model
        self.n = len(model.model)

    def forward(self, x7):
        rgb, ir, guide = x7[:, 0:3], x7[:, 3:6], x7[:, 6:7]
        outs = {2: guide, 3: rgb, 15: ir}   # 被引用层号的固定映射
        x = None
        for i in range(4, self.n):
            if i == 15:
                continue            # ModalitySelector(IR)，已由 outs[15]=ir 替代
            m = self.layers[i]
            f = m.f
            if i == 4:
                x = rgb
            elif i == 16:
                x = ir
            elif isinstance(f, int) and f == -1:
                pass            # x 沿用上一层输出
            elif isinstance(f, int):
                x = outs[f]
            else:               # 列表输入（Concat / MEMFusion / Detect）
                x = [outs[i - 1] if j == -1 else outs[j] for j in f]
            x = m(x)
            outs[i] = x
        return x[0] if isinstance(x, (list, tuple)) else x


class EngineLike:
    """把引擎推理包装成 evaluate() 可用的模型接口（输入仍为 12 通道）。"""
    end2end = True

    def __init__(self, infer7, frontend, device):
        self.infer7 = infer7
        self.frontend = frontend
        self.device = device

    def __call__(self, img):
        with torch.no_grad():
            g = self.frontend(img)
            x7 = torch.cat([img[:, 0:3], img[:, 3:6], g], dim=1)
            y = self.infer7(x7)          # np [B,N,C]
        if isinstance(y, np.ndarray):
            y = torch.from_numpy(y).to(self.device)
        return (y,)


def bench(fn, x, iters=200):
    for _ in range(30):
        fn(x)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn(x)
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters * 1000


def build_model(cfg, args):
    model = _build_model(cfg, 'weights/teacher_s0.pt', torch.device('cpu')).float()
    if args.scale > 0:
        example = torch.randn(1, 12, cfg['data']['imgsz'], cfg['data']['imgsz'])
        prune_safe_zone(model, args.scale, example,
                        rgb_ratio=args.rgb_ratio, ir_ratio=args.ir_ratio)
    sd = torch.load(ROOT / args.weights, map_location='cpu', weights_only=False)
    model.load_state_dict(sd['model_state'] if 'model_state' in sd else sd,
                          strict=True)
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', required=True)
    ap.add_argument('--weights', required=True)
    ap.add_argument('--scale', type=float, default=0)
    ap.add_argument('--int8', action='store_true')
    ap.add_argument('--calib_frames', type=int, default=200)
    ap.add_argument('--rgb_ratio', type=float, default=None,
                    help='非对称剪枝：RGB 主干剪枝比例（默认按 scale）')
    ap.add_argument('--ir_ratio', type=float, default=None,
                    help='非对称剪枝：IR 主干剪枝比例（默认按 scale）')
    args = ap.parse_args()

    torch.manual_seed(0)
    cfg = load_config('configs/mpdet26_v2.yaml')
    device = torch.device('cuda')
    imgsz = cfg['data']['imgsz']
    out_dir = ROOT / 'runs' / 'quant' / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)

    model = build_model(cfg, args).to(device).eval()
    p = sum(q.numel() for q in model.parameters())
    frontend = MotionFrontEnd(model)
    wrap = ExportWrap(model)

    x12 = torch.randn(1, 12, imgsz, imgsz, device=device)
    with torch.no_grad():
        g = frontend(x12)
        x7 = torch.cat([x12[:, 0:3], x12[:, 3:6], g], dim=1)
        y_ref = wrap(x7)
        y_ref_np = y_ref.cpu().numpy()
    print(f'[s4] {args.tag}: params={p:,} 主网络输入 {tuple(x7.shape)} '
          f'输出 {y_ref_np.shape}', flush=True)
    results = {'tag': args.tag, 'params': p}

    # ---- 前端耗时（部署流水线分析用）----
    results['frontend_gpu_ms'] = round(bench(lambda v: frontend(v), x12), 3)
    cpu_fe = MotionFrontEnd(model.to('cpu'))
    x12c = x12.cpu()
    t0 = time.perf_counter()
    for _ in range(10):
        cpu_fe(x12c)
    results['frontend_cpu_ms'] = round((time.perf_counter() - t0) / 10 * 1000, 2)
    model.to(device)
    print(f'[s4] 运动前端: GPU {results["frontend_gpu_ms"]} ms | '
          f'CPU {results["frontend_cpu_ms"]} ms', flush=True)

    # ---- PyTorch 主网络 FP32/FP16 延迟 ----
    with torch.no_grad():
        results['torch_fp32_ms'] = round(bench(lambda v: wrap(v), x7), 3)
        wrap_h = wrap.half()
        results['torch_fp16_ms'] = round(bench(lambda v: wrap_h(v), x7.half()), 3)
        wrap.float()
    print(f'[s4] Torch FP32 {results["torch_fp32_ms"]} ms | '
          f'FP16 {results["torch_fp16_ms"]} ms', flush=True)

    # ---- ONNX 导出 ----
    onnx_path = out_dir / f'{args.tag}.onnx'
    torch.onnx.export(wrap, x7, str(onnx_path), opset_version=17,
                      input_names=['img7'], output_names=['dets'])
    print(f'[s4] ONNX 导出: {onnx_path.name}', flush=True)

    import onnxruntime as ort
    sess = ort.InferenceSession(str(onnx_path),
                                providers=['CUDAExecutionProvider'])
    ion = sess.get_inputs()[0].name

    def ort7(t):
        return sess.run(None, {ion: t.detach().float().cpu().numpy()})[0]

    diff = np.abs(ort7(x7) - y_ref_np).max()
    results['onnx_max_diff'] = float(diff)   # 含填充行，仅参考；以 AP 为准
    results['ort_cpu_ms'] = round(bench(ort7, x7), 3)  # CUDA EP 不可用时的 CPU 值
    print(f'[s4] ORT 偏差 {diff:.2e} | CPU {results["ort_cpu_ms"]} ms', flush=True)

    eng = EngineLike(ort7, frontend, device)
    idx_test = SequenceIndex(cfg['data']['root'], split='test')
    ap50, _, _ = evaluate(eng, idx_test, cfg['data']['root'], imgsz, device)
    results['ort_test_AP50'] = round(ap50, 4)
    print(f'[s4] ONNX test AP50={ap50:.4f}', flush=True)

    # ---- TensorRT ----
    import tensorrt as trt
    logger = trt.Logger(trt.Logger.WARNING)
    n_out = tuple(y_ref_np.shape)

    def make_calibrator():
        idx_c = SequenceIndex(cfg['data']['root'], split='val')
        stems = idx_c.all_stems()[::max(1, len(idx_c.all_stems())
                                      // args.calib_frames)]
        root = Path(cfg['data']['root'])
        cache = out_dir / 'calib.cache'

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
                    g7 = frontend(img12)
                    self._buf = torch.cat([img12[:, 0:3], img12[:, 3:6], g7],
                                          dim=1).contiguous()
                return [int(self._buf.data_ptr())]

            def read_calibration_cache(self):
                return cache.read_bytes() if cache.exists() else None

            def write_calibration_cache(self, c):
                cache.write_bytes(c)
        return Calib()

    def build_engine(mode):
        builder = trt.Builder(logger)
        net = builder.create_network()   # TRT 10+ 默认显式 batch，EXPLICIT_BATCH 已移除
        parser = trt.OnnxParser(net, logger)
        with open(onnx_path, 'rb') as f:
            if not parser.parse(f.read()):
                for i in range(parser.num_errors):
                    print(parser.get_error(i), flush=True)
                raise RuntimeError('ONNX 解析失败')
        cb = builder.create_builder_config()
        cb.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 4 << 30)
        cb.set_flag(trt.BuilderFlag.FP16)
        if mode == 'int8':
            cb.set_flag(trt.BuilderFlag.INT8)
            cb.int8_calibrator = make_calibrator()
        return builder.build_serialized_network(net, cb)

    def trt_infer7(eng_bytes):
        runtime = trt.Runtime(logger)
        engine = runtime.deserialize_cuda_engine(eng_bytes)
        ctx = engine.create_execution_context()
        d_in = torch.empty(1, 7, imgsz, imgsz, device=device)
        d_out = torch.empty(n_out, device=device)
        ctx.set_tensor_address('img7', int(d_in.data_ptr()))
        ctx.set_tensor_address('dets', int(d_out.data_ptr()))

        def infer(t):
            d_in.copy_(t)
            torch.cuda.synchronize()          # 等拷贝完成再让引擎读（流同步）
            ctx.execute_async_v3(torch.cuda.current_stream().cuda_stream)
            torch.cuda.synchronize()
            return d_out.cpu().numpy().copy()
        return infer

    for mode in (['fp16', 'int8'] if args.int8 else ['fp16']):
        t0 = time.time()
        eb = build_engine(mode)
        (out_dir / f'{args.tag}_{mode}.engine').write_bytes(eb)
        infer7 = trt_infer7(eb)
        results[f'trt_{mode}_ms'] = round(bench(infer7, x7), 3)
        eng2 = EngineLike(infer7, frontend, device)
        apv, _, _ = evaluate(eng2, SequenceIndex(cfg['data']['root'],
                                                 split='val'),
                             cfg['data']['root'], imgsz, device)
        apt, _, _ = evaluate(eng2, idx_test, cfg['data']['root'], imgsz, device)
        results[f'trt_{mode}_val_AP50'] = round(apv, 4)
        results[f'trt_{mode}_test_AP50'] = round(apt, 4)
        print(f'[s4] TRT {mode} ({time.time()-t0:.0f}s 构建): '
              f'{results[f"trt_{mode}_ms"]} ms val={apv:.4f} test={apt:.4f}',
              flush=True)

    with open(out_dir / 'metrics.json', 'w') as f:
        json.dump(results, f, indent=1, ensure_ascii=False)
    print(f'[done] {json.dumps(results, ensure_ascii=False)}', flush=True)
    print('[done] ALL DONE', flush=True)


if __name__ == '__main__':
    main()

