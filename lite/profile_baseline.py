#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
MPDet-Lite S0：基线 profiling
================================
对原始 MPDet 模型做：
  1) 逐模块参数量统计（按功能分组：运动分支/RGB主干/IR主干/MEM-Fusion/Neck/Head）
  2) 总 FLOPs（thop，12 通道 640x640 输入）
  3) 逐模块延迟（CUDA events，forward hook）
  4) 端到端前向延迟 FP32 / FP16（batch=1）

用法：
    python lite/profile_baseline.py --config configs/mpdet26_v2.yaml \
        --weights weights/teacher_s0.pt --iters 100
输出：runs/profile/profile_s0.csv + 终端表格
"""
import argparse
import csv
import sys
import time
from pathlib import Path

import torch

FILE = Path(__file__).resolve()
ROOT = FILE.parent.parent
sys.path.insert(0, str(ROOT))

from train_mpdet26 import load_config, _build_model  # noqa: E402


def group_of(idx: int, total: int) -> str:
    """按 mpdet26.yaml 层索引分组（0-based）。"""
    if idx <= 2:
        return 'motion'        # InputSplitter / TriFrameMotion / MotionMamba26
    if idx <= 14:
        return 'rgb_backbone'  # 3~14
    if idx <= 26:
        return 'ir_backbone'   # 15~26
    if idx <= 29:
        return 'mem_fusion'    # 27~29
    if idx == total - 1:
        return 'detect_head'
    return 'neck'              # FPN/PAN


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default='configs/mpdet26_v2.yaml')
    ap.add_argument('--weights', default='weights/teacher_s0.pt')
    ap.add_argument('--iters', type=int, default=100)
    ap.add_argument('--imgsz', type=int, default=640)
    args = ap.parse_args()

    device = torch.device('cuda')
    cfg = load_config(args.config)
    model = _build_model(cfg, args.weights, device).eval().float()

    x = torch.randn(1, 12, args.imgsz, args.imgsz, device=device)

    # ---------------- 1) 参数量 ----------------
    layers = model.model
    n_layers = len(layers)
    rows = []
    gsum = {}
    for i, m in enumerate(layers):
        p = sum(q.numel() for q in m.parameters())
        g = group_of(i, n_layers)
        gsum[g] = gsum.get(g, 0) + p
        rows.append((i, type(m).__name__, g, p))
    total_p = sum(gsum.values())

    # ---------------- 2) FLOPs ----------------
    flops_total = None
    try:
        from thop import profile
        f, _ = profile(model, inputs=(x,), verbose=False)
        flops_total = f / 1e9
    except Exception as e:
        print(f'[warn] thop FLOPs 失败: {e}')

    # ---------------- 3) 逐模块延迟 ----------------
    for _ in range(10):
        model(x)
    torch.cuda.synchronize()

    mod_time = {}
    hooks = []

    def make_hook(idx):
        def hook(mod, inp, out):
            e = torch.cuda.Event(enable_timing=True)
            e.record()
            mod_time.setdefault(idx, []).append(e)
        return hook

    # 记录每层结束事件；相邻事件差即该层耗时
    starts = []
    def pre_hook(mod, inp):
        e = torch.cuda.Event(enable_timing=True)
        e.record()
        starts.append(e)

    for i, m in enumerate(layers):
        hooks.append(m.register_forward_pre_hook(pre_hook))
        hooks.append(m.register_forward_hook(make_hook(i)))

    with torch.no_grad():
        for _ in range(args.iters):
            model(x)
    torch.cuda.synchronize()
    for h in hooks:
        h.remove()

    per = {i: 0.0 for i in range(n_layers)}
    n_run = args.iters
    # starts/mod_time 按调用顺序排列：每层 iters 次
    for i in range(n_layers):
        s_list = starts[i::n_layers]        # 第 i 层的所有 pre 事件
        e_list = mod_time[i]                # 第 i 层的所有 post 事件
        tot = 0.0
        for k in range(n_run):
            tot += s_list[k].elapsed_time(e_list[k])
        per[i] = tot / n_run

    # ---------------- 4) 端到端 FP32 / FP16 ----------------
    def bench(m, xin, iters):
        for _ in range(20):
            m(xin)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(iters):
            m(xin)
        torch.cuda.synchronize()
        return (time.perf_counter() - t0) / iters * 1000

    lat32 = bench(model, x, args.iters)
    model_half = model.half()
    lat16 = bench(model_half, x.half(), args.iters)

    # ---------------- 输出 ----------------
    out_dir = ROOT / 'runs' / 'profile'
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / 'profile_s0.csv'
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['layer', 'type', 'group', 'params', 'latency_ms'])
        for i, m in enumerate(layers):
            w.writerow([i, rows[i][1], rows[i][2], rows[i][3], f'{per[i]:.4f}'])
        w.writerow([])
        w.writerow(['total_params', total_p])
        w.writerow(['total_flops_G', flops_total if flops_total is not None else 'NA'])
        w.writerow(['latency_fp32_ms', f'{lat32:.3f}'])
        w.writerow(['latency_fp16_ms', f'{lat16:.3f}'])

    print('=' * 64)
    print(f'{"group":<16}{"params":>12}{"占比":>8}{"延迟ms":>10}{"占比":>8}')
    glat = {}
    for i in range(n_layers):
        g = rows[i][2]
        glat[g] = glat.get(g, 0.0) + per[i]
    for g in ['motion', 'rgb_backbone', 'ir_backbone', 'mem_fusion', 'neck', 'detect_head']:
        if g in gsum:
            print(f'{g:<16}{gsum[g]:>12,}{gsum[g]/total_p*100:>7.1f}%'
                  f'{glat.get(g,0):>9.3f}{glat.get(g,0)/sum(glat.values())*100:>7.1f}%')
    print('-' * 64)
    print(f'{"TOTAL":<16}{total_p:>12,}{"100%":>8}{sum(glat.values()):>9.3f}{"100%":>8}')
    print(f'FLOPs: {flops_total:.2f} G' if flops_total is not None else 'FLOPs: NA')
    print(f'端到端 FP32: {lat32:.2f} ms ({1000/lat32:.1f} FPS) | '
          f'FP16: {lat16:.2f} ms ({1000/lat16:.1f} FPS)')
    print(f'模型体积(fp32): {total_p*4/1e6:.1f} MB')
    print(f'已保存: {csv_path}')


if __name__ == '__main__':
    main()
