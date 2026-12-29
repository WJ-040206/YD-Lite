#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
MPDet-Lite S1：逐层剪枝敏感性分析
====================================
做法：对模型每个顶层模块，将其内部所有 Conv2d 的 L1 范数最小 30%
输出通道置零（模拟剪枝），在 val 子集上测 AP@0.5 跌幅，之后恢复权重。
跌幅越大说明该层对微小目标检测越关键 → 正式剪枝时的保护依据。

用法：
    python lite/sensitivity.py --config configs/mpdet26_v2.yaml \
        --weights weights/teacher_s0.pt --ratio 0.3 --stride 4
输出：runs/profile/sensitivity_s1.csv（按跌幅降序）
"""
import argparse
import copy
import csv
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

FILE = Path(__file__).resolve()
ROOT = FILE.parent.parent
sys.path.insert(0, str(ROOT))

from train_mpdet26 import load_config, _build_model  # noqa: E402
from val_mpdet26 import evaluate  # noqa: E402
from mpdet_utils.datasets import SequenceIndex  # noqa: E402


class SubsetIdx:
    """SequenceIndex 子集包装（均匀抽帧）。"""
    def __init__(self, idx, stride):
        stems = idx.all_stems()[::stride]
        self.scenes = idx.scenes
        self._stems = stems

    def all_stems(self):
        return self._stems


def zero_channels(module: nn.Module, ratio: float):
    """将 module 内所有 Conv2d 的 L1 最小 ratio 比例输出通道置零。
    返回备份列表 [(conv, weight, bias), ...] 供恢复。"""
    backup = []
    for m in module.modules():
        if isinstance(m, nn.Conv2d) and m.out_channels >= 16:
            backup.append((m, m.weight.data.clone(),
                           m.bias.data.clone() if m.bias is not None else None))
            with torch.no_grad():
                w = m.weight.data
                l1 = w.abs().flatten(1).sum(1)        # [out_ch]
                k = max(1, int(m.out_channels * ratio))
                idx_kill = l1.argsort()[:k]
                w[idx_kill] = 0
                if m.bias is not None:
                    m.bias.data[idx_kill] = 0
    return backup


def restore(backup):
    with torch.no_grad():
        for m, w, b in backup:
            m.weight.data.copy_(w)
            if b is not None and m.bias is not None:
                m.bias.data.copy_(b)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default='configs/mpdet26_v2.yaml')
    ap.add_argument('--weights', default='weights/teacher_s0.pt')
    ap.add_argument('--ratio', type=float, default=0.3)
    ap.add_argument('--stride', type=int, default=4, help='val 抽帧间隔')
    args = ap.parse_args()

    device = torch.device('cuda')
    cfg = load_config(args.config)
    model = _build_model(cfg, args.weights, device).eval().float()

    idx_full = SequenceIndex(cfg['data']['root'], split='val')
    idx = SubsetIdx(idx_full, args.stride)
    n_frames = len(idx.all_stems())
    print(f'[s1] val 子集 {n_frames} 帧（stride={args.stride}），ratio={args.ratio}')

    def quick_ap():
        ap50, _, _ = evaluate(model, idx, cfg['data']['root'],
                              cfg['data']['imgsz'], device,
                              conf_thres=0.001, iou_thrs=np.array([0.5]))
        return ap50

    base_ap = quick_ap()
    print(f'[s1] 子集基线 AP@0.5 = {base_ap:.4f}', flush=True)

    results = []
    layers = model.model
    for i, m in enumerate(layers):
        n_conv = sum(1 for x in m.modules()
                     if isinstance(x, nn.Conv2d) and x.out_channels >= 16)
        if n_conv == 0:
            continue
        backup = zero_channels(m, args.ratio)
        ap50 = quick_ap()
        restore(backup)
        drop = base_ap - ap50
        results.append((i, type(m).__name__, n_conv, ap50, drop))
        print(f'[s1] layer {i:>2} {type(m).__name__:<18} convs={n_conv:<3} '
              f'AP={ap50:.4f}  drop={drop:+.4f}', flush=True)

    # 恢复后复测校验
    check_ap = quick_ap()
    print(f'[s1] 恢复校验 AP@0.5 = {check_ap:.4f}（应≈基线 {base_ap:.4f}）')

    results.sort(key=lambda r: -r[4])
    out = ROOT / 'runs' / 'profile' / 'sensitivity_s1.csv'
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['layer', 'type', 'n_convs', 'ap50_pruned', 'drop',
                    'base_ap', 'ratio', 'subset_frames'])
        for r in results:
            w.writerow([r[0], r[1], r[2], f'{r[3]:.4f}', f'{r[4]:.4f}',
                        f'{base_ap:.4f}', args.ratio, n_frames])
    print(f'\n[s1] 敏感性 Top10（跌幅最大 = 最关键）：')
    for r in results[:10]:
        print(f'  layer {r[0]:>2} {r[1]:<18} drop={r[4]:+.4f}')
    print(f'[s1] 最不敏感 Bottom5：')
    for r in results[-5:]:
        print(f'  layer {r[0]:>2} {r[1]:<18} drop={r[4]:+.4f}')
    print(f'已保存: {out}')


if __name__ == '__main__':
    main()
