#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
S2 前置：逐区域剪枝可行性探针（v4）
对每个候选顶层模块单独试剪 30%（每次从原始权重重载、重建依赖图），
剪后立即前向验证，定位哪些区域能被 torch-pruning 正确处理。
输出：runs/profile/prune_probe.csv（每层 OK/FAIL）
"""
import sys
from pathlib import Path

import torch

FILE = Path(__file__).resolve()
ROOT = FILE.parent.parent
sys.path.insert(0, str(ROOT))

from train_mpdet26 import load_config, _build_model  # noqa: E402
import torch_pruning as tp

cfg = load_config('configs/mpdet26_v2.yaml')
CKPT = 'weights/teacher_s0.pt'

# 候选层：覆盖 RGB主干/IR主干/MEM-Fusion/Neck 各代表层
CANDIDATES = [4, 5, 7, 8, 10, 12, 13, 16, 17, 19, 21, 24, 25,
              27, 28, 29, 32, 35, 39, 41, 42, 44, 45]

x = torch.randn(1, 12, 640, 640)

results = []
for li in CANDIDATES:
    model = _build_model(cfg, CKPT, torch.device('cpu')).eval().float()
    tname = type(model.model[li]).__name__
    try:
        DG = tp.DependencyGraph().build_dependency(model, example_inputs=x)
        n_pruned = 0
        for sub in model.model[li].modules():
            if isinstance(sub, torch.nn.Conv2d) and sub.out_channels >= 32:
                k = max(1, int(round(sub.out_channels * 0.3)))
                l1 = sub.weight.data.abs().flatten(1).sum(1)
                idxs = l1.argsort()[:k].tolist()
                try:
                    gi = DG.get_pruning_group(sub, tp.prune_conv_out_channels,
                                              idxs=idxs)
                    if DG.check_pruning_group(gi):
                        gi.prune()
                        n_pruned += 1
                except Exception:
                    pass
        with torch.no_grad():
            model(x)
        p = sum(q.numel() for q in model.parameters())
        print(f'[probe] 层{li:>2}({tname:<12}) 剪枝组={n_pruned:<3} 前向 OK  '
              f'params={p:,}', flush=True)
        results.append((li, tname, n_pruned, 'OK', p))
    except Exception as e:
        print(f'[probe] 层{li:>2}({tname:<12}) FAIL: {type(e).__name__}: '
              f'{str(e)[:100]}', flush=True)
        results.append((li, tname, 0, 'FAIL', 0))
    del model

import csv
out = ROOT / 'runs' / 'profile' / 'prune_probe.csv'
with open(out, 'w', newline='', encoding='utf-8') as f:
    w = csv.writer(f)
    w.writerow(['layer', 'type', 'n_groups', 'forward', 'params_after'])
    for r in results:
        w.writerow(r)
print(f'[probe] ALL DONE，已保存 {out}', flush=True)
