#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
S2 前置：torch-pruning 逐组剪枝干跑测试（v3，CPU + 异常隔离）
按 S1 敏感性结论设置分组剪枝率：
  - 豁免: 运动分支(0-2)、RGB-P2(6)、C2PSA(14,26)、Neck-P2(38)、
          Neck末层与Detect耦合(47)、Detect(末层)
  - 重剪: MEM-Fusion(27-29)=0.5、IR主干(15-25)=0.5
  - 中剪: RGB主干(3-13)=0.3、Neck 其余=0.4
每组独立 try/except，失败跳过不中断；重要性 = 输出通道 L1 范数（剪最小的）。
"""
import sys
from pathlib import Path

import torch

FILE = Path(__file__).resolve()
ROOT = FILE.parent.parent
sys.path.insert(0, str(ROOT))

from train_mpdet26 import load_config, _build_model  # noqa: E402

cfg = load_config('configs/mpdet26_v2.yaml')
model = _build_model(cfg, 'weights/teacher_s0.pt', torch.device('cpu')).eval().float()

import torch_pruning as tp

n_layers = len(model.model)
IGNORE = (0, 1, 2, 6, 14, 26, 38, 47, n_layers - 1)

def ratio_of(i):
    if i in IGNORE:
        return 0.0
    if 27 <= i <= 29:
        return 0.5
    if 15 <= i <= 25:
        return 0.5
    if 3 <= i <= 13:
        return 0.3
    return 0.4

x = torch.randn(1, 12, 640, 640)
print('[dryrun] 构建依赖图 ...', flush=True)
DG = tp.DependencyGraph().build_dependency(model, example_inputs=x)
print('[dryrun] 依赖图构建成功', flush=True)

# 收集目标 conv（跳过恒等/1通道等）
targets = []
for i, top in enumerate(model.model):
    r = ratio_of(i)
    if r <= 0:
        continue
    for sub in top.modules():
        if isinstance(sub, torch.nn.Conv2d) and sub.out_channels >= 32:
            targets.append((i, type(top).__name__, sub, r))
print(f'[dryrun] 待剪 Conv: {len(targets)} 个', flush=True)

p0 = sum(q.numel() for q in model.parameters())
n_ok, n_fail = 0, 0
for k, (i, tname, m, r) in enumerate(targets):
    out_ch = m.out_channels
    k_prune = max(1, int(round(out_ch * r)))
    l1 = m.weight.data.abs().flatten(1).sum(1)
    idxs = l1.argsort()[:k_prune].tolist()
    try:
        gi = DG.get_pruning_group(m, tp.prune_conv_out_channels, idxs=idxs)
        if DG.check_pruning_group(gi):
            gi.prune()
            n_ok += 1
        else:
            n_fail += 1
    except Exception as ex:
        n_fail += 1
        print(f'[dryrun] 跳过 {k} 层{i}({tname}): {type(ex).__name__}', flush=True)
    if k % 20 == 0:
        print(f'[dryrun] 进度 {k}/{len(targets)} 已剪 {n_ok} 跳过 {n_fail}',
              flush=True)

p1 = sum(q.numel() for q in model.parameters())
print(f'[dryrun] 剪枝完成: 成功 {n_ok} 跳过 {n_fail}', flush=True)
print(f'[dryrun] 参数量: {p0:,} -> {p1:,} ({(1-p1/p0)*100:.1f}% 削减)', flush=True)

with torch.no_grad():
    model(x)
print('[dryrun] 前向 OK (CPU)', flush=True)

model = model.cuda()
xg = x.cuda()
with torch.no_grad():
    model(xg)
print('[dryrun] 前向 OK (GPU)', flush=True)
try:
    macs, _ = tp.utils.count_ops_and_params(model, xg)
    print(f'[dryrun] MACs: {macs/1e9:.2f} G', flush=True)
except Exception as e:
    print(f'[dryrun] MACs 统计失败: {e}', flush=True)

torch.save({'model_state': model.state_dict()},
           str(ROOT / 'runs' / 'profile' / 'dryrun_pruned.pt'))
print('[dryrun] 剪枝模型已保存 runs/profile/dryrun_pruned.pt', flush=True)
print('[dryrun] ALL DONE', flush=True)
