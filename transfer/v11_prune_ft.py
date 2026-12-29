#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""E5f 迁移验证：YOLO11n 安全区结构化剪枝 + 微调（v2 修复版）。

剪枝对象：非豁免模块的输出卷积（C3k2.cv2 / SPPF.cv2 / C2PSA.cv2 / Conv.conv），
L1 准则，比例 0.3；DepGraph 传播保证拓扑自洽。微调 30 epoch（AdamW lr0=1e-3）。

v2 修复：FT 不再用 YOLO(path)+pretrained=False（会用原始 yaml 重建未剪枝
模型并丢权重），改为注入剪枝后的模块对象 + mp.ckpt=None 跳过 train() 的
重建分支，确保训练的是真正的剪枝模型。
"""
import json
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch_pruning as tp

import ultralytics.engine.trainer as T
_orig_check = T.check_model_file_from_stem
T.check_model_file_from_stem = lambda m: m if isinstance(m, torch.nn.Module) else _orig_check(m)

from ultralytics import YOLO
from ultralytics.nn.modules.block import C3k2

OUT = Path('/path/to/YD-Lite/runs/transfer_yolo11n')
DATA = '/path/to/datasets/TMRGBT-U2U/comparison/rgb100.yaml'
CKPT = OUT / 'baseline/weights/best.pt'
RATIO = 0.3
EPOCHS = 30

# 可剪层：主干 0-10 + neck 13/17/20；16/19/22 输出直送 Detect 不可动
PRUNE_SET = set(range(11)) | {13, 17, 20}
HEAD_OUT_LAYERS = (16, 19, 22)   # 其 cv2 输出通道必须保持不变
N_DET = 23                        # Detect 层序号


def c3k2_fx_forward(self, x):
    """C3k2(C2f) 的可追踪等价改写：list(chunk) -> 静态切片。"""
    c = self.cv1.conv.out_channels // 2
    y = self.cv1(x)
    ys = [y[:, :c], y[:, c:]]
    for m_i in self.m:
        ys.append(m_i(ys[-1]))
    return self.cv2(torch.cat(ys, 1))


class Trunk(nn.Module):
    """只含 0..N_DET-1 层的可追踪包装，输出三个尺度的头部输入。"""

    def __init__(self, full):
        super().__init__()
        self.layers = full.model[:N_DET]

    def forward(self, x):
        outs = {}
        for i, layer in enumerate(self.layers):
            f = getattr(layer, 'f', -1)
            if isinstance(f, int):
                inp = x if f == -1 else outs[f]
            else:
                inp = [x if j == -1 else outs[j] for j in f]
            x = layer(inp)
            outs[i] = x
        return [outs[i] for i in HEAD_OUT_LAYERS]


def out_convs(mod):
    """模块的"输出卷积"（安全剪枝对象）。"""
    name = type(mod).__name__
    if name == 'Conv':
        return [mod.conv]
    if name in ('C3k2', 'SPPF', 'C2PSA'):
        return [mod.cv2.conv]
    return []


def main():
    C3k2.forward = c3k2_fx_forward  # 数值等价，已验证 max diff = 0

    m = YOLO(str(CKPT))
    model = m.model.eval().float()
    for p in model.parameters():      # torch_pruning 依赖 grad_fn 追踪
        p.requires_grad_(True)

    info = json.loads((OUT / 'probe.json').read_text())
    exempt = set(info['exempt_layers'])
    print(f'[prune] 豁免层: {sorted(exempt)}', flush=True)

    p0 = sum(p.numel() for p in model.parameters())
    head_ch0 = {i: model.model[i].cv2.conv.out_channels
                for i in HEAD_OUT_LAYERS}

    trunk = Trunk(model)
    DG = tp.DependencyGraph().build_dependency(
        trunk, example_inputs=torch.randn(1, 3, 320, 320), verbose=False)
    n_conv = sum(1 for n in DG.module2node if isinstance(n, nn.Conv2d))
    print(f'[prune] DG conv 节点数: {n_conv}', flush=True)
    assert n_conv > 50, 'DG 构建异常'

    n_ok = n_skip = 0
    channels = {}
    for i, mod in enumerate(model.model):
        if i not in PRUNE_SET or i in exempt:
            continue
        for c in out_convs(mod):
            if c.out_channels < 32:
                continue
            k = max(1, round(c.out_channels * RATIO))
            idx = c.weight.data.abs().flatten(1).sum(1).argsort()[:k].tolist()
            try:
                gi = DG.get_pruning_group(
                    c, tp.prune_conv_out_channels, idxs=idx)
                if DG.check_pruning_group(gi):
                    gi.prune()
                    channels[i] = c.out_channels
                    n_ok += 1
                else:
                    n_skip += 1
            except Exception as e:
                n_skip += 1
                print(f'[prune] L{i} skip: {type(e).__name__} {e}', flush=True)
    print(f'[prune] 剪枝组成功 {n_ok} 跳过 {n_skip}', flush=True)

    # 头部输入通道保护断言
    for i in HEAD_OUT_LAYERS:
        ch_now = model.model[i].cv2.conv.out_channels
        assert ch_now == head_ch0[i], f'L{i} 输出通道被误剪: {head_ch0[i]}->{ch_now}'

    # 干跑验证前向
    model.eval()
    with torch.no_grad():
        y = model(torch.randn(1, 3, 640, 640))
    print(f'[prune] 前向验证通过, 输出类型 {type(y)}', flush=True)

    p1 = sum(p.numel() for p in model.parameters())
    print(f'[prune] 参数 {p0:,} -> {p1:,} (-{(1-p1/p0)*100:.1f}%)', flush=True)

    # 保存剪枝后结构（ckpt 内含完整模型对象，可直接 YOLO() 重载）
    pruned_ckpt = OUT / 'pruned_struct.pt'
    m.model = model
    m.save(str(pruned_ckpt))
    (OUT / 'prune_channels.json').write_text(json.dumps(channels, indent=1))
    print(f'[prune] 结构已保存: {pruned_ckpt}', flush=True)

    if '--prune-only' in sys.argv:
        print('[done] PRUNE-ONLY 干跑完成', flush=True)
        return

    # v2 修复：注入剪枝后的模块对象，跳过 train() 的 yaml 重建分支
    mp = YOLO(str(pruned_ckpt))
    mp.overrides['model'] = mp.model
    mp.ckpt = None
    mp.train(data=DATA, epochs=EPOCHS, batch=16, imgsz=640, device=0,
             optimizer='AdamW', lr0=1e-3, lrf=0.01,
             project=str(OUT), name='pruned_ft', exist_ok=True,
             verbose=False, seed=0, deterministic=True)

    best = OUT / 'pruned_ft' / 'weights' / 'best.pt'
    mq = YOLO(str(best))
    n_trained = sum(v.numel() for v in mq.model.state_dict().values())
    n_struct = sum(v.numel() for v in torch.load(pruned_ckpt, map_location='cpu', weights_only=False)['model'].state_dict().values())
    print(f'[ft] struct numel {n_struct} vs trained {n_trained}', flush=True)
    assert n_trained == n_struct, 'trained model is NOT the pruned structure!'
    res = {}
    for split in ('val', 'test'):
        r = mq.val(data=DATA, split=split, imgsz=640, batch=16, device=0,
                   verbose=False, plots=False, save=False)
        res[split] = {'ap50': float(r.box.map50), 'ap50_95': float(r.box.map)}
        print(f'[ft] {split}: AP50={res[split]["ap50"]:.4f} '
              f'AP50:95={res[split]["ap50_95"]:.4f}', flush=True)

    metrics = {'params_before': p0, 'params_after': p1,
               'cut_pct': round((1 - p1 / p0) * 100, 1),
               'exempt_layers': sorted(exempt), 'ratio': RATIO,
               'groups_ok': n_ok, 'groups_skip': n_skip,
               'channels': channels, 'eval': res}
    (OUT / 'prune_metrics.json').write_text(json.dumps(metrics, indent=1))
    print('[done] ALL DONE', flush=True)


if __name__ == '__main__':
    main()
