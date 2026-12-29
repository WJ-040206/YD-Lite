#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
MPDet-Lite S2：结构化剪枝 + 微调恢复 + 评估（一体化）
=========================================================
依据：
  - S1 敏感性：P2 通路(6/38)、Detect、C2PSA、运动分支 豁免
  - S2 探针图：仅普通 Conv / SPPF / MEMFusion26 可被 torch-pruning 安全处理
    （C3k2 内部瓶颈卷积排除，DG 无法追踪其 split/shortcut 耦合）

分组基础剪枝率（scale=1.0 时）：
  rgb_conv=0.30  ir_conv=0.50  fusion=0.50  neck_conv=0.40
档位通过 --scale 缩放（如 0.6/1.0/1.4）。

剪枝在 CPU 执行（避免 CUDA 异步 assert），微调与评估在 GPU。
剪枝结果可由同一权重 + 同一脚本确定性地复现（L1 排序确定）。

用法：
    python -u lite/prune_finetune.py --tag prune_M --scale 1.0 --epochs 30 --lr 5e-4
输出：
    runs/prune/<tag>/weights/best.pt      剪枝+微调后的权重
    runs/prune/<tag>/channels.json        逐层通道配置（复现用）
    runs/prune/<tag>/metrics.json         参数/MACs/AP50(val,test)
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

from train_mpdet26 import (load_config, _build_model, _build_optimizer,  # noqa: E402
                           to_ultra_batch, supervised_loss)
from mpdet_utils.datasets import SequenceIndex, SemiDataset, semi_collate  # noqa: E402
from mpdet26 import WeightedE2ELoss  # noqa: E402
from val_mpdet26 import evaluate  # noqa: E402
import torch_pruning as tp  # noqa: E402

# ---------------- 安全剪枝区域（探针验证） ----------------
RGB_CONV = [5, 7, 9, 11]      # 普通下采样 Conv（4 为 stem，DG 拒绝）
RGB_SPPF = [13]
IR_CONV = [17, 19, 21, 23]    # 16 为 stem，DG 拒绝
IR_SPPF = [25]
FUSION = [27, 28, 29]
NECK_CONV = [39, 42, 45]

BASE_RATIO = {
    **{i: 0.30 for i in RGB_CONV + RGB_SPPF},
    **{i: 0.50 for i in IR_CONV + IR_SPPF},
    **{i: 0.50 for i in FUSION},
    **{i: 0.40 for i in NECK_CONV},
}

# E2 消融：去掉 P2 保护时纳入的层（比例与 S1 探针一致取 0.30）
# 层6 = RGB P2 C3k2（S1 最敏感），层38 = Neck P2 C3k2（Detect 输入1）
NOPROTECT_EXTRA = {6: 0.30, 38: 0.30}


def _taylor_idxs(DG, sub, r):
    """Taylor 重要性选通道；失败时回退 L1。返回 (idxs, used_taylor)。"""
    k = max(1, int(round(sub.out_channels * r)))
    try:
        imp = tp.importance.GroupTaylorImportance()
        gi_all = DG.get_pruning_group(sub, tp.prune_conv_out_channels,
                                      idxs=list(range(sub.out_channels)))
        score = imp(gi_all)
        return score.argsort()[:k].tolist(), True
    except Exception:
        l1 = sub.weight.data.abs().flatten(1).sum(1)
        return l1.argsort()[:k].tolist(), False


def _accumulate_taylor_grads(model, cfg, device, n_batches=2):
    """用真实标注批前向反向累积权重梯度，供 GroupTaylorImportance 使用。"""
    from torch.utils.data import DataLoader

    idx = SequenceIndex(cfg['data']['root'], split='train')
    labeled, _ = idx.sample_labeled_scenes(cfg['data']['label_ratio'],
                                           cfg['data']['seed'])
    ds = SemiDataset(cfg['data']['root'], labeled, labeled=True,
                     augment='weak', imgsz=cfg['data']['imgsz'])
    loader = DataLoader(ds, batch_size=4, shuffle=False, num_workers=2,
                        collate_fn=semi_collate, drop_last=True)
    model.train()
    criterion = WeightedE2ELoss(model)
    fusion_layers = cfg['model'].get('fusion_layers', [27, 28, 29])
    it = iter(loader)
    for i in range(n_batches):
        batch = next(it)
        ub = to_ultra_batch(batch, device)
        loss, _ = supervised_loss(model, criterion, ub, fusion_layers, device)
        loss.backward()
        print(f'[taylor] 梯度批 {i + 1}/{n_batches} loss={float(loss.detach()):.4f}',
              flush=True)


def prune_safe_zone(model, scale, example, no_protect=False, criterion='l1',
                    rgb_ratio=None, ir_ratio=None):
    ratio_map = dict(BASE_RATIO)
    if rgb_ratio is not None:
        for i in RGB_CONV + RGB_SPPF:
            ratio_map[i] = rgb_ratio
    if ir_ratio is not None:
        for i in IR_CONV + IR_SPPF:
            ratio_map[i] = ir_ratio
    if no_protect:
        ratio_map.update(NOPROTECT_EXTRA)
    DG = tp.DependencyGraph().build_dependency(model, example_inputs=example)
    channels = {}
    n_ok = n_skip = 0
    n_taylor_fb = 0
    per_layer = {}
    for li, base_r in ratio_map.items():
        r = min(base_r * scale, 0.7)
        ok_l = skip_l = 0
        if no_protect and li in NOPROTECT_EXTRA:
            # C3k2 内部 cv1 输出经 chunk 拆分，DG 无法同步内部通道（干跑已验证会前向崩溃）
            # 仅剪模块输出卷积 cv2，结构化上严格等价于"该层输出通道剪枝"
            cand = [model.model[li].cv2.conv]
        else:
            cand = [s for s in model.model[li].modules()
                    if isinstance(s, nn.Conv2d) and s.out_channels >= 32]
        for sub in cand:
            if criterion == 'taylor':
                idxs, used_t = _taylor_idxs(DG, sub, r)
                if not used_t:
                    n_taylor_fb += 1
            else:
                k = max(1, int(round(sub.out_channels * r)))
                l1 = sub.weight.data.abs().flatten(1).sum(1)
                idxs = l1.argsort()[:k].tolist()
            try:
                gi = DG.get_pruning_group(sub, tp.prune_conv_out_channels,
                                          idxs=idxs)
                if DG.check_pruning_group(gi):
                    gi.prune()
                    n_ok += 1
                    ok_l += 1
                else:
                    n_skip += 1
                    skip_l += 1
            except Exception:
                n_skip += 1
                skip_l += 1
        per_layer[li] = (ok_l, skip_l)
        # 记录该顶层模块剪后的输出通道
        convs = [s for s in model.model[li].modules()
                 if isinstance(s, nn.Conv2d)]
        channels[str(li)] = [list(s.weight.shape) for s in convs]
    print(f'[prune] 剪枝组成功 {n_ok} 跳过 {n_skip}', flush=True)
    print(f'[prune] 逐层(成功,跳过): {per_layer}', flush=True)
    if criterion == 'taylor':
        print(f'[prune] Taylor 回退L1次数: {n_taylor_fb}', flush=True)
    return channels


def finetune(model, cfg, device, epochs, lr0):
    """复刻 run_finetune：全量标注 + 高置信伪标签，但用内存中的剪枝模型。"""
    from torch.utils.data import DataLoader

    data_root = Path(cfg['data']['root'])
    idx = SequenceIndex(cfg['data']['root'], split='train')
    all_stems = idx.all_stems()

    pseudo_dir = data_root / 'labels_pseudo_ft'
    if pseudo_dir.exists() and any(pseudo_dir.glob('*.txt')):
        print(f'[ft] 复用已有伪标签目录 {pseudo_dir}', flush=True)
    else:
        from train_mpdet26 import _export_high_conf_pseudo
        teacher = _build_model(cfg, 'weights/teacher_s0.pt', device)
        teacher.eval()
        pseudo_dir.mkdir(exist_ok=True)
        _export_high_conf_pseudo(teacher, idx, pseudo_dir, cfg, device)
        del teacher
        torch.cuda.empty_cache()

    ds = SemiDataset(cfg['data']['root'], all_stems, labeled=True,
                     augment='strong', imgsz=cfg['data']['imgsz'])
    ds.label_dir = pseudo_dir
    loader = DataLoader(ds, batch_size=cfg['train']['batch_size'], shuffle=True,
                        num_workers=cfg['train']['workers'],
                        collate_fn=semi_collate, drop_last=True)

    model.train()
    criterion = WeightedE2ELoss(model)
    fusion_layers = cfg['model'].get('fusion_layers', [27, 28, 29])
    opt = _build_optimizer(model, cfg, lr0)
    lrf = cfg['train']['lrf']
    lf = lambda x: (1 - x / epochs) * (1 - lrf) + lrf  # noqa: E731
    scheduler = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lf)

    for epoch in range(epochs):
        t0 = time.time()
        loss = torch.zeros(1)
        for batch in loader:
            ub = to_ultra_batch(batch, device)
            loss, _ = supervised_loss(model, criterion, ub, fusion_layers, device)
            opt.zero_grad()
            loss.backward()
            opt.step()
        scheduler.step()
        criterion.update()
        print(f'[ft {epoch + 1}/{epochs}] loss={float(loss.detach()):.4f} '
              f'({time.time() - t0:.0f}s)', flush=True)
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', required=True)
    ap.add_argument('--scale', type=float, default=1.0)
    ap.add_argument('--epochs', type=int, default=30)
    ap.add_argument('--lr', type=float, default=5e-4)
    ap.add_argument('--weights', default='weights/teacher_s0.pt')
    ap.add_argument('--no_protect', action='store_true',
                    help='E2消融：去掉P2保护，层6/38纳入剪枝（比例0.30）')
    ap.add_argument('--criterion', choices=['l1', 'taylor'], default='l1',
                    help='E3a：通道重要性准则（taylor 需先累积梯度）')
    ap.add_argument('--rgb_ratio', type=float, default=None,
                    help='E3b/c：RGB 主干剪枝率覆盖值')
    ap.add_argument('--ir_ratio', type=float, default=None,
                    help='E3b/c：IR 主干剪枝率覆盖值')
    args = ap.parse_args()

    torch.manual_seed(0)
    cfg = load_config('configs/mpdet26_v2.yaml')
    out_dir = ROOT / 'runs' / 'prune' / args.tag
    (out_dir / 'weights').mkdir(parents=True, exist_ok=True)

    # ---- 1) 构建 + 剪枝（CPU）----
    model = _build_model(cfg, args.weights, torch.device('cpu'),
                         epochs=args.epochs).float()
    p0 = sum(q.numel() for q in model.parameters())
    example = torch.randn(1, 12, cfg['data']['imgsz'], cfg['data']['imgsz'])
    print(f'[prune] tag={args.tag} scale={args.scale} 原始参数 {p0:,}', flush=True)

    # ---- 0) Taylor 准则需先累积权重梯度（GPU 上前向反向，再回 CPU 剪枝） ----
    if args.criterion == 'taylor':
        dev0 = torch.device('cuda')
        model = model.to(dev0)
        _accumulate_taylor_grads(model, cfg, dev0, n_batches=2)
        model = model.to('cpu')
        print('[prune] Taylor 梯度累积完成，模型回 CPU', flush=True)

    channels = prune_safe_zone(model, args.scale, example,
                               no_protect=args.no_protect,
                               criterion=args.criterion,
                               rgb_ratio=args.rgb_ratio,
                               ir_ratio=args.ir_ratio)
    p1 = sum(q.numel() for q in model.parameters())
    print(f'[prune] 参数量 {p0:,} -> {p1:,} ({(1 - p1 / p0) * 100:.1f}% 削减)',
          flush=True)
    with open(out_dir / 'channels.json', 'w') as f:
        json.dump(channels, f, indent=1)

    # ---- 2) 上 GPU + 前向自检 ----
    device = torch.device('cuda')
    model = model.to(device)
    with torch.no_grad():
        model(example.to(device))
    print('[prune] GPU 前向 OK', flush=True)

    # ---- 3) 微调恢复 ----
    model = finetune(model, cfg, device, args.epochs, args.lr)
    torch.save({'model_state': model.state_dict()},
               out_dir / 'weights' / 'best.pt')
    print(f'[ft] 权重已保存 {out_dir}/weights/best.pt', flush=True)

    # ---- 4) 评估 ----
    model.eval()
    res = {}
    for split in ('val', 'test'):
        idx = SequenceIndex(cfg['data']['root'], split=split)
        ap50, ap5095, _ = evaluate(model, idx, cfg['data']['root'],
                                   cfg['data']['imgsz'], device)
        res[split] = {'AP50': round(ap50, 4), 'AP5095': round(ap5095, 4)}
        print(f'[eval] {split}: AP50={ap50:.4f} AP5095={ap5095:.4f}', flush=True)

    try:
        macs, _ = tp.utils.count_ops_and_params(
            model, example.to(device))
        macs_g = round(macs / 1e9, 2)
    except Exception:
        macs_g = None
    metrics = {'tag': args.tag, 'scale': args.scale,
               'no_protect': bool(args.no_protect),
               'criterion': args.criterion,
               'rgb_ratio': args.rgb_ratio, 'ir_ratio': args.ir_ratio,
               'params_before': p0, 'params_after': p1,
               'params_cut_pct': round((1 - p1 / p0) * 100, 1),
               'macs_G': macs_g, 'eval': res}
    with open(out_dir / 'metrics.json', 'w') as f:
        json.dump(metrics, f, indent=1, ensure_ascii=False)
    print(f'[done] {json.dumps(metrics, ensure_ascii=False)}', flush=True)
    print('[done] ALL DONE', flush=True)


if __name__ == '__main__':
    main()
