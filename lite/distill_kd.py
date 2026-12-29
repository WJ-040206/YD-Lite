#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
MPDet-Lite S3：知识蒸馏（剪枝学生 ← 完整 MPDet 教师）
=========================================================
蒸馏信号：
  1) 硬标签通路：教师端到端预测 + 运动证据背书伪标签（沿用 MPDet 半监督管线，
     90% 无标注数据，零额外标注成本）
  2) 对齐场蒸馏：MEMFusion26 cache 的 offset（隐式配准偏移场）MSE
  3) 模态权重蒸馏：cache 的 w_modal（模态自适应权重图）MSE
  （2)(3) 为本方法特有蒸馏对象，形状天然对齐，无需 adapter）

学生 = 按 --scale 复现剪枝结构后载入 runs/prune/<base>/weights/best.pt
教师 = weights/teacher_s0.pt（冻结）

用法：
    python -u lite/distill_kd.py --tag distill_M --base prune_M --scale 1.0 \
        --epochs 30 --lr 5e-4 --w_kd 1.0
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

FILE = Path(__file__).resolve()
ROOT = FILE.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(FILE.parent))

from train_mpdet26 import (load_config, _build_model, _build_optimizer,  # noqa: E402
                           to_ultra_batch, supervised_loss,
                           extract_fusion_caches, lambda_unsup,
                           build_pseudo_targets, find_adjacent_pairs,
                           match_centers, temporal_smooth_loss)
from mpdet_utils.datasets import SequenceIndex, SemiDataLoader  # noqa: E402
from mpdet26 import WeightedE2ELoss  # noqa: E402
from val_mpdet26 import evaluate  # noqa: E402
from prune_finetune import prune_safe_zone  # noqa: E402


def kd_loss(caches_s, caches_t):
    """对齐场 + 模态权重蒸馏（三级 MEM-Fusion 求和）。"""
    loss = None
    n = 0
    for cs, ct in zip(caches_s, caches_t):
        if cs is None or ct is None:
            continue
        if getattr(cs, 'offset', None) is not None and ct.offset is not None:
            t = F.mse_loss(cs.offset, ct.offset)
            loss = t if loss is None else loss + t
            n += 1
        if getattr(cs, 'w_modal', None) is not None and ct.w_modal is not None:
            t = F.mse_loss(cs.w_modal, ct.w_modal)
            loss = t if loss is None else loss + t
            n += 1
    if loss is None:
        return None
    return loss / max(n, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tag', required=True)
    ap.add_argument('--base', required=True, help='runs/prune/<base> 剪枝微调权重')
    ap.add_argument('--scale', type=float, required=True)
    ap.add_argument('--epochs', type=int, default=30)
    ap.add_argument('--lr', type=float, default=5e-4)
    ap.add_argument('--w_kd', type=float, default=1.0)
    ap.add_argument('--ramp', type=int, default=5)
    ap.add_argument('--kd_only', action='store_true',
                    help='纯蒸馏：只用 监督+KD 损失，关闭伪标签与时序损失')
    args = ap.parse_args()

    torch.manual_seed(0)
    cfg = load_config('configs/mpdet26_v2.yaml')
    device = torch.device('cuda')
    out_dir = ROOT / 'runs' / 'distill' / args.tag
    (out_dir / 'weights').mkdir(parents=True, exist_ok=True)

    # ---- 学生：复现剪枝结构 + 载入剪枝微调权重 ----
    student = _build_model(cfg, 'weights/teacher_s0.pt', torch.device('cpu'),
                           epochs=args.epochs).float()
    example = torch.randn(1, 12, cfg['data']['imgsz'], cfg['data']['imgsz'])
    prune_safe_zone(student, args.scale, example)
    sd = torch.load(ROOT / 'runs' / 'prune' / args.base / 'weights' / 'best.pt',
                    map_location='cpu', weights_only=False)
    student.load_state_dict(sd['model_state'], strict=True)
    student = student.to(device)
    p_s = sum(q.numel() for q in student.parameters())
    print(f'[kd] 学生 {args.base} 参数 {p_s:,}，剪枝结构复现并载入权重 OK',
          flush=True)

    # ---- 教师：完整 MPDet，冻结 ----
    teacher = _build_model(cfg, 'weights/teacher_s0.pt', device).eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    print('[kd] 教师 teacher_s0 已冻结', flush=True)

    # ---- 数据（与 semi 阶段相同划分）----
    idx = SequenceIndex(cfg['data']['root'], split='train')
    labeled, unlabeled = idx.sample_labeled_scenes(cfg['data']['label_ratio'],
                                                   cfg['data']['seed'])
    loader = SemiDataLoader(cfg['data']['root'], labeled, unlabeled,
                            labeled_bs=cfg['stages']['semi']['labeled_bs'],
                            unlabeled_bs=cfg['stages']['semi']['unlabeled_bs'],
                            imgsz=cfg['data']['imgsz'],
                            workers=cfg['train']['workers'])

    student.train()
    criterion = WeightedE2ELoss(student)
    fusion_layers = cfg['model'].get('fusion_layers', [27, 28, 29])
    opt = _build_optimizer(student, cfg, args.lr)
    lt = cfg['loss']['lambda_temporal']
    imgsz = cfg['data']['imgsz']

    for epoch in range(args.epochs):
        t0 = time.time()
        lam_u = lambda_unsup(epoch, args.ramp)
        acc = dict(loss=0.0, sup=0.0, unsup=0.0, kd=0.0, temp=0.0, n=0)
        for it_i, (bl, bw, bs) in enumerate(loader):
            # L_sup（前向同时填充学生融合缓存）
            ub_l = to_ultra_batch(bl, device)
            loss_sup, _ = supervised_loss(student, criterion, ub_l,
                                          fusion_layers, device)
            # 教师在相同标注视图上前向 → 教师融合缓存
            with torch.no_grad():
                teacher(ub_l['img'])
            loss_kd = kd_loss(extract_fusion_caches(student, fusion_layers),
                              extract_fusion_caches(teacher, fusion_layers))
            if loss_kd is None:
                loss_kd = torch.zeros(1, device=device)

            # 无标注：教师伪标签（运动背书）+ 时序平滑（沿用 semi 机制）
            loss_unsup = torch.zeros(1, device=device)
            loss_temp = torch.zeros(1, device=device)
            if not args.kd_only:
                imgs_uw = bw['img12'].to(device)
                with torch.no_grad():
                    preds_t = teacher(imgs_uw)
                    y = preds_t[0] if isinstance(preds_t, (list, tuple)) \
                        else preds_t
                    dets = []
                    for b in range(y.shape[0]):
                        d = y[b]
                        d = d[d[:, 4] > 0.05]
                        dets.append(d)
                pseudo_targets, pseudo_w, st = build_pseudo_targets(
                    dets, bw['motion'], imgsz, cfg)

                if len(pseudo_targets):
                    ub_u = to_ultra_batch(bs, device,
                                          pseudo=(pseudo_targets, pseudo_w))
                    preds_u = student(ub_u['img'])
                    loss_unsup, _ = criterion(preds_u, ub_u)
                    loss_unsup = loss_unsup.sum()
                    if lt > 0:
                        for i, j in find_adjacent_pairs(bw['stems']):
                            ci, cj = match_centers(dets[i], dets[j])
                            if len(ci):
                                loss_temp = loss_temp + temporal_smooth_loss(
                                    ci.to(device), cj.to(device))

            loss = loss_sup + lam_u * loss_unsup + lt * loss_temp \
                + args.w_kd * loss_kd
            opt.zero_grad()
            loss.backward()
            opt.step()
            acc['loss'] += float(loss.detach())
            acc['sup'] += float(loss_sup.detach())
            acc['unsup'] += float(loss_unsup.detach())
            acc['kd'] += float(loss_kd.detach())
            acc['temp'] += float(loss_temp.detach())
            acc['n'] += 1
        criterion.update()
        n = max(acc['n'], 1)
        print(f'[kd {epoch + 1}/{args.epochs}] λ_u={lam_u:.2f} '
              f'loss={acc["loss"] / n:.4f} sup={acc["sup"] / n:.4f} '
              f'unsup={acc["unsup"] / n:.4f} kd={acc["kd"] / n:.4f} '
              f'temp={acc["temp"] / n:.4f} ({time.time() - t0:.0f}s)',
              flush=True)

    torch.save({'model_state': student.state_dict()},
               out_dir / 'weights' / 'best.pt')

    # ---- 评估 ----
    student.eval()
    res = {}
    for split in ('val', 'test'):
        idx_e = SequenceIndex(cfg['data']['root'], split=split)
        ap50, ap5095, _ = evaluate(student, idx_e, cfg['data']['root'],
                                   cfg['data']['imgsz'], device)
        res[split] = {'AP50': round(ap50, 4), 'AP5095': round(ap5095, 4)}
        print(f'[eval] {split}: AP50={ap50:.4f} AP5095={ap5095:.4f}', flush=True)
    metrics = {'tag': args.tag, 'base': args.base, 'params': p_s,
               'w_kd': args.w_kd, 'eval': res}
    with open(out_dir / 'metrics.json', 'w') as f:
        json.dump(metrics, f, indent=1, ensure_ascii=False)
    print(f'[done] {json.dumps(metrics, ensure_ascii=False)}', flush=True)
    print('[done] ALL DONE', flush=True)


if __name__ == '__main__':
    main()
