#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
MPDet26 训练入口（YOLO26 基线嫁接版）
======================================

基线: Ultralytics YOLO26（端到端免 NMS、无 DFL、P2 小目标头）
创新: MPDet 全套（三帧运动分支 + RGB/IR 双主干 + MEM-Fusion 对齐融合 +
      MPG 运动伪标签 + 双阈值裁决 + tracklet 滤波 + EMA Teacher 半监督）

用法：
    # 阶段1：Burn-in（约 50 epoch，全监督：检测损失 + MEM-Fusion 辅助损失）
    python train_mpdet26.py --config configs/mpdet26.yaml --stage burnin

    # 阶段2：半监督主训练（约 150 epoch，batch 内标注:无标注=1:3）
    python train_mpdet26.py --config configs/mpdet26.yaml --stage semi \
        --weights runs/mpdet26/exp_burnin/weights/best.pt

    # 阶段3：微调（约 30 epoch，全量标注 + 高置信伪标签合并）
    python train_mpdet26.py --config configs/mpdet26.yaml --stage finetune \
        --weights runs/mpdet26/exp_semi/weights/best.pt

依赖：ultralytics==8.4.x（见 requirements.txt）；mamba_ssm 为可选 GPU 依赖。
"""

import argparse
import math
import os
import sys
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import yaml

FILE = Path(__file__).resolve()
ROOT = FILE.parent
sys.path.insert(0, str(ROOT))

from mpdet_utils.datasets import (SequenceIndex, SemiDataset, SemiDataLoader,  # noqa: E402
                                  lambda_unsup, load_img12, parse_scene_key)
from mpdet_utils.motion_pseudo import (MotionPseudoGenerator, TrackletFilter,  # noqa: E402
                                       box_iou)
from mpdet26 import (MPDet26Model, TeacherEMA, WeightedE2ELoss,  # noqa: E402
                     build_pseudo_targets, find_adjacent_pairs, match_centers,
                     memfusion_aux_loss, temporal_smooth_loss)
from mpdet26.pretrain import load_pretrained_backbones, set_backbone_frozen  # noqa: E402


# ======================================================================
# 配置与模型构建
# ======================================================================
def load_config(path):
    with open(path, encoding='utf-8') as f:
        return yaml.safe_load(f)


def _build_model(cfg, weights, device, epochs=100):
    """构建 MPDet26Model（ch=12）并挂载 ultralytics 损失所需的 args。"""
    model = MPDet26Model(cfg['model']['cfg'], ch=12, nc=cfg['data']['nc'],
                         verbose=False).to(device)
    l = cfg['loss']
    model.args = SimpleNamespace(box=l.get('box', 7.5), cls=l.get('cls', 0.5),
                                 dfl=l.get('dfl', 1.5), epochs=epochs)
    model.mpdet_lam = {'field': l.get('lam_field', 0.1),
                       'weight': l.get('lam_weight', 1.0),
                       'motion': l.get('lam_motion', 0.5)}
    if weights:
        ckpt = torch.load(weights, map_location=device, weights_only=False)
        state = None
        if isinstance(ckpt, dict):
            if 'model_state' in ckpt:
                state = ckpt['model_state']
            elif 'model' in ckpt and hasattr(ckpt['model'], 'state_dict'):
                state = ckpt['model'].float().state_dict()
            elif 'model' in ckpt and isinstance(ckpt['model'], dict):
                state = ckpt['model']
        model.load_state_dict(state if state is not None else ckpt, strict=False)
        print(f'[model] 加载权重 {weights}（strict=False）')
    elif cfg['model'].get('pretrain'):
        # 无阶段权重时：迁移 YOLO26 官方预训练主干（RGB+IR 双主干），加速收敛
        load_pretrained_backbones(model, cfg['model']['pretrain'])
    return model


def to_ultra_batch(batch, device, pseudo=None):
    """
    SemiDataset collate 输出 → ultralytics 损失 batch dict。

    pseudo: None 时用标注 targets [N,8]（含 disp）；
            (targets [K,6], weights [K]) 时用伪标签（无 disp，带逐 GT 权重）。
    """
    imgs = batch['img12'].to(device)
    if pseudo is None:
        t = batch['targets']
        return dict(img=imgs, batch_idx=t[:, 0].to(device), cls=t[:, 1:2].to(device),
                    bboxes=t[:, 2:6].to(device), disp=t[:, 6:8].to(device))
    pt, w = pseudo
    return dict(img=imgs, batch_idx=pt[:, 0].to(device), cls=pt[:, 1:2].to(device),
                bboxes=pt[:, 2:6].to(device),
                disp=torch.zeros((len(pt), 2), device=device),
                weights=w.to(device))


def extract_fusion_caches(model, fusion_layers):
    """前向后取各 MEMFusion26 层的 cache（供 memfusion_aux_loss）。"""
    m = model.module if hasattr(model, 'module') else model
    return [m.model[i].cache if hasattr(m.model[i], 'cache') else None
            for i in fusion_layers]


def supervised_loss(model, criterion, batch, fusion_layers, device):
    """L_sup = YOLO26 端到端检测损失 + MEM-Fusion 辅助损失。"""
    preds = model(batch['img'])
    det_loss, items = criterion(preds, batch)
    det_loss = det_loss.sum()  # [box,cls,dfl] 三分量向量 → 标量（与官方 trainer 一致）
    caches = extract_fusion_caches(model, fusion_layers)
    aux, _ = memfusion_aux_loss(caches, batch, device,
                                lam_field=model.mpdet_lam['field'],
                                lam_weight=model.mpdet_lam['weight'],
                                lam_motion=model.mpdet_lam['motion'])
    return det_loss + aux, items


# ======================================================================
# 优化器（SGD 参数分组 / YOLO26 MuSGD）
# ======================================================================
def _build_optimizer(model, cfg, lr0):
    name = cfg['model'].get('optimizer', 'sgd')
    if name == 'adamw':
        # 与 ultralytics optimizer=auto 在 yolo26n 上的自动选择对齐（基线验证有效）
        decay, no_decay = [], []
        for m in model.modules():
            for pn, p in m.named_parameters(recurse=False):
                (no_decay if pn == 'bias' or p.ndim <= 1 else decay).append(p)
        return torch.optim.AdamW([
            {'params': decay, 'weight_decay': cfg['train']['weight_decay']},
            {'params': no_decay, 'weight_decay': 0.0},
        ], lr=lr0, betas=(0.9, 0.999))
    if name == 'musgd':
        try:
            from ultralytics.optim.muon import MuSGD
            return MuSGD(model.parameters(), lr=lr0,
                         momentum=cfg['train']['momentum'],
                         weight_decay=cfg['train']['weight_decay'])
        except Exception as e:  # noqa: BLE001
            print(f'[opt] MuSGD 不可用（{e}），回退 SGD')
    g0, g1, g2 = [], [], []
    for v in model.modules():
        if hasattr(v, 'bias') and isinstance(v.bias, torch.nn.Parameter):
            g2.append(v.bias)
        if isinstance(v, torch.nn.BatchNorm2d):
            g0.append(v.weight)
        elif hasattr(v, 'weight') and isinstance(v.weight, torch.nn.Parameter):
            g1.append(v.weight)
    opt = torch.optim.SGD(g0, lr=lr0, momentum=cfg['train']['momentum'], nesterov=True)
    opt.add_param_group({'params': g1, 'weight_decay': cfg['train']['weight_decay']})
    opt.add_param_group({'params': g2})
    return opt


# ======================================================================
# MPG 离线缓存的周期刷新（时序余晖 + tracklet 滤波尾段）
# ======================================================================
def refresh_motion_cache(data_root, cfg, verbose=True):
    """对 motion_cache/*.npz 重新施加时序余晖与 tracklet 滤波（可插拔尾段）。"""
    cache_dir = Path(data_root) / 'motion_cache'
    if not cache_dir.exists():
        if verbose:
            print(f'[refresh] 未找到 {cache_dir}，跳过（先用 precompute_motion_cache.py 生成）')
        return 0
    # 余晖+tracklet 是对静态运动缓存的确定性变换，只允许施加一次：
    # 重复施加会让余晖拖尾逐轮叠加变长，污染运动先验
    sentinel = cache_dir / '.glow_tracklet.done'
    if sentinel.exists():
        if verbose:
            print('[refresh] 余晖+tracklet 已施加过（存在 .glow_tracklet.done），跳过')
        return 0
    mc, tr = cfg['mpg'], cfg['tracklet']
    glow = MotionPseudoGenerator(mc).glow if mc else None
    tf = TrackletFilter(assoc_iou=tr['assoc_iou'], min_len=tr['min_len'],
                        max_gap=tr['max_gap'], interp_decay=tr['interp_decay'])
    n_done = 0
    for npz in sorted(cache_dir.glob('*.npz')):
        boxes_list, scores_list = MotionPseudoGenerator.load_cache(npz)
        if cfg['pseudo']['glow'].get('enabled', True) and glow is not None:
            glow.reset()
            if boxes_list:
                out = [glow.update(b, s) for b, s in zip(boxes_list, scores_list)]
                boxes_list = [b for b, _ in out]
                scores_list = [s for _, s in out]
        if tr.get('enabled', True):
            filtered = tf.filter_sequence(list(zip(boxes_list, scores_list)))
            boxes_list = [b for b, _ in filtered]
            scores_list = [s for _, s in filtered]
        MotionPseudoGenerator.save_cache(npz, boxes_list, scores_list)
        n_done += 1
        print(f'[refresh] {n_done} {npz.name} 完成', flush=True)
    sentinel.touch()
    if verbose:
        print(f'[refresh] 已刷新 {n_done} 条序列的 MPG 缓存（余晖+tracklet 尾段）')
    return n_done


# ======================================================================
# 阶段1：Burn-in（全监督：YOLO26 端到端检测损失 + MEM-Fusion 辅助损失）
# ======================================================================
def run_burnin(cfg, device):
    from torch.utils.data import DataLoader

    idx = SequenceIndex(cfg['data']['root'], split='train')
    labeled, _ = idx.sample_labeled_scenes(cfg['data']['label_ratio'], cfg['data']['seed'])
    burnin_aug = cfg['stages']['burnin'].get('augment', 'strong')
    ds = SemiDataset(cfg['data']['root'], labeled, labeled=True, augment=burnin_aug,
                     imgsz=cfg['data']['imgsz'])
    from mpdet_utils.datasets import semi_collate
    loader = DataLoader(ds, batch_size=cfg['train']['batch_size'], shuffle=True,
                        num_workers=cfg['train']['workers'], collate_fn=semi_collate,
                        drop_last=True)

    epochs = cfg['stages']['burnin']['epochs']
    model = _build_model(cfg, cfg['model']['weights'], device, epochs=epochs)
    model.train()
    criterion = WeightedE2ELoss(model)
    fusion_layers = cfg['model'].get('fusion_layers', [27, 28, 29])
    opt = _build_optimizer(model, cfg, cfg['stages']['burnin']['lr0'])
    lrf = cfg['train']['lrf']
    lf = lambda x: (1 - x / epochs) * (1 - lrf) + lrf  # noqa: E731
    scheduler = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lf)

    freeze_ep = min(cfg['model'].get('freeze_backbone_epochs', 0), max(epochs - 1, 0))
    for epoch in range(epochs):
        # 预训练主干冻结：前 freeze_ep 个 epoch 只训新增结构（运动分支/融合层/检测头）
        if freeze_ep and epoch == 0:
            set_backbone_frozen(model, True)
        if freeze_ep and epoch == freeze_ep:
            set_backbone_frozen(model, False)
        loss = torch.zeros(1)
        items = {}
        for batch in loader:
            ub = to_ultra_batch(batch, device)
            loss, items = supervised_loss(model, criterion, ub, fusion_layers, device)
            opt.zero_grad()
            loss.backward()
            opt.step()
        scheduler.step()
        criterion.update()  # o2m 衰减
        it = ' '.join(f'{k}={float(v):.4f}' for k, v in items.items())
        print(f'[burnin {epoch + 1}/{epochs}] loss={float(loss.detach()):.4f} {it}')
        if (epoch + 1) % 10 == 0 or epoch == epochs - 1:
            _save_ckpt(model, cfg, 'burnin', epoch + 1)
    print('[burnin] 完成，Teacher_0 已就绪')
    return model


# ======================================================================
# 阶段2：半监督主训练（EMA Teacher + 双数据流 + 双阈值伪标签 + λ_u ramp-up）
# ======================================================================
def run_semi(cfg, device, weights):
    idx = SequenceIndex(cfg['data']['root'], split='train')
    labeled, unlabeled = idx.sample_labeled_scenes(cfg['data']['label_ratio'],
                                                   cfg['data']['seed'])
    semi_loader = SemiDataLoader(
        cfg['data']['root'], labeled, unlabeled,
        labeled_bs=cfg['stages']['semi']['labeled_bs'],
        unlabeled_bs=cfg['stages']['semi']['unlabeled_bs'],
        imgsz=cfg['data']['imgsz'], workers=cfg['train']['workers'])

    epochs = cfg['stages']['semi']['epochs']
    student = _build_model(cfg, weights, device, epochs=epochs)
    student.train()
    teacher = TeacherEMA(student, decay=cfg['ema']['decay'], tau=cfg['ema']['tau'])
    criterion = WeightedE2ELoss(student)
    fusion_layers = cfg['model'].get('fusion_layers', [27, 28, 29])
    opt = _build_optimizer(student, cfg, cfg['stages']['semi']['lr0'])
    ramp = cfg['stages']['semi']['rampup_epochs']
    refresh_every = cfg['stages']['semi']['refresh_mpg_every']
    lt = cfg['loss']['lambda_temporal']
    imgsz = cfg['data']['imgsz']

    for epoch in range(epochs):
        lam_u = lambda_unsup(epoch, ramp)
        print(f'[semi] epoch {epoch + 1} 开始', flush=True)
        if refresh_every and epoch > 0 and epoch % refresh_every == 0:
            refresh_motion_cache(cfg['data']['root'], cfg, verbose=True)

        stats = dict(rule_a=0, rule_b=0, rule_c=0, dropped=0)
        loss = loss_sup = loss_unsup = loss_temp = torch.zeros(1, device=device)
        # 逐 iteration 累计，epoch 末打印均值（原先只打印最后一次迭代，容易误导）
        acc = dict(loss=0.0, sup=0.0, unsup=0.0, temp=0.0, n=0, n_unsup=0, n_temp=0)
        for it_i, (bl, bw, bs) in enumerate(semi_loader):
            if it_i % 100 == 0:
                print(f'  [semi e{epoch + 1} it {it_i}/{len(semi_loader)}]', flush=True)
            # ---- L_sup：标注数据（检测 + MEM-Fusion 辅助损失）----
            ub_l = to_ultra_batch(bl, device)
            loss_sup, _ = supervised_loss(student, criterion, ub_l,
                                          fusion_layers, device)

            # ---- Teacher 伪标签：弱增强视图端到端推理（免 NMS）----
            imgs_uw = bw['img12'].to(device)
            nms_dets = teacher.predict(imgs_uw)
            pseudo_targets, pseudo_w, st = build_pseudo_targets(
                nms_dets, bw['motion'], imgsz, cfg)
            for k in stats:
                stats[k] += st[k]

            # ---- L_unsup：Student 强增强视图（逐 GT 加权检测损失）----
            loss_unsup = torch.zeros(1, device=device)
            loss_temp = torch.zeros(1, device=device)
            if len(pseudo_targets):
                ub_u = to_ultra_batch(bs, device,
                                      pseudo=(pseudo_targets, pseudo_w))
                preds_u = student(ub_u['img'])
                loss_unsup, _ = criterion(preds_u, ub_u)
                loss_unsup = loss_unsup.sum()  # 三分量向量 → 标量

                # ---- L_temporal：batch 内相邻帧对的 tracklet 中心平滑 ----
                if lt > 0:
                    for i, j in find_adjacent_pairs(bw['stems']):
                        ci, cj = match_centers(nms_dets[i], nms_dets[j])
                        if len(ci):
                            loss_temp = loss_temp + temporal_smooth_loss(
                                ci.to(device), cj.to(device))

            loss = loss_sup + lam_u * loss_unsup + lt * loss_temp
            opt.zero_grad()
            loss.backward()
            opt.step()
            teacher.update(student)
            acc['loss'] += float(loss.detach())
            acc['sup'] += float(loss_sup.detach())
            acc['unsup'] += float(loss_unsup.detach())
            acc['temp'] += float(loss_temp.detach())
            acc['n'] += 1
            acc['n_unsup'] += int(float(loss_unsup.detach()) != 0.0)
            acc['n_temp'] += int(float(loss_temp.detach()) != 0.0)

        criterion.update()
        n_it = max(acc['n'], 1)
        print(f'[semi {epoch + 1}/{epochs}] λ_u={lam_u:.2f} loss={acc["loss"] / n_it:.4f} '
              f'sup={acc["sup"] / n_it:.4f} unsup={acc["unsup"] / n_it:.4f} '
              f'temp={acc["temp"] / n_it:.4f} '
              f'(unsup批次 {acc["n_unsup"]}/{n_it} temp批次 {acc["n_temp"]}/{n_it}) '
              f'伪标签 a/b/c={stats["rule_a"]}/{stats["rule_b"]}/{stats["rule_c"]}',
              flush=True)
        if (epoch + 1) % 10 == 0 or epoch == epochs - 1:
            _save_ckpt(teacher.ema, cfg, 'semi', epoch + 1)  # 保存 Teacher 权重
    print('[semi] 完成')
    return teacher.ema


# ======================================================================
# 阶段3：微调（全量标注 + 高置信伪标签合并，低学习率收尾）
# ======================================================================
def run_finetune(cfg, device, weights):
    from torch.utils.data import DataLoader
    from mpdet_utils.datasets import semi_collate

    idx = SequenceIndex(cfg['data']['root'], split='train')
    all_stems = idx.all_stems()
    teacher = _build_model(cfg, weights, device)
    teacher.eval()
    pseudo_dir = Path(cfg['data']['root']) / 'labels_pseudo_ft'
    pseudo_dir.mkdir(exist_ok=True)
    _export_high_conf_pseudo(teacher, idx, pseudo_dir, cfg, device)

    ds = SemiDataset(cfg['data']['root'], all_stems, labeled=True, augment='strong',
                     imgsz=cfg['data']['imgsz'])
    ds.label_dir = pseudo_dir  # 切换到"标注+伪标签"合并目录
    loader = DataLoader(ds, batch_size=cfg['train']['batch_size'], shuffle=True,
                        num_workers=cfg['train']['workers'], collate_fn=semi_collate,
                        drop_last=True)

    epochs = cfg['stages']['finetune']['epochs']
    model = _build_model(cfg, weights, device, epochs=epochs)
    model.train()
    criterion = WeightedE2ELoss(model)
    fusion_layers = cfg['model'].get('fusion_layers', [27, 28, 29])
    opt = _build_optimizer(model, cfg, cfg['stages']['finetune']['lr0'])
    lrf = cfg['train']['lrf']
    lf = lambda x: (1 - x / epochs) * (1 - lrf) + lrf  # noqa: E731
    scheduler = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lf)

    for epoch in range(epochs):
        loss = torch.zeros(1)
        for batch in loader:
            ub = to_ultra_batch(batch, device)
            loss, _ = supervised_loss(model, criterion, ub, fusion_layers, device)
            opt.zero_grad()
            loss.backward()
            opt.step()
        scheduler.step()
        criterion.update()
        print(f'[finetune {epoch + 1}/{epochs}] loss={float(loss.detach()):.4f}')
        if (epoch + 1) % 10 == 0 or epoch == epochs - 1:
            _save_ckpt(model, cfg, 'finetune', epoch + 1)
    print('[finetune] 完成')
    return model


@torch.no_grad()
def _export_high_conf_pseudo(teacher, idx, out_dir, cfg, device):
    """用 Teacher 推理全量训练集，导出"高置信且有运动支持"的伪标签并合并标注。"""
    pc = cfg['pseudo']
    imgsz = cfg['data']['imgsz']
    root = Path(cfg['data']['root'])
    t_ema = TeacherEMA(teacher)  # 复用端到端推理封装（teacher 已 eval，EMA 恒等）
    n_written = 0
    for stem in idx.all_stems():
        img12, (h0, w0) = load_img12(root, idx.scenes, stem, imgsz)
        det = t_ema.predict(img12.unsqueeze(0).to(device),
                            conf_thres=pc['tau_high'])[0]

        keep = []
        if det is not None and len(det):
            scene = parse_scene_key(stem)
            cache = root / 'motion_cache' / f'{scene}.npz'
            motion_boxes = np.zeros((0, 4), np.float32)
            if cache.exists():
                bl, _ = MotionPseudoGenerator.load_cache(cache)
                seq = idx.scenes.get(scene, [])
                if stem in seq:
                    fi = seq.index(stem)
                    if fi < len(bl) and len(bl[fi]):
                        mb = bl[fi].astype(np.float32)
                        mb[:, [0, 2]] *= imgsz / max(w0, 1)
                        mb[:, [1, 3]] *= imgsz / max(h0, 1)
                        motion_boxes = mb
            iou = box_iou(det[:, :4].cpu().numpy(), motion_boxes)
            supported = iou.max(axis=1) > pc['support_iou'] if iou.shape[1] \
                else np.zeros(len(det), bool)
            for d, ok in zip(det.cpu().numpy(), supported):
                if ok:
                    x1, x2 = d[0] * w0 / imgsz, d[2] * w0 / imgsz
                    y1, y2 = d[1] * h0 / imgsz, d[3] * h0 / imgsz
                    cx, cy = (x1 + x2) / 2 / w0, (y1 + y2) / 2 / h0
                    w, h = (x2 - x1) / w0, (y2 - y1) / h0
                    keep.append(f'0 {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}')

        lines = []
        ld = root / 'labels' / 'visible'
        if not ld.exists():
            ld = root / 'labels'
        lp = ld / f'{stem}.txt'
        if lp.exists():
            lines = [l for l in lp.read_text(encoding='utf-8').splitlines() if l.strip()]
        lines += keep
        (out_dir / f'{stem}.txt').write_text('\n'.join(lines), encoding='utf-8')
        n_written += 1
    print(f'[finetune] 已导出高置信伪标签并合并标注: {n_written} 帧 → {out_dir}')


# ======================================================================
# 权重保存与主入口
# ======================================================================
def _save_ckpt(model, cfg, stage, epoch):
    """保存权重到 runs/<project>/<name>_<stage>/weights/（整模型 + state_dict 双格式）"""
    out = Path(cfg['project']) / f"{cfg['name']}_{stage}" / 'weights'
    out.mkdir(parents=True, exist_ok=True)
    payload = {'model': model, 'model_state': model.state_dict(), 'epoch': epoch}
    torch.save(payload, out / 'last.pt')
    torch.save(payload, out / 'best.pt')  # 验证接入后按 mAP 更新
    print(f'[ckpt] 已保存 {out}/last.pt')


def main():
    ap = argparse.ArgumentParser(description='MPDet26 三阶段训练入口（YOLO26 基线）')
    ap.add_argument('--config', default='configs/mpdet26.yaml')
    ap.add_argument('--stage', choices=['burnin', 'semi', 'finetune', 'refresh'], required=True)
    ap.add_argument('--weights', default='', help='阶段2/3 的初始权重（上一阶段 best.pt）')
    ap.add_argument('--device', default='0' if torch.cuda.is_available() else 'cpu')
    args = ap.parse_args()

    # 卡死诊断：kill -USR1 <pid> 时向 stderr 打印所有线程的 Python 栈
    import faulthandler
    import signal
    if hasattr(signal, 'SIGUSR1'):
        faulthandler.register(signal.SIGUSR1)

    cfg = load_config(args.config)
    device = torch.device(f'cuda:{args.device}' if args.device.isdigit() and
                          torch.cuda.is_available() else 'cpu')
    print(f'[train] stage={args.stage} device={device}')

    if args.stage == 'burnin':
        run_burnin(cfg, device)
    elif args.stage == 'semi':
        run_semi(cfg, device, args.weights)
    elif args.stage == 'refresh':
        refresh_motion_cache(cfg['data']['root'], cfg, verbose=True)
    else:
        run_finetune(cfg, device, args.weights)


if __name__ == '__main__':
    main()
