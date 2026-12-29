#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
MPDet26 评估脚本（YOLO26 基线，12 通道输入，单类别 mAP）
==========================================================

用法：
    python val_mpdet26.py --config configs/mpdet26.yaml \
        --weights runs/mpdet26/exp_finetune/weights/best.pt \
        --split test

输出：mAP@0.5、mAP@[0.5:0.95]、逐 IoU 阈值明细 CSV。

实现说明：mAP 计算自包含（101 点插值，与 COCO 口径一致）；YOLO26 端到端
推理免 NMS，直接按 conf 阈值过滤；输入与 MPDet26 契约一致：12 通道
[RGB_t | IR_t | RGB_t-1 | RGB_t-2]，邻帧越出场景用当前帧代替。
"""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch

FILE = Path(__file__).resolve()
ROOT = FILE.parent
sys.path.insert(0, str(ROOT))

from mpdet_utils.datasets import SequenceIndex, load_img12  # noqa: E402
from mpdet_utils.motion_pseudo import box_iou  # noqa: E402
from train_mpdet26 import load_config, _build_model  # noqa: E402


# ======================================================================
# 标注读取与 mAP 计算（101 点插值，单类别）
# ======================================================================
def load_gt(label_path: Path, w: int, h: int):
    """YOLO 格式标注 → xyxy 像素坐标"""
    if not label_path.exists():
        return np.zeros((0, 4), np.float32)
    boxes = []
    for line in label_path.read_text(encoding='utf-8').splitlines():
        p = line.split()
        if len(p) >= 5:
            _, cx, cy, bw, bh = map(float, p[:5])
            boxes.append([(cx - bw / 2) * w, (cy - bh / 2) * h,
                          (cx + bw / 2) * w, (cy + bh / 2) * h])
    return np.asarray(boxes, np.float32) if boxes else np.zeros((0, 4), np.float32)


def compute_ap_at_iou(all_scores, all_matches, n_gt):
    """单 IoU 阈值下的 AP（101 点插值）。"""
    if n_gt == 0 or len(all_scores) == 0:
        return 0.0
    order = np.argsort(-all_scores)
    tp = all_matches[order].astype(np.float64)
    fp = 1.0 - tp
    cum_tp = np.cumsum(tp)
    cum_fp = np.cumsum(fp)
    recall = cum_tp / n_gt
    precision = cum_tp / np.maximum(cum_tp + cum_fp, 1e-9)
    recall_levels = np.linspace(0, 1, 101)
    ap = 0.0
    for r in recall_levels:
        mask = recall >= r
        ap += precision[mask].max() if mask.any() else 0.0
    return ap / 101.0


def resolve_label_dir(data_root):
    """标签目录自适应：优先 labels/visible（TMRGBT-U2U 实际布局），退化 labels/。"""
    lv = Path(data_root) / 'labels' / 'visible'
    return lv if lv.exists() else Path(data_root) / 'labels'


@torch.no_grad()
def infer_frame(model, img12, device, conf_thres):
    """端到端推理单帧 → [N,6]（xyxy, conf, cls）numpy，imgsz 尺度。"""
    preds = model(img12.unsqueeze(0).to(device))
    y = preds[0] if isinstance(preds, (list, tuple)) else preds
    if getattr(model, 'end2end', False):
        d = y[0]
        keep = d[:, 4] > conf_thres
        d = d[keep]
        if len(d) == 0:
            return np.zeros((0, 6), np.float32)
        cls = d[:, 5:].argmax(dim=1, keepdim=True).float() if d.shape[-1] > 5 \
            else torch.zeros((len(d), 1), device=d.device)
        return torch.cat([d[:, :4], d[:, 4:5], cls], dim=1).cpu().numpy()
    from ultralytics.utils.ops import non_max_suppression
    det = non_max_suppression(y, conf_thres, 0.45)[0]
    return det.cpu().numpy() if det is not None else np.zeros((0, 6), np.float32)


# ======================================================================
# 逐帧推理与统计（12 通道输入）
# ======================================================================
def evaluate(model, idx: SequenceIndex, data_root, imgsz, device,
             conf_thres=0.001, iou_thrs=np.linspace(0.5, 0.95, 10)):
    """逐帧推理并统计各 IoU 阈值下的 TP/FP，返回 (ap50, ap5095, rows)。"""
    all_scores = []
    all_tp = {float(t): [] for t in iou_thrs}
    n_gt_total = 0
    rows = []
    data_root = Path(data_root)

    for stem in idx.all_stems():
        img12, (h0, w0) = load_img12(data_root, idx.scenes, stem, imgsz)
        gt = load_gt(resolve_label_dir(data_root) / f'{stem}.txt', w0, h0)
        n_gt_total += len(gt)

        det = infer_frame(model, img12, device, conf_thres)
        if len(det) == 0:
            continue
        det[:, [0, 2]] *= w0 / imgsz  # 回原图尺度
        det[:, [1, 3]] *= h0 / imgsz
        boxes, scores = det[:, :4], det[:, 4]
        all_scores.extend(scores.tolist())

        iou = box_iou(boxes, gt) if len(gt) else np.zeros((len(boxes), 0), np.float32)
        for thr in iou_thrs:
            matched_gt = set()
            for bi in np.argsort(-scores):  # 按置信度匹配，每个 GT 只算一次 TP
                if iou.shape[1] == 0:
                    all_tp[float(thr)].append(False)
                    continue
                gi = int(iou[bi].argmax())
                ok = iou[bi, gi] >= thr and gi not in matched_gt
                if ok:
                    matched_gt.add(gi)
                all_tp[float(thr)].append(bool(ok))

    all_scores = np.asarray(all_scores)
    aps = []
    for thr in iou_thrs:
        ap = compute_ap_at_iou(all_scores, np.asarray(all_tp[float(thr)]), n_gt_total)
        aps.append(ap)
        rows.append([f'IoU={thr:.2f}', f'{ap:.4f}'])
    return aps[0], float(np.mean(aps)), rows


def main():
    ap = argparse.ArgumentParser(description='MPDet26 评估（12 通道，YOLO26 基线）')
    ap.add_argument('--config', default='configs/mpdet26.yaml')
    ap.add_argument('--weights', required=True)
    ap.add_argument('--split', default='test')
    ap.add_argument('--conf-thres', type=float, default=0.001)
    ap.add_argument('--device', default='0' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--out', default='runs/val_mpdet26_results.csv')
    args = ap.parse_args()

    cfg = load_config(args.config)
    device = torch.device(f'cuda:{args.device}' if args.device.isdigit() and
                          torch.cuda.is_available() else 'cpu')
    model = _build_model(cfg, args.weights, device)
    model.eval()

    idx = SequenceIndex(cfg['data']['root'], split=args.split)
    print(f'[val] {args.split} 共 {len(idx.all_stems())} 帧'
          f'（{len(idx.scenes)} 个场景），开始评估 …')
    ap50, ap5095, rows = evaluate(model, idx, cfg['data']['root'],
                                  cfg['data']['imgsz'], device, args.conf_thres)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['metric', 'value'])
        w.writerow(['mAP@0.5', f'{ap50:.4f}'])
        w.writerow(['mAP@[0.5:0.95]', f'{ap5095:.4f}'])
        w.writerows(rows)

    print(f'\n========== 评估结果（{args.split}） ==========')
    print(f'mAP@0.5        = {ap50:.4f}')
    print(f'mAP@[0.5:0.95] = {ap5095:.4f}')
    print(f'明细已保存: {out.resolve()}')


if __name__ == '__main__':
    main()
