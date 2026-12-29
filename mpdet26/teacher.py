# -*- coding: utf-8 -*-
"""
MPDet26 Teacher（EMA）与伪标签在线裁决
=========================================

- TeacherEMA: EMA α=0.999，eval + no_grad 前向；YOLO26 端到端输出免 NMS，
  直接按置信度阈值过滤（非 end2end 时回退 ultralytics NMS）
- build_pseudo_targets: Teacher 检测 × MPG 运动框 → 双阈值裁决 → 无监督训练目标
- find_adjacent_pairs / match_centers: L_temporal 的 batch 内相邻帧中心匹配
"""

import math
from copy import deepcopy

import numpy as np
import torch

from mpdet_utils.motion_pseudo import adjudicate, box_iou


class TeacherEMA:
    """EMA Teacher：由 Student 指数滑动平均更新（α=0.999），eval + no_grad 前向。"""

    def __init__(self, student, decay=0.999, tau=2000):
        self.ema = deepcopy(student).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)
        self.decay = decay
        self.tau = tau
        self.updates = 0

    @torch.no_grad()
    def update(self, student):
        self.updates += 1
        d = self.decay * (1 - math.exp(-self.updates / self.tau))
        msd = student.state_dict()
        for k, v in self.ema.state_dict().items():
            if v.dtype.is_floating_point:
                v *= d
                v += (1 - d) * msd[k].detach()

    @torch.no_grad()
    def predict(self, img12, conf_thres=0.05, iou_thres=0.45, max_det=100):
        """
        弱增强无标注批次推理，返回 List[Tensor [N,6]]（xyxy, conf, cls）。

        YOLO26 end2end：eval 前向返回 (y, raw)，y 为免 NMS 推理输出
        [B, N, 4+1+nc]（xyxy 像素坐标），直接阈值过滤即可。
        """
        self.ema.eval()
        preds = self.ema(img12)
        y = preds[0] if isinstance(preds, (list, tuple)) else preds
        if getattr(self.ema, 'end2end', False):
            dets = []
            nc_cols = y.shape[-1] - 5
            for b in range(y.shape[0]):
                d = y[b]
                conf = d[:, 4]
                keep = conf > conf_thres
                d = d[keep]
                if nc_cols >= 1 and d.shape[-1] > 5:
                    cls = d[:, 5:].argmax(dim=1, keepdim=True).float()
                else:
                    cls = torch.zeros((len(d), 1), device=d.device)
                dets.append(torch.cat([d[:, :4], d[:, 4:5], cls], dim=1))
            return dets
        # 非端到端回退：ultralytics NMS
        from ultralytics.utils.ops import non_max_suppression
        return non_max_suppression(y, conf_thres, iou_thres, max_det=max_det)


def build_pseudo_targets(nms_dets, motion_batch, imgsz, cfg):
    """
    Teacher 检测结果 × MPG 运动框 → 双阈值裁决 → 无监督训练目标。

    返回: targets [K,6]（batch,cls=0,cx,cy,w,h 归一化）, weights [K], stats dict
    """
    pc = cfg['pseudo']
    targets, weights = [], []
    stats = dict(rule_a=0, rule_b=0, rule_c=0, dropped=0)
    ignore_motion = pc.get('ignore_motion', False)  # 消融 A4：伪标签裁决不看运动支持

    for bi, det in enumerate(nms_dets):
        if det is None or len(det) == 0:
            continue
        mb = motion_batch[motion_batch[:, 0] == bi]
        det_np = det.detach().cpu().numpy()
        det_boxes, det_scores = det_np[:, :4], det_np[:, 4]
        if ignore_motion:
            motion_boxes = np.zeros((0, 4), np.float32)
            motion_scores = np.zeros((0,), np.float32)
        else:
            motion_boxes = mb[:, 1:5].cpu().numpy() if len(mb) else np.zeros((0, 4), np.float32)
            motion_scores = mb[:, 5].cpu().numpy() if len(mb) else np.zeros((0,), np.float32)

        keep_boxes, keep_w, keep_labels = adjudicate(
            det_boxes, det_scores, motion_boxes, motion_scores,
            tau_high=pc['tau_high'], tau_low=pc['tau_low'],
            support_iou=pc['support_iou'], suspect_weight=pc['suspect_weight'])

        if not pc.get('use_mid_rescue', True) and len(keep_labels):  # 消融：关捞回
            keep = keep_labels != 1
            stats['dropped'] += int((~keep).sum())
            keep_boxes, keep_w, keep_labels = keep_boxes[keep], keep_w[keep], keep_labels[keep]

        stats['rule_a'] += int((keep_labels == 0).sum())
        stats['rule_b'] += int((keep_labels == 1).sum())
        stats['rule_c'] += int((keep_labels == 2).sum())

        for box, w in zip(keep_boxes, keep_w):
            x1, y1, x2, y2 = box / imgsz
            targets.append([bi, 0, (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1])
            weights.append(float(w))

    if not targets:
        return torch.zeros((0, 6)), torch.zeros(0), stats
    return (torch.tensor(targets, dtype=torch.float32),
            torch.tensor(weights, dtype=torch.float32), stats)


def find_adjacent_pairs(stems):
    """batch 内找同场景相邻帧对，返回 [(i, j)]。

    兼容隔帧采样（帧号差可为 5 或其他值）：同场景样本按帧号排序后，
    配对 batch 内实际存在的相邻两项，不再要求帧号严格 +1。
    """
    def key(s):
        p = s.split('_')
        return '_'.join(p[:2]), int(p[-1]) if p[-1].isdigit() else -1

    scenes = {}
    for bi, s in enumerate(stems):
        scene, fno = key(s)
        scenes.setdefault(scene, []).append((fno, bi))

    pairs = []
    for items in scenes.values():
        items.sort()
        for (f0, bi), (f1, bj) in zip(items[:-1], items[1:]):
            if f0 >= 0 and f1 > f0:
                pairs.append((bi, bj))
    return pairs


def match_centers(det_i, det_j, iou_thr=0.1):
    """贪心 IoU 匹配两帧检测框中心，返回 (centers_i, centers_j)"""
    if det_i is None or det_j is None or len(det_i) == 0 or len(det_j) == 0:
        return torch.zeros((0, 2)), torch.zeros((0, 2))
    iou = box_iou(det_i[:, :4].cpu().numpy(), det_j[:, :4].cpu().numpy())
    ci = (det_i[:, :2] + det_i[:, 2:4]) / 2
    cj = (det_j[:, :2] + det_j[:, 2:4]) / 2
    pi, pj, used = [], [], set()
    if iou.size:
        for a in np.argsort(-iou.max(axis=1)):
            b = int(iou[a].argmax())
            if iou[a, b] >= iou_thr and b not in used:
                pi.append(ci[a]); pj.append(cj[b]); used.add(b)
    if not pi:
        return torch.zeros((0, 2)), torch.zeros((0, 2))
    return torch.stack(pi), torch.stack(pj)
