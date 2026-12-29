# -*- coding: utf-8 -*-
"""
MPDet26 损失（YOLO26 / ultralytics 8.4 集成）
==============================================

- WeightedDetectionLoss: v8DetectionLoss 扩展，支持 batch["weights"] 逐 GT 权重
  （w_i = s_c·s_m，运动背书进入训练的唯一通道；通过缩放 target_scores 同时
  作用于 cls 与 bbox 回归，TAL 分配逻辑不变）
- WeightedE2ELoss: YOLO26 端到端的一对多 + 一对一包装（含 o2m 衰减调度）
- memfusion_aux_loss: MEM-Fusion 辅助损失（L_field 视差监督 + L_weight 模态权重
  + L_motion 运动引导），逻辑对齐 M3Det ComputeLoss.compute_memfusion_loss
"""

import torch
import torch.nn as nn

from ultralytics.utils.loss import v8DetectionLoss
from ultralytics.utils.tal import make_anchors  # noqa: F401（保持与原版引用一致）

# 时序平滑损失直接复用框架无关实现
from mpdet_utils.loss import temporal_smooth_loss  # noqa: F401


class WeightedDetectionLoss(v8DetectionLoss):
    """v8DetectionLoss + 可选 batch["weights"]（[N]，与 cls/bboxes 行对齐）。"""

    def get_assigned_targets_and_loss(self, preds, batch):
        """与原版一致，仅在 TAL 分配后注入逐 GT 权重。"""
        loss = torch.zeros(3, device=self.device)  # box, cls, dfl/l1
        pred_distri, pred_scores = (
            preds["boxes"].permute(0, 2, 1).contiguous(),
            preds["scores"].permute(0, 2, 1).contiguous(),
        )
        anchor_points, stride_tensor = make_anchors(preds["feats"], self.stride, 0.5)

        dtype = pred_scores.dtype
        batch_size = pred_scores.shape[0]
        imgsz = torch.tensor(preds["feats"][0].shape[2:], device=self.device, dtype=dtype) * self.stride[0]

        targets = torch.cat((batch["batch_idx"].view(-1, 1), batch["cls"].view(-1, 1), batch["bboxes"]), 1)
        targets = self.preprocess(targets.to(self.device), batch_size, scale_tensor=imgsz[[1, 0, 1, 0]])
        gt_labels, gt_bboxes = targets.split((1, 4), 2)
        mask_gt = gt_bboxes.sum(2, keepdim=True).gt_(0.0)

        pred_bboxes = self.bbox_decode(anchor_points, pred_distri)

        _, target_bboxes, target_scores, fg_mask, target_gt_idx = self.assigner(
            pred_scores.detach().sigmoid(),
            (pred_bboxes.detach() * stride_tensor).type(gt_bboxes.dtype),
            anchor_points * stride_tensor,
            gt_labels,
            gt_bboxes,
            mask_gt,
        )

        # ============ MPDet：逐 GT 权重注入（w_i = s_c·s_m） ============
        w = batch.get("weights", None)
        if w is not None:
            w = w.to(self.device).float().view(-1)
            batch_idx = batch["batch_idx"].view(-1).long()
            for b in range(batch_size):
                wb = w[batch_idx == b]  # 与 preprocess 后该图 GT 顺序一致
                fg = fg_mask[b]
                if wb.numel() and fg.any():
                    gi = target_gt_idx[b][fg].clamp(max=wb.numel() - 1)
                    target_scores[b][fg] *= wb[gi].unsqueeze(-1).to(dtype)
        # ==================================================================

        target_scores_sum = max(target_scores.sum(), 1)

        bce_loss = self.bce(pred_scores, target_scores.to(dtype))
        if self.class_weights is not None:
            bce_loss *= self.class_weights
        loss[1] = bce_loss.sum() / target_scores_sum

        if fg_mask.sum():
            loss[0], loss[2] = self.bbox_loss(
                pred_distri, pred_bboxes, anchor_points,
                target_bboxes / stride_tensor, target_scores,
                target_scores_sum, fg_mask, imgsz, stride_tensor,
            )

        loss[0] *= self.hyp.box
        loss[1] *= self.hyp.cls
        loss[2] *= self.hyp.dfl
        return (
            (fg_mask, target_gt_idx, target_bboxes, anchor_points, stride_tensor),
            loss,
            dict(zip(self.loss_names, loss.detach())),
        )


class WeightedE2ELoss:
    """
    YOLO26 端到端损失（WeightedDetectionLoss 版）：一对多 + 一对一，
    o2m 从 0.8 线性衰减到 0.1（与 ultralytics E2ELoss 一致）。
    """

    def __init__(self, model):
        self.one2many = WeightedDetectionLoss(model, tal_topk=10)
        self.one2one = WeightedDetectionLoss(model, tal_topk=7, tal_topk2=1)
        self.updates = 0
        self.total = 1.0
        self.o2m = 0.8
        self.o2o = self.total - self.o2m
        self.o2m_copy = self.o2m
        self.final_o2m = 0.1

    def __call__(self, preds, batch):
        preds = self.one2many.parse_output(preds)
        one2many, one2one = preds["one2many"], preds["one2one"]
        loss_one2many = self.one2many.loss(one2many, batch)
        loss_one2one = self.one2one.loss(one2one, batch)
        return loss_one2many[0] * self.o2m + loss_one2one[0] * self.o2o, loss_one2one[1]

    def update(self):
        """每个 epoch 调用一次：衰减 o2m 权重（需 model.args.epochs）。"""
        self.updates += 1
        epochs = max(getattr(self.one2one.hyp, "epochs", 100) - 1, 1)
        self.o2m = max(1 - self.updates / epochs, 0) * (self.o2m_copy - self.final_o2m) + self.final_o2m
        self.o2o = max(self.total - self.o2m, 0)


def memfusion_aux_loss(caches, batch, device, lam_field=0.1, lam_weight=1.0,
                       lam_motion=0.5):
    """
    MEM-Fusion 辅助损失（逻辑对齐 M3Det compute_memfusion_loss 的附加项）。

    参数:
        caches: 各融合层 FusionCache（offset/w_modal/motion_guide 可为 None）
        batch:  含 batch_idx [N]、bboxes [N,4]（归一化 xywh）、disp [N,2]（归一化 dx,dy）
    返回:
        total: 标量损失；items: dict 各分量（日志用）
    """
    total = torch.tensor(0.0, device=device)
    acc = dict(field=0.0, weight=0.0, motion=0.0)
    valid = 0

    b_idx = batch["batch_idx"].view(-1).long().to(device)
    centers = batch["bboxes"][:, :2].to(device)  # 归一化 cx, cy
    disp = batch.get("disp", None)
    disp = disp.to(device) if disp is not None else torch.zeros((len(b_idx), 2), device=device)

    for cache in caches:
        if cache is None or cache.offset is None:
            continue
        offset, w_modal, motion_guide = cache.offset, cache.w_modal, cache.motion_guide
        B, _, H, W = offset.shape
        valid += 1

        # GT 空间掩码与真实视差图
        mask = torch.zeros((B, 1, H, W), device=device)
        gt_offset = torch.zeros((B, 2, H, W), device=device)
        if len(b_idx):
            gx = (centers[:, 0] * W).long().clamp(0, W - 1)
            gy = (centers[:, 1] * H).long().clamp(0, H - 1)
            mask[b_idx, 0, gy, gx] = 1.0
            gt_offset[b_idx, 0, gy, gx] = disp[:, 0] * W
            gt_offset[b_idx, 1, gy, gx] = disp[:, 1] * H

        # L_field：目标区域 Smooth-L1 逼近真实视差 + 背景 L2 防撕裂
        loss_field = (nn.functional.smooth_l1_loss(offset * mask, gt_offset * mask,
                                                   reduction='sum') / (mask.sum() + 1e-9)
                      + 0.1 * torch.mean((offset * (1 - mask)) ** 2))
        # L_weight：有/无目标的模态权重约束
        weight_label = (mask.view(B, -1).sum(dim=1) > 0).float().view(-1, 1, 1, 1)
        if w_modal.shape[2] > 1:
            loss_weight = torch.mean((weight_label - w_modal.mean(dim=[2, 3], keepdim=True)) ** 2)
        else:
            loss_weight = torch.mean((weight_label - w_modal) ** 2)
        # L_motion：运动引导场与 GT 掩码 BCE
        motion_gt = mask if motion_guide.shape[2:] == mask.shape[2:] else \
            nn.functional.interpolate(mask, size=motion_guide.shape[2:], mode='nearest')
        with torch.amp.autocast('cuda', enabled=False):
            loss_motion = nn.functional.binary_cross_entropy(
                motion_guide.float(), motion_gt.float())

        total = total + lam_field * loss_field + lam_weight * loss_weight + lam_motion * loss_motion
        acc['field'] += float(loss_field.detach())
        acc['weight'] += float(loss_weight.detach())
        acc['motion'] += float(loss_motion.detach())

    if valid > 0:
        total = total / valid
        acc = {k: v / valid for k, v in acc.items()}
    return total, acc
