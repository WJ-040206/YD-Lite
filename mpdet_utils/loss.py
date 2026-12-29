# -*- coding: utf-8 -*-
"""
MPDet 损失函数
==============

1. WeightedComputeLoss：在 YOLOv5 v7.0 ComputeLoss 基础上增加
   伪标签逐目标权重通道 w_i（运动背书进入训练的唯一通道）：
       L_unsup = Σ_i w_i · (L_box_i + L_cls_i)
   标注数据走同一入口、w_i=1 时退化为标准 YOLOv5 损失（L_sup）。
2. temporal_smooth_loss：同 tracklet 相邻帧预测框中心偏移的 L2 平滑正则（L_temporal）。

总损失（train.py 组装）：
    L = L_sup + λ_u · L_unsup + λ_t · L_temporal

实现说明：为避免对 YOLOv5 源码做任何改动，这里完整重写了 v7.0 风格的
ComputeLoss（逻辑对齐 ultralytics/yolov5 v7.0 utils/loss.py），仅在
box/cls 分支加入 per-target 权重张量。anchor 匹配、obj 损失与原版一致。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def smooth_BCE(eps=0.1):
    """标签平滑的正/负目标值（与 YOLOv5 一致）"""
    return 1.0 - 0.5 * eps, 0.5 * eps


class BCEBlurWithLogitsLoss(nn.Module):
    """带位置先验模糊阈值的 BCE（YOLOv5 obj 分支可选，默认不用）"""

    def __init__(self, alpha=0.0):
        super().__init__()
        self.loss_fcn = nn.BCEWithLogitsLoss(reduction='none')
        self.alpha = alpha

    def forward(self, pred, true):
        loss = self.loss_fcn(pred, true)
        pred = torch.sigmoid(pred)
        dx = pred - true
        alpha_factor = 1 - torch.exp((dx - 1) / (self.alpha + 1e-4))
        loss *= alpha_factor
        return loss.mean(1).sum(0)


class WeightedComputeLoss:
    """
    YOLOv5 v7.0 风格 ComputeLoss + 逐目标权重通道。

    参数:
        model: 检测模型（需有 model.model[-1] Detect 头，含 anchors/stride 等属性）

    调用:
        compute = WeightedComputeLoss(model)
        loss, loss_items = compute(pred, targets, weights=None)
        - targets: [N, 6] (batch_idx, cls, cx, cy, w, h)，归一化
        - weights: [N] 逐目标权重 w_i；None 等价于全 1（即标准监督损失）
    返回:
        loss: 标量；loss_items: (lbox, lobj, lcls) 分离项
    """

    def __init__(self, model, autobalance=False):
        device = next(model.parameters()).device
        self.device = device
        h = model.hyp if hasattr(model, 'hyp') else model.args  # 超参数
        get = (lambda k: h.get(k) if hasattr(h, 'get') else getattr(h, k))
        self.sort_obj_iou = False
        BCEcls = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([1.0], device=device), reduction='none')
        BCEobj = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([1.0], device=device), reduction='none')
        self.cp, self.cn = smooth_BCE(eps=get('label_smoothing') or 0.0)
        self.balance = {3: [4.0, 1.0, 0.4]}.get(_detect_nl(model), [4.0, 1.0, 0.25, 0.06, 0.02])
        self.ssi = 0
        self.BCEcls, self.BCEobj = BCEcls, BCEobj
        self.gr = 1.0
        self.autobalance = autobalance
        # 三个损失项系数
        self.box = get('box') or 0.05
        self.cls = get('cls') or 0.5
        self.obj = get('obj') or 1.0
        self.na = None  # 延迟到 build_targets 初始化
        self.nc = model.model[-1].nc
        self.nl = _detect_nl(model)
        self.anchors = model.model[-1].anchors
        self.na = model.model[-1].na

    def __call__(self, p, targets, weights=None):
        lcls = torch.zeros(1, device=self.device)
        lbox = torch.zeros(1, device=self.device)
        lobj = torch.zeros(1, device=self.device)
        tcls, tbox, indices, anchors, tw = self.build_targets(p, targets, weights)

        for i, pi in enumerate(p):  # 逐检测层
            b, a, gj, gi = indices[i]
            tobj = torch.zeros(pi.shape[:4], dtype=pi.dtype, device=self.device)
            n = b.shape[0]
            if n:
                # 预测分支：pi[b, a, gj, gi] → [n, 5+nc]
                pxy, pwh, _, pcls = pi[b, a, gj, gi].split((2, 2, 1, self.nc), 1)
                pxy = pxy.sigmoid() * 2 - 0.5
                pwh = (pwh.sigmoid() * 2) ** 2 * anchors[i]
                pbox = torch.cat((pxy, pwh), 1)
                iou = bbox_iou(pbox, tbox[i], CIoU=True).squeeze()
                w = tw[i].to(lbox.dtype)                      # 逐目标权重 w_i
                wsum = w.sum().clamp(min=1e-8)
                lbox += ((1.0 - iou) * w).sum() / wsum        # 加权均值，保持 v7 尺度约定

                iou = iou.detach().clamp(0).type(tobj.dtype)
                tobj[b, a, gj, gi] = iou

                if self.nc > 1:  # 单类别（drones）时无 cls 分支损失
                    t = torch.full_like(pcls, self.cn, device=self.device)
                    t[range(n), tcls[i]] = self.cp
                    lcls += (self.BCEcls(pcls, t) * w.unsqueeze(1)).sum() / wsum

            obji = self.BCEobj(pi[..., 4], tobj).mean()
            if self.autobalance:
                obji = obji * self.balance[i]
            lobj += obji

        lbox *= self.box
        lobj *= self.obj
        lcls *= self.cls
        bs = p[0].shape[0]  # batch size（v7 尺度约定：均值 × hyp × bs）
        loss = (lbox + lobj + lcls) * bs
        return loss, torch.cat((lbox, lobj, lcls)).detach()

    def build_targets(self, p, targets, weights):
        """anchor 匹配（对齐 YOLOv5 v7.0），并把逐目标权重同步广播到各检测层"""
        na, nt = self.na, targets.shape[0]
        tcls, tbox, indices, anch, tw = [], [], [], [], []
        gain = torch.ones(7, device=self.device)
        ai = torch.arange(na, device=self.device).float().view(na, 1).repeat(1, nt)
        targets = torch.cat((targets.repeat(na, 1, 1), ai[..., None]), 2)  # 追加 anchor 索引
        if weights is None:
            weights = torch.ones(nt, device=self.device)
        weights = weights.repeat(na, 1)  # [na, nt]

        g = 0.5
        off = torch.tensor([[0, 0], [1, 0], [0, 1], [-1, 0], [0, -1]],
                           device=self.device).float() * g

        for i in range(self.nl):
            anchors, shape = self.anchors[i], p[i].shape
            gain[2:6] = torch.tensor(shape)[[3, 2, 3, 2]]
            t = targets * gain
            if nt:
                r = t[..., 4:6] / anchors[:, None]
                j = torch.max(r, 1 / r).max(2)[0] < 4.0  # anchor_t=4.0（v7 默认）
                t = t[j]
                w = weights[j]
                gxy = t[:, 2:4]
                gxi = gain[[2, 3]] - gxy
                j, k = ((gxy % 1 < g) & (gxy > 1)).T
                l, m = ((gxi % 1 < g) & (gxi > 1)).T
                j = torch.stack((torch.ones_like(j), j, k, l, m))
                t = t.repeat((5, 1, 1))[j]
                w = w.repeat((5, 1))[j]
                offsets = (torch.zeros_like(gxy)[None] + off[:, None])[j]
            else:
                t = targets[0]
                w = weights[0]
                offsets = 0

            bc, gxy, gwh, a = t.chunk(4, 1)
            a, (b, c) = a.long().view(-1), bc.long().T
            gij = (gxy - offsets).long()
            gi, gj = gij.T
            indices.append((b, a, gj.clamp_(0, shape[2] - 1), gi.clamp_(0, shape[3] - 1)))
            tbox.append(torch.cat((gxy - gij, gwh), 1))
            anch.append(anchors[a])
            tcls.append(c)
            tw.append(w)
        return tcls, tbox, indices, anch, tw


def _detect_nl(model):
    """检测层数（3 或 4）"""
    return model.model[-1].nl if hasattr(model.model[-1], 'nl') else len(model.model[-1].anchors)


def bbox_iou(box1, box2, CIoU=False, eps=1e-7):
    """CIoU（与 YOLOv5 v7.0 一致），box 格式 xywh"""
    b1_x1, b1_x2 = box1[..., 0] - box1[..., 2] / 2, box1[..., 0] + box1[..., 2] / 2
    b1_y1, b1_y2 = box1[..., 1] - box1[..., 3] / 2, box1[..., 1] + box1[..., 3] / 2
    b2_x1, b2_x2 = box2[..., 0] - box2[..., 2] / 2, box2[..., 0] + box2[..., 2] / 2
    b2_y1, b2_y2 = box2[..., 1] - box2[..., 3] / 2, box2[..., 1] + box2[..., 3] / 2
    inter = (torch.min(b1_x2, b2_x2) - torch.max(b1_x1, b2_x1)).clamp(0) * \
            (torch.min(b1_y2, b2_y2) - torch.max(b1_y1, b2_y1)).clamp(0)
    w1, h1 = b1_x2 - b1_x1, b1_y2 - b1_y1 + eps
    w2, h2 = b2_x2 - b2_x1, b2_y2 - b2_y1 + eps
    union = w1 * h1 + w2 * h2 - inter + eps
    iou = inter / union
    if CIoU:
        cw = torch.max(b1_x2, b2_x2) - torch.min(b1_x1, b2_x1)
        ch = torch.max(b1_y2, b2_y2) - torch.min(b1_y1, b2_y1)
        c2 = cw ** 2 + ch ** 2 + eps
        rho2 = ((b2_x1 + b2_x2 - b1_x1 - b1_x2) ** 2 +
                (b2_y1 + b2_y2 - b1_y1 - b1_y2) ** 2) / 4
        v = (4 / 3.141592653589793 ** 2) * torch.pow(torch.atan(w2 / h2) - torch.atan(w1 / h1), 2)
        with torch.no_grad():
            alpha = v / (v - iou + (1 + eps))
        return iou - (rho2 / c2 + v * alpha)
    return iou


def temporal_smooth_loss(centers_t: torch.Tensor, centers_t1: torch.Tensor) -> torch.Tensor:
    """
    L_temporal：同 tracklet 相邻帧预测框中心偏移的 L2 平滑正则。

    参数:
        centers_t:  [K, 2] 第 t 帧同 tracklet 目标的预测中心 (cx, cy)，像素或归一化均可
        centers_t1: [K, 2] 第 t+1 帧对应预测中心

    返回:
        标量：相邻帧中心偏移量的均方值；无匹配时返回 0
    """
    if centers_t.numel() == 0 or centers_t1.numel() == 0:
        return torch.zeros(1, device=centers_t.device).squeeze()
    return F.mse_loss(centers_t1.float(), centers_t.float())
