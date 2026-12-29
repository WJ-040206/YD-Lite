# -*- coding: utf-8 -*-
"""
MPDet26 预训练主干迁移
=========================

把 Ultralytics 官方 YOLO26 预训练权重（如 yolo26n.pt）的主干部分
迁移到 MPDet26 的 RGB / IR 双主干，加速收敛。

层映射（n 尺度，channels 完全一致）：
    yolo26.yaml 主干层 0..10  →  MPDet26 RGB 主干层 4..14
    yolo26.yaml 主干层 0..10  →  MPDet26 IR  主干层 15..26

说明：
- 两个主干的首层 Conv 输入均为 3 通道（ModalitySelector 之后），
  与官方权重形状一致，可直接拷贝；
- 运动分支（TriFrameMotion 无参数 / MotionMamba26）与 MEMFusion26、
  P2 检测头为新增结构，保持随机初始化，从零训练；
- 形状不匹配的键会被跳过并计数报告，不会静默吞错。
"""

from pathlib import Path

import torch

# yolo26 官方主干层号 → MPDet26 层号偏移
SRC_BACKBONE = list(range(0, 11))     # yolo26.yaml 层 0..10
RGB_OFFSET = 4                        # MPDet26 RGB 主干起始层（4..14）
IR_OFFSET = 16                        # MPDet26 IR 主干起始层（16..26；层15 为 ModalitySelector）


def _load_state(source):
    """从 .pt 文件 / ultralytics 模型名加载 state_dict。"""
    p = Path(str(source))
    if not p.exists():
        try:  # 支持 'yolo26n.pt' 这类官方资产名，走 ultralytics 下载
            from ultralytics.utils.downloads import attempt_download_asset
            p = Path(attempt_download_asset(str(source)))
        except Exception as e:  # noqa: BLE001
            raise FileNotFoundError(f'预训练权重不存在且无法下载: {source}（{e}）')
    ckpt = torch.load(str(p), map_location='cpu', weights_only=False)
    state = ckpt['model'].float().state_dict() if isinstance(ckpt, dict) and \
        hasattr(ckpt.get('model', None), 'state_dict') else ckpt
    return state


def load_pretrained_backbones(model, source, verbose=True):
    """
    将 YOLO26 官方预训练主干权重复制到 MPDet26 的 RGB/IR 双主干。

    参数:
        model:  MPDet26Model 实例
        source: 预训练权重路径或官方资产名（如 'yolo26n.pt'）
    返回:
        (matched, skipped): 匹配拷贝 / 跳过的张量数量
    """
    src = _load_state(source)
    own = model.state_dict()
    transfer, skipped = {}, []

    for s_layer in SRC_BACKBONE:
        prefix = f'model.{s_layer}.'
        for key, tensor in src.items():
            if not key.startswith(prefix):
                continue
            suffix = key[len(prefix):]
            for offset in (RGB_OFFSET, IR_OFFSET):
                tgt_key = f'model.{s_layer + offset}.{suffix}'
                if tgt_key in own and own[tgt_key].shape == tensor.shape:
                    transfer[tgt_key] = tensor
                elif tgt_key in own:
                    skipped.append(f'{tgt_key}（形状 {tuple(tensor.shape)} → '
                                   f'{tuple(own[tgt_key].shape)}）')

    model.load_state_dict(transfer, strict=False)
    matched = len(transfer)
    if verbose:
        print(f'[pretrain] 从 {source} 迁移主干权重: {matched} 个张量 '
              f'（RGB+IR 双主干各 {matched // 2} 个）')
        if skipped:
            print(f'[pretrain] 跳过形状不匹配: {len(skipped)} 个')
            for s in skipped[:5]:
                print(f'    - {s}')
    return matched, skipped


def set_backbone_frozen(model, frozen=True, verbose=True):
    """
    冻结/解冻 RGB+IR 双主干（层 4..14 与 16..26），供 burn-in 前期锁定预训练特征。

    运动分支、MEMFusion26 与检测头始终保持可训练。
    """
    layers = list(range(RGB_OFFSET, 15)) + list(range(IR_OFFSET, 27))
    n = 0
    for i in layers:
        for p in model.model[i].parameters():
            p.requires_grad_(not frozen)
            n += 1
    if verbose:
        print(f'[freeze] 双主干 {"冻结" if frozen else "解冻"}（{n} 个参数张量）')
