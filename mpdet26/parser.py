# -*- coding: utf-8 -*-
"""
MPDet26 模型解析器与模型类（ultralytics 8.4 集成）
====================================================

ultralytics 的 parse_model 对未知模块只做 `c2 = ch[f]` 处理：
- 多输入（from 为列表）的自定义模块会直接报错；
- 改变通道数的自定义模块会污染后续通道簿记。

因此这里 vendored 一份 ultralytics 8.4 的 parse_model，并为本项目的
5 个自定义模块增加通道簿记分支（与 M3Det 当年改 yolo.py 的方式等价）。
依赖固定为 ultralytics==8.4.x（见 requirements.txt）。
"""

import ast
import contextlib
from copy import deepcopy

import torch

import ultralytics.nn.tasks as _tasks
from ultralytics.nn.tasks import (  # noqa: F401
    AIFI, A2C2f, ADown, AConv, Bottleneck, BottleneckCSP, C1, C2, C2f, C2fAttn,
    C2fCIB, C2fPSA, C2PSA, C3, C3Ghost, C3TR, C3k2, C3x, CBFuse, CBLinear,
    Classify, Concat, Conv, ConvTranspose, DWConv, DWConvTranspose2d, Depth,
    Detect, ELAN1, Focus, GhostBottleneck, GhostConv, HGBlock, HGStem,
    ImagePoolingAttn, OBB, OBB26, PSA, Pose, Pose26, RTDETRDecoder, RepC3,
    RepNCSPELAN4, ResNetLayer, SCDown, SPP, SPPELAN, SPPF, Segment, Segment26,
    SemanticSegment, TorchVision, Index, WorldDetect, YOLOEDetect, YOLOESegment,
    YOLOESegment26, v10Detect, DetectionModel,
)
from ultralytics.utils import LOGGER, colorstr
from ultralytics.utils.ops import make_divisible

from mpdet26.modules import (AddFusion26, InputSplitter, MEMFusion26,
                             ModalitySelector, MotionMamba26, TriFrameMotion,
                             ZeroGuide)

__all__ = ["parse_model_mpdet", "MPDet26Model"]


def parse_model_mpdet(d, ch, verbose=True):
    """
    ultralytics 8.4 parse_model 的 MPDet26 扩展版。

    相对原版新增的分支（其余逻辑与原版逐行一致）：
        InputSplitter:    c2 = ch[f]（12，仅簿记；下游模块自行解包列表）
        TriFrameMotion:   c2 = 1（输出单通道运动图）
        MotionMamba26:    args = [ch[f], *args]，c2 = 1（输出单通道引导场）
        ModalitySelector: c2 = 3（每个模态 3 通道）
        MEMFusion26:      c2 = make_divisible(min(c, max_channels)*width, 8)
    """
    legacy = True  # backward compatibility for v3/v5/v8/v9 models
    max_channels = float("inf")
    nc, act, scales, end2end = (d.get(x) for x in ("nc", "activation", "scales", "end2end"))
    reg_max = d.get("reg_max", 16)
    depth, width, kpt_shape = (d.get(x, 1.0) for x in ("depth_multiple", "width_multiple", "kpt_shape"))
    scale = d.get("scale")
    if scales:
        if not scale:
            scale = next(iter(scales.keys()))
            LOGGER.warning(f"no model scale passed. Assuming scale='{scale}'.")
        depth, width, max_channels = scales[scale]

    restricted = _tasks._SafeLoad.restricted()
    if act:
        Conv.default_act = _tasks._SafeLoad.activation(act) if restricted else eval(act)
        if verbose:
            LOGGER.info(f"{colorstr('activation:')} {act}")

    if verbose:
        LOGGER.info(f"\n{'':>3}{'from':>20}{'n':>3}{'params':>10}  {'module':<45}{'arguments':<30}")
    ch = [ch]
    layers, save, c2 = [], [], ch[-1]
    base_modules = frozenset(
        {
            Classify, Conv, ConvTranspose, GhostConv, Bottleneck, GhostBottleneck,
            SPP, SPPF, C2fPSA, C2PSA, DWConv, Focus, BottleneckCSP, C1, C2, C2f,
            C3k2, RepNCSPELAN4, ELAN1, ADown, AConv, SPPELAN, C2fAttn, C3, C3TR,
            C3Ghost, torch.nn.ConvTranspose2d, DWConvTranspose2d, C3x, RepC3, PSA,
            SCDown, C2fCIB, A2C2f,
        }
    )
    repeat_modules = frozenset(
        {
            BottleneckCSP, C1, C2, C2f, C3k2, C2fAttn, C3, C3TR, C3Ghost, C3x,
            RepC3, C2fPSA, C2fCIB, C2PSA, A2C2f,
        }
    )
    for i, (f, n, m, args) in enumerate(d["backbone"] + d["head"]):  # from, number, module, args
        m = (
            getattr(torch.nn, m[3:])
            if m.startswith("nn.")
            else getattr(__import__("torchvision").ops, m[16:])
            if m.startswith("torchvision.ops.")
            else _MPDET_MODULES.get(m) or _tasks.__dict__[m]
        )
        if restricted and not (isinstance(m, type) and issubclass(m, torch.nn.Module)):
            raise TypeError(f"ERROR ❌️ module '{m}' is not a permitted model layer under restricted loading.")
        for j, a in enumerate(args):
            if isinstance(a, str):
                with contextlib.suppress(ValueError):
                    args[j] = locals()[a] if a in locals() else ast.literal_eval(a)
        n = n_ = max(round(n * depth), 1) if n > 1 else n  # depth gain

        # ============ MPDet26 自定义模块分支 ============
        if m is InputSplitter:
            c2 = ch[f]  # 12，仅簿记；输出为 4×3ch 列表
        elif m is TriFrameMotion:
            c2 = 1  # 单通道运动图
        elif m is MotionMamba26:
            args = [ch[f], *args]
            c2 = 1  # 单通道运动引导场
        elif m is ModalitySelector:
            c2 = 3  # 每个模态 3 通道
        elif m is MEMFusion26:
            c2 = make_divisible(min(args[0], max_channels) * width, 8)
            args = [c2, *args[1:]]
        elif m is ZeroGuide:
            c2 = 1  # 单通道零引导场（消融 A1）
        elif m is AddFusion26:
            # 与 MEMFusion26 相同的通道簿记（消融 A2：逐元素相加，无参数）
            c2 = make_divisible(min(args[0], max_channels) * width, 8)
            args = [c2, *args[1:]]
        # ============ 以下与 ultralytics 原版一致 ============
        elif m in base_modules:
            c1, c2 = ch[f], args[0]
            if m is not Classify:
                c2 = make_divisible(min(c2, max_channels) * width, 8)
            if m is C2fAttn:
                args[1] = make_divisible(min(args[1], max_channels // 2) * width, 8)
                args[2] = int(max(round(min(args[2], max_channels // 2 // 32) * width, 1) if args[2] > 1 else args[2]))
            args = [c1, c2, *args[1:]]
            if m in repeat_modules:
                args.insert(2, n)
                n = 1
            if m is C3k2:
                legacy = False
                if scale in "mlx":
                    args[3] = True
            if m is A2C2f:
                legacy = False
                if scale in "lx":
                    args.extend((True, 1.2))
            if m is C2fCIB:
                legacy = False
        elif m is AIFI:
            args = [ch[f], *args]
        elif m in frozenset({HGStem, HGBlock}):
            c1, cm, c2 = ch[f], args[0], args[1]
            args = [c1, cm, c2, *args[2:]]
            if m is HGBlock:
                args.insert(4, n)
                n = 1
        elif m is ResNetLayer:
            c2 = args[1] if args[3] else args[1] * 4
        elif m is torch.nn.BatchNorm2d:
            args = [ch[f]]
        elif m is Concat:
            c2 = sum(ch[x] for x in f)
        elif m in frozenset(
            {
                Detect, WorldDetect, YOLOEDetect, Segment, Segment26, YOLOESegment,
                YOLOESegment26, Pose, Pose26, OBB, OBB26,
            }
        ):
            args.extend([reg_max, end2end, [ch[x] for x in f]])
            if m is Segment or m is YOLOESegment or m is Segment26 or m is YOLOESegment26:
                args[2] = make_divisible(min(args[2], max_channels) * width, 8)
            if m in {Detect, YOLOEDetect, Segment, Segment26, YOLOESegment, YOLOESegment26,
                     Pose, Pose26, OBB, OBB26}:
                m.legacy = legacy
        elif m is Depth:
            args = [*args[:1], [ch[x] for x in f]]
        elif m is SemanticSegment:
            args.append([ch[x] for x in f])
        elif m is v10Detect:
            args.append([ch[x] for x in f])
        elif m is ImagePoolingAttn:
            args.insert(1, [ch[x] for x in f])
        elif m is RTDETRDecoder:
            args.insert(1, [ch[x] for x in f])
        elif m is CBLinear:
            c2 = args[0]
            c1 = ch[f]
            args = [c1, c2, *args[1:]]
        elif m is CBFuse:
            c2 = ch[f[-1]]
        elif m in frozenset({TorchVision, Index}):
            c2 = args[0]
            c1 = ch[f]
            args = [*args[1:]]
        else:
            c2 = ch[f]

        m_ = torch.nn.Sequential(*(m(*args) for _ in range(n))) if n > 1 else m(*args)
        t = str(m)[8:-2].replace("__main__.", "")
        m_.np = sum(x.numel() for x in m_.parameters())
        m_.i, m_.f, m_.type = i, f, t
        if verbose:
            LOGGER.info(f"{i:>3}{f!s:>20}{n_:>3}{m_.np:10.0f}  {t:<45}{args!s:<30}")
        save.extend(x % i for x in ([f] if isinstance(f, int) else f) if x != -1)
        layers.append(m_)
        if i == 0:
            ch = []
        ch.append(c2)
    return torch.nn.Sequential(*layers), sorted(save)


# 自定义模块注册表（解析时优先于 ultralytics 内置命名空间查找）
_MPDET_MODULES = {
    "InputSplitter": InputSplitter,
    "TriFrameMotion": TriFrameMotion,
    "MotionMamba26": MotionMamba26,
    "ModalitySelector": ModalitySelector,
    "MEMFusion26": MEMFusion26,
    "ZeroGuide": ZeroGuide,
    "AddFusion26": AddFusion26,
}


class MPDet26Model(DetectionModel):
    """
    MPDet26 检测模型：12 通道输入的 YOLO26 + 运动分支 + 双主干 + MEM-Fusion。

    仅在 __init__ 期间把 ultralytics.nn.tasks.parse_model 临时替换为
    parse_model_mpdet（DetectionModel 构建链通过模块全局名查找解析器），
    构建完成后立即还原，不影响同进程内其他 ultralytics 模型。
    """

    def __init__(self, cfg="models/mpdet26.yaml", ch=12, nc=None, verbose=True):
        orig = _tasks.parse_model
        _tasks.parse_model = parse_model_mpdet
        try:
            super().__init__(cfg, ch, nc, verbose)
        finally:
            _tasks.parse_model = orig
