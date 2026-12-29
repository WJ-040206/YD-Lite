# -*- coding: utf-8 -*-
"""
MPDet26 自定义模块（YOLO26 / ultralytics 8.4 移植版）
=====================================================

移植自 M3Det（YOLOv5 fork）的三个核心创新模块，适配 ultralytics 解析器约定：

- InputSplitter:    12 通道输入解包为 [RGB_t, IR_t, RGB_t-1, RGB_t-2]
- TriFrameMotion:   FFT 相位相关运动补偿 + 三帧差分 → 单通道运动图（无参数）
- MotionMamba26:    运动提纯引导场；优先 mamba_ssm 双向 Mamba 后端，缺失时退化为纯卷积
- ModalitySelector: 从 InputSplitter 输出列表中取指定模态（0=RGB_t, 1=IR_t）
- MEMFusion26:      隐式配准 TargetAlign + 模态权重 + 空间注意力 + 运动引导融合；
                    offset/w_modal/motion_guide 缓存在 self.cache 供辅助损失提取
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

try:  # mamba_ssm 为可选 GPU 依赖；缺失时自动退化纯卷积后端
    from mamba_ssm import Mamba
    _HAS_MAMBA = True
except Exception:  # noqa: BLE001
    Mamba = None
    _HAS_MAMBA = False

try:
    import torchvision.transforms.functional as TF
except Exception:  # noqa: BLE001
    TF = None


# ======================================================================
# 输入解包与模态选择
# ======================================================================
class InputSplitter(nn.Module):
    """12 通道输入 → 列表 [RGB_t, IR_t, RGB_t-1, RGB_t-2]（各 3 通道）。"""

    def __init__(self):
        super().__init__()

    def forward(self, x):
        if x.shape[1] != 12:
            raise ValueError(f"InputSplitter 期望 12 通道输入，收到 {x.shape[1]} 通道。"
                             f"通道顺序约定: RGB_t | IR_t | RGB_t-1 | RGB_t-2")
        return [x[:, 0:3], x[:, 3:6], x[:, 6:9], x[:, 9:12]]


class ModalitySelector(nn.Module):
    """从 InputSplitter 输出列表中取第 index 个模态（0=RGB_t, 1=IR_t）。"""

    def __init__(self, index=0):
        super().__init__()
        self.index = index

    def forward(self, x):
        return x[self.index] if isinstance(x, (list, tuple)) else x


# ======================================================================
# 创新①a：可微分全局平移运动补偿（FFT 相位相关）
# ======================================================================
class MotionCompensate(nn.Module):
    """将 src_gray 对齐到 ref_gray 坐标系（全局平移补偿，可微分）。"""

    def __init__(self, downsample=2):
        super().__init__()
        self.downsample = downsample

    def forward(self, src_gray, ref_gray):
        B, _, H, W = src_gray.shape
        ds = self.downsample
        if ds > 1:
            src_ds = F.avg_pool2d(src_gray, ds)
            ref_ds = F.avg_pool2d(ref_gray, ds)
        else:
            src_ds, ref_ds = src_gray, ref_gray

        src_ds = src_ds.float()
        ref_ds = ref_ds.float()
        src_fft = torch.fft.rfft2(src_ds, dim=(-2, -1))
        ref_fft = torch.fft.rfft2(ref_ds, dim=(-2, -1))
        cross_power = src_fft * torch.conj(ref_fft)
        cross_power_norm = cross_power / (torch.abs(cross_power) + 1e-8)
        corr = torch.fft.irfft2(cross_power_norm, s=src_ds.shape[-2:])

        _, _, Hc, Wc = corr.shape
        max_idx = corr.view(B, -1).argmax(dim=1)
        dy = (max_idx // Wc - Hc // 2) * ds
        dx = (max_idx % Wc - Wc // 2) * ds

        theta = torch.zeros(B, 2, 3, device=src_gray.device, dtype=src_gray.dtype)
        theta[:, 0, 0] = 1.0
        theta[:, 1, 1] = 1.0
        theta[:, 0, 2] = -dx.float() * 2.0 / W
        theta[:, 1, 2] = -dy.float() * 2.0 / H
        grid = F.affine_grid(theta, src_gray.size(), align_corners=False)
        compensated = F.grid_sample(src_gray, grid, mode='bilinear',
                                    padding_mode='border', align_corners=False)
        return compensated, dx, dy


# ======================================================================
# 创新①b：三帧运动差分（运动补偿 + 等权差分 + 归一化增强）
# ======================================================================
class TriFrameMotion(nn.Module):
    """输入 InputSplitter 的列表，取 RGB 三帧 (t2, t1, t)，输出运动图 [B,1,H,W]。"""

    def __init__(self):
        super().__init__()
        self.motion_comp = MotionCompensate(downsample=2)

    def forward(self, x):
        rgb_t, _, rgb_t1, rgb_t2 = x[0], x[1], x[2], x[3]
        gray_t = rgb_t.mean(dim=1, keepdim=True)
        gray_t1 = rgb_t1.mean(dim=1, keepdim=True)
        gray_t2 = rgb_t2.mean(dim=1, keepdim=True)

        if TF is not None:  # 11×11 高斯去噪（YOLOMG 风格）
            blur = lambda g: TF.gaussian_blur(g, kernel_size=[11, 11], sigma=[1.5, 1.5])  # noqa: E731
        else:
            blur = lambda g: F.avg_pool2d(F.pad(g, [5] * 4, mode='reflect'), 11, 1)  # noqa: E731
        gray_t, gray_t1, gray_t2 = blur(gray_t), blur(gray_t1), blur(gray_t2)

        gray_t1_aligned, _, _ = self.motion_comp(gray_t1, gray_t)
        gray_t2_aligned, _, _ = self.motion_comp(gray_t2, gray_t)
        diff1 = torch.abs(gray_t1_aligned - gray_t)
        diff2 = torch.abs(gray_t2_aligned - gray_t1_aligned)
        motion = (diff1 + diff2) / 2.0
        motion = (motion - motion.min()) / (motion.max() - motion.min() + 1e-8)
        return motion * 2.0


# ======================================================================
# 创新①c：运动提纯引导场（Mamba 后端优先，纯卷积兜底）
# ======================================================================
class MotionMamba26(nn.Module):
    """
    将 TriFrameMotion 的单通道运动图提纯为运动引导场 [B,1,H,W]。

    后端:
        - mamba_ssm 可用且在 CUDA 上: 双向 Mamba 序列建模（M3Det 原版）；
        - 否则: 纯卷积退化版（M3Det mem_fusion.py 的兜底实现，CPU 可跑）。
    """

    def __init__(self, c1=1, c2=32, d_state=16, force_cnn=False):
        super().__init__()
        # force_cnn=True：消融用，强制走纯卷积分支（验证 Mamba 后端的贡献）
        self.use_mamba = _HAS_MAMBA and not force_cnn
        if self.use_mamba:
            self.conv_in = nn.Conv2d(c1, c2, 1, 1)
            self.mamba_forward = Mamba(d_model=c2, d_state=d_state, expand=1)
            self.mamba_backward = Mamba(d_model=c2, d_state=d_state, expand=1)
            self.conv_out = nn.Conv2d(c2, 1, 1, 1)
            self.act = nn.Sigmoid()
        else:
            self.cv = nn.Sequential(
                nn.Conv2d(c1, c2, 3, 1, 1), nn.ReLU(),
                nn.Conv2d(c2, c2, 3, 1, 1), nn.ReLU(),
                nn.Conv2d(c2, 1, 1, 1), nn.Sigmoid(),
            )

    def forward(self, x):
        if not self.use_mamba:
            return self.cv(x)
        B, _, H, W = x.shape
        if not x.is_cuda:  # mamba_ssm 仅支持 CUDA，CPU 前向返回零场（与 M3Det 一致）
            return torch.zeros((B, 1, H, W), device=x.device, dtype=x.dtype)
        x = self.conv_in(x)
        x = x.permute(0, 2, 3, 1).reshape(B, H * W, -1)
        fwd = self.mamba_forward(x)
        bwd = self.mamba_backward(torch.flip(x, dims=[1]))
        x = (fwd + bwd).reshape(B, H, W, -1).permute(0, 3, 1, 2)
        return self.act(self.conv_out(x))


# ======================================================================
# 创新②：MEM-Fusion（隐式配准 + 模态权重 + 空间注意力 + 运动引导）
# ======================================================================
class FusionCache:
    """非持久化缓存容器：避免 deepcopy（EMA Teacher）复制非叶节点 Tensor。"""

    def __init__(self):
        self.offset = None
        self.w_modal = None
        self.motion_guide = None

    def __deepcopy__(self, memo):
        return FusionCache()


class TargetAlign(nn.Module):
    """隐式配准：预测 RGB→IR 偏移场并 warp 对齐 IR 特征（tanh*5 像素约束）。"""

    def __init__(self, c=32):
        super().__init__()
        self.cv1 = nn.Conv2d(c * 2, c, 1, 1)
        self.cv2 = nn.Conv2d(c, 2, 3, 1, 1)

    def forward(self, f_rgb, f_ir):
        feat = torch.cat([f_rgb, f_ir], 1)
        feat = self.cv1(feat).relu()
        offset = torch.tanh(self.cv2(feat)) * 5.0  # [B,2,H,W]，±5 像素
        return self.warp(f_ir, offset), offset

    @staticmethod
    def warp(x, offset):
        B, C, H, W = x.shape
        base_y, base_x = torch.meshgrid(torch.arange(H), torch.arange(W), indexing='ij')
        base = torch.stack([base_x, base_y]).to(x.device).type_as(x)  # grid_sample 要 [X,Y]
        grid = base + offset
        scale = torch.tensor([W, H]).view(1, 2, 1, 1).to(x.device).type_as(x)
        grid = (2 * grid / scale - 1).permute(0, 2, 3, 1)
        return F.grid_sample(x, grid, align_corners=True)


class ModalWeight(nn.Module):
    """模态权重：输出空间权重图 [B,1,H,W]，对 RGB 自适应加权。"""

    def __init__(self, c=32):
        super().__init__()
        self.cv = nn.Sequential(
            nn.Conv2d(c * 2, c, 3, 1, 1), nn.ReLU(),
            nn.Conv2d(c, 1, 1, 1), nn.Sigmoid(),
        )

    def forward(self, f_rgb, f_ir):
        w = self.cv(torch.cat([f_rgb, f_ir], 1))
        return f_rgb * w, w


class MEMFusion26(nn.Module):
    """完整 MEM-Fusion：TargetAlign + ModalWeight + 空间注意力 + 运动引导增强。"""

    def __init__(self, c=32):
        super().__init__()
        self.align = TargetAlign(c)
        self.weight = ModalWeight(c)
        self.cv = nn.Conv2d(c * 2, c, 1, 1)
        self.spatial = nn.Sequential(
            nn.Conv2d(2, 1, 3, 1, 1), nn.Sigmoid(),
        )
        self.cache = FusionCache()

    def forward(self, x):
        f_rgb, f_ir, motion_guide = x[0], x[1], x[2]
        if motion_guide.shape[2:] != f_rgb.shape[2:]:
            motion_guide = F.interpolate(motion_guide, size=f_rgb.shape[2:],
                                         mode='bilinear', align_corners=False)
        # 1. 隐式配准：IR → RGB 对齐
        f_ir_aligned, offset = self.align(f_rgb, f_ir)
        # 2. 模态权重
        f_rgb_w, w_modal = self.weight(f_rgb, f_ir_aligned)
        # 3. 空间注意力（通道维最大/平均池化）
        spa = torch.cat([torch.max(f_ir_aligned, dim=1, keepdim=True)[0],
                         torch.mean(f_ir_aligned, dim=1, keepdim=True)], 1)
        f_ir_w = f_ir_aligned * self.spatial(spa)
        # 4. 融合 + 运动引导增强
        fuse = self.cv(torch.cat([f_ir_w, f_rgb_w], 1))
        fuse = fuse * (1 + motion_guide)
        # 5. 缓存中间量供辅助损失提取
        self.cache.offset = offset
        self.cache.w_modal = w_modal
        self.cache.motion_guide = motion_guide
        return fuse


# ======================================================================
# 消融专用模块（不用于完整模型）
# ======================================================================
class ZeroGuide(nn.Module):
    """消融 A1（无运动分支）：输出零引导场，切断运动先验进入融合。

    空间尺寸给一个小的固定值即可——MEMFusion26 内部会插值到特征图尺寸，
    零场插值后仍为零。
    """

    def __init__(self):
        super().__init__()

    def forward(self, x):
        if isinstance(x, (list, tuple)):
            x = x[0]
        return torch.zeros((x.shape[0], 1, 8, 8), device=x.device, dtype=x.dtype)


class AddFusion26(nn.Module):
    """消融 A2（无 MEM-Fusion）：最简单的逐元素相加融合。

    与 MEMFusion26 保持相同的 3 输入接口（忽略运动引导）和 .cache 属性
    （offset=None → memfusion_aux_loss 自动跳过，辅助损失归零）。
    """

    def __init__(self, c=32):
        super().__init__()
        self.cache = FusionCache()

    def forward(self, x):
        f_rgb, f_ir = x[0], x[1]
        return f_rgb + f_ir
