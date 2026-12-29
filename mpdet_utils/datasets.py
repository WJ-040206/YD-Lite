# -*- coding: utf-8 -*-
"""
MPDet 半监督数据加载（M3Det 骨架整合版）
==========================================

与骨架（M3Det / YOLOv5 fork）对齐的关键约定：
    - 模型输入为 **12 通道**张量，通道顺序：
      RGB_t(0:3), IR_t(3:6), RGB_t-1(6:9), RGB_t-2(9:12)
      （与 models/yolo.py 的 _forward_once 解析一致）
    - 时序邻帧只在**同一场景内**取；越界时用当前帧代替（三帧差分退化为零，安全）
    - 标注 targets 为 8 列 [batch, cls, cx, cy, w, h, dx, dy]：
      dx/dy 为 RGB→IR 目标中心视差（归一化），供 MEM-Fusion 的 TargetAlign 监督；
      IR 标注缺失时 dx/dy=0（对应 M3Det 的无监督退化模式）

核心组件：
    1. SequenceIndex：场景级索引 + 标注比例整段抽样（防时序泄露）
    2. SemiDataset：12 通道样本 + 标注/运动框
    3. weak/strong 增广（四图一致性：同次翻转、同区域擦除、HSV 仅 RGB 三联帧）
    4. SemiDataLoader：batch 内 labeled:unlabeled = 1:3 混合
"""

import random
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Sampler


# ======================================================================
# 1. 序列索引与标注比例抽样
# ======================================================================
def parse_scene_key(stem: str) -> str:
    """文件名 {group}_{scene}_{frame} → 场景前缀 {group}_{scene}"""
    parts = stem.split('_')
    return '_'.join(parts[:2]) if len(parts) >= 3 else parts[0]


class SequenceIndex:
    """
    按场景组织的样本索引 + 标注比例抽样。

    用法:
        idx = SequenceIndex(data_root, split='train')
        labeled, unlabeled = idx.sample_labeled_scenes(ratio=0.1, seed=0)
    """

    def __init__(self, data_root, split='train'):
        self.root = Path(data_root)
        split_txt = self.root / 'splits' / f'{split}.txt'
        if not split_txt.exists():
            raise FileNotFoundError(f"缺少 split 文件: {split_txt}（场景级划分，见 README）")
        # 兼容三种 split 行格式：stem、单路径、或 "RGB IR label" 三元组；
        # 三元组取第一列 RGB 路径提取 stem。
        stems = [Path(l.strip().split()[0]).stem for l in
                 split_txt.read_text(encoding='utf-8').splitlines() if l.strip()]
        self.scenes = {}
        for s in stems:
            self.scenes.setdefault(parse_scene_key(s), []).append(s)

    def sample_labeled_scenes(self, ratio: float, seed: int = 0):
        """
        按序列整段抽取标注子集（严禁随机抽帧，防时序泄露）。
        返回: (labeled_stems, unlabeled_stems)，场景内部保持帧序。
        """
        scene_keys = sorted(self.scenes.keys())
        rng = random.Random(seed)
        n_labeled = max(1, int(round(len(scene_keys) * ratio)))
        labeled_scenes = set(rng.sample(scene_keys, n_labeled))
        labeled, unlabeled = [], []
        for k in scene_keys:
            (labeled if k in labeled_scenes else unlabeled).extend(self.scenes[k])
        return labeled, unlabeled

    def all_stems(self):
        """全部帧 stem（保持场景分组顺序），供 val/test 使用"""
        return [s for k in sorted(self.scenes.keys()) for s in self.scenes[k]]


# ======================================================================
# 2. 四图一致性增广（RGB_t / IR_t / RGB_t-1 / RGB_t-2 同步变换）
# ======================================================================
def hsv_augment(rgb_t, rgb_t1, rgb_t2, hgain=0.015, sgain=0.7, vgain=0.4):
    """HSV 增强：与 M3Det 一致，把三帧 RGB 横向拼接后统一抖动，再切开"""
    r = np.random.uniform(-1, 1, 3) * [hgain, sgain, vgain] + 1
    concat = np.concatenate([rgb_t2, rgb_t1, rgb_t], axis=1)
    hsv = cv2.cvtColor(concat, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[..., 0] = np.clip(hsv[..., 0] * r[0], 0, 179)
    hsv[..., 1] = np.clip(hsv[..., 1] * r[1], 0, 255)
    hsv[..., 2] = np.clip(hsv[..., 2] * r[2], 0, 255)
    concat = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
    w = rgb_t.shape[1]
    return concat[:, 2 * w:], concat[:, w:2 * w], concat[:, :w]


def weak_augment(imgs, labels, motion, flip=None):
    """
    弱增强：仅水平翻转（Teacher 分支 / 标注分支）。
    imgs: (rgb_t, ir_t, rgb_t1, rgb_t2) 四元组；labels/motion 坐标同步翻转。
    labels 为 7 列（含 dx/dy）时，翻转后 dx 需取负（视差方向随镜像反转）。
    flip=None 时随机决定；传入 bool 可让 Teacher/Student 双视图共享同一空间变换。
    """
    if flip is None:
        flip = random.random() < 0.5
    if flip:
        imgs = tuple(np.ascontiguousarray(im[:, ::-1]) for im in imgs)
        if len(labels):
            labels = labels.copy()
            labels[:, 1] = 1.0 - labels[:, 1]          # 归一化 cx 翻转
            if labels.shape[1] >= 7:
                labels[:, 5] = -labels[:, 5]           # dx 取负
        if len(motion):
            h, w = imgs[0].shape[:2]
            motion = motion.copy()
            x1 = w - motion[:, 2]
            motion[:, 2] = w - motion[:, 0]
            motion[:, 0] = x1
    return imgs, labels, motion


def strong_augment(imgs, labels, motion, erase_p=0.5, flip=None):
    """强增强（Student 分支）：HSV（RGB 三联帧）+ 四图同区域随机擦除 + 翻转。"""
    rgb_t, ir_t, rgb_t1, rgb_t2 = imgs
    rgb_t, rgb_t1, rgb_t2 = hsv_augment(rgb_t, rgb_t1, rgb_t2)
    ir_t = np.clip(ir_t.astype(np.float32) * random.uniform(0.6, 1.4), 0, 255).astype(np.uint8)
    imgs = (rgb_t, ir_t, rgb_t1, rgb_t2)

    if random.random() < erase_p:  # 同区域擦除，保持跨模态/跨帧一致性；不改变坐标
        h, w = rgb_t.shape[:2]
        eh, ew = int(h * random.uniform(0.02, 0.1)), int(w * random.uniform(0.02, 0.1))
        y, x = random.randint(0, h - eh), random.randint(0, w - ew)
        imgs = tuple(im[:].copy() for im in imgs)
        for im in imgs:
            im[y:y + eh, x:x + ew] = im.mean(axis=(0, 1)).astype(np.uint8)
    return weak_augment(imgs, labels, motion, flip=flip)


# ======================================================================
# 3. SemiDataset：12 通道样本 + MPG 运动框
# ======================================================================
class SemiDataset(Dataset):
    """
    半监督双模态数据集（12 通道输出）。

    每个样本返回 dict:
        img12:   [12, imgsz, imgsz] float32 tensor（0~1，BGR→RGB 翻转与 M3Det 一致）
        targets: [N, 5+2] (cls, cx, cy, w, h, dx, dy) 归一化；无标注样本为空
        motion:  [M, 5] (x1, y1, x2, y2, s_m) imgsz 尺度像素坐标；无缓存为空
        stem:    文件名（调试用）
        img12_strong: paired=True 时额外返回同一样本的 Student 强视图

    参数:
        labeled: True=返回标注（含 dx/dy），False=忽略标注、返回运动框
        augment: 'weak' / 'strong' / None
        ir_label_dir: IR 标注目录名（相对数据根），默认 labels/infrared；
                      不存在时 dx/dy 置 0
        paired: True=同时返回弱/强双视图（供 Teacher-Student 同一样本配对）
    """

    def __init__(self, data_root, stems, labeled=True, augment=None, imgsz=640,
                 ir_label_dir='labels/infrared', paired=False):
        self.root = Path(data_root)
        self.stems = list(stems)
        self.labeled = labeled
        self.augment = augment
        self.imgsz = imgsz
        self.paired = paired
        # 标签目录自适应：优先 labels/visible（TMRGBT-U2U 实际布局），退化 labels/
        self.label_dir = self.root / 'labels' / 'visible'
        if not self.label_dir.exists():
            self.label_dir = self.root / 'labels'
        self.ir_label_dir = self.root / ir_label_dir
        self._motion_cache = {}
        # 场景 → 该场景内（本数据集范围内）的有序 stem 列表，供邻帧检索
        self._scene_stems = {}
        for s in self.stems:
            self._scene_stems.setdefault(parse_scene_key(s), []).append(s)

    # ---------------- 邻帧检索（场景边界安全） ----------------
    def _neighbor_stems(self, stem):
        """返回 (t-1 stem, t-2 stem)；越出场景时用当前帧代替"""
        scene = parse_scene_key(stem)
        seq = self._scene_stems[scene]
        i = seq.index(stem)
        t1 = seq[i - 1] if i >= 1 else stem
        t2 = seq[i - 2] if i >= 2 else t1
        return t1, t2

    def _read(self, stem, modal):
        """读取并 resize 到 imgsz，返回 (img, (h_native, w_native))"""
        sub = 'visible' if modal == 'rgb' else 'infrared'
        img = cv2.imread(str(self.root / 'images' / sub / f'{stem}.jpg'))
        if img is None:
            raise FileNotFoundError(f"图像读取失败: {sub}/{stem}")
        native = img.shape[:2]
        return cv2.resize(img, (self.imgsz, self.imgsz), interpolation=cv2.INTER_LINEAR), native

    def _load_labels(self, stem):
        """返回 (labels [N,5], ir_centers [M,2])，均为归一化坐标"""
        labels = np.zeros((0, 5), np.float32)
        lp = self.label_dir / f'{stem}.txt'
        if lp.exists():
            rows = [l.split() for l in lp.read_text(encoding='utf-8').splitlines() if l.strip()]
            if rows:
                labels = np.asarray([[float(v) for v in r[:5]] for r in rows], np.float32)
        ir_centers = np.zeros((0, 2), np.float32)
        ip = self.ir_label_dir / f'{stem}.txt'
        if ip.exists():
            rows = [l.split() for l in ip.read_text(encoding='utf-8').splitlines() if l.strip()]
            if rows:
                ir = np.asarray([[float(v) for v in r[:5]] for r in rows], np.float32)
                ir_centers = ir[:, 1:3]
        return labels, ir_centers

    @staticmethod
    def _compute_disparity(labels, ir_centers):
        """RGB→IR 视差：每个 RGB 目标匹配最近 IR 中心，阈值外置 0（归一化坐标）"""
        dx_dy = np.zeros((len(labels), 2), np.float32)
        if len(labels) == 0 or len(ir_centers) == 0:
            return dx_dy
        rgb_centers = labels[:, 1:3]
        for i, c in enumerate(rgb_centers):
            d = np.sqrt(((ir_centers - c) ** 2).sum(axis=1))
            j = int(d.argmin())
            if d[j] < 0.08:  # 约 50px/640imgsz，与 M3Det 的 match_threshold 对齐
                dx_dy[i] = ir_centers[j] - c
        return dx_dy

    def _load_motion(self, scene):
        if scene in self._motion_cache:
            return self._motion_cache[scene]
        path = self.root / 'motion_cache' / f'{scene}.npz'
        mapping = None
        if path.exists():
            from mpdet_utils.motion_pseudo import MotionPseudoGenerator
            mapping = MotionPseudoGenerator.load_cache(path)
        self._motion_cache[scene] = mapping
        return mapping

    def __getitem__(self, i):
        stem = self.stems[i]
        scene = parse_scene_key(stem)
        st1, st2 = self._neighbor_stems(stem)

        rgb_t, (h0, w0) = self._read(stem, 'rgb')
        ir_t, _ = self._read(stem, 'ir')
        rgb_t1, _ = self._read(st1, 'rgb')
        rgb_t2, _ = self._read(st2, 'rgb')

        # 标注与视差（仅 labeled）
        labels = np.zeros((0, 7), np.float32)  # cls cx cy w h dx dy
        if self.labeled:
            l5, ir_centers = self._load_labels(stem)
            if len(l5):
                dx_dy = self._compute_disparity(l5, ir_centers)
                labels = np.concatenate([l5, dx_dy], axis=1)

        # MPG 运动框（仅 unlabeled）
        motion = np.zeros((0, 5), np.float32)
        if not self.labeled:
            cache = self._load_motion(scene)
            if cache is not None:
                boxes_list, scores_list = cache
                seq = self._scene_stems[scene]
                fi = seq.index(stem)
                if fi < len(boxes_list) and len(boxes_list[fi]):
                    b = boxes_list[fi].astype(np.float32)  # 原图尺度 xyxy
                    # 运动框基于原图坐标，需等比缩放到 imgsz（近似：假设原图一致缩放到 imgsz）
                    b[:, [0, 2]] *= self.imgsz / max(w0, 1)
                    b[:, [1, 3]] *= self.imgsz / max(h0, 1)
                    s = scores_list[fi].astype(np.float32)[:, None]
                    motion = np.concatenate([b, s], axis=1)

        imgs = (rgb_t, ir_t, rgb_t1, rgb_t2)

        # 组 12 通道张量（BGR→RGB 通道翻转，与 M3Det to_tensor 一致）
        def to_t(im):
            return torch.from_numpy(np.ascontiguousarray(im.transpose(2, 0, 1)[::-1])).float() / 255.0

        def to12(view):
            return torch.cat([to_t(view[0]), to_t(view[1]), to_t(view[2]), to_t(view[3])], dim=0)

        if self.paired:
            # Teacher 弱视图与 Student 强视图必须来自同一样本；空间翻转也保持一致，
            # 否则弱视图上的伪标签坐标会错误套到强视图图像上。
            flip = random.random() < 0.5
            imgs_w, labels_w, motion_w = weak_augment(imgs, labels, motion, flip=flip)
            imgs_s, labels_s, motion_s = strong_augment(imgs, labels, motion, flip=flip)
            return dict(img12=to12(imgs_w),
                        img12_strong=to12(imgs_s),
                        targets=torch.from_numpy(labels_w.astype(np.float32)),
                        motion=torch.from_numpy(motion_w.astype(np.float32)),
                        stem=stem)

        if self.augment == 'weak':
            imgs, labels, motion = weak_augment(imgs, labels, motion)
        elif self.augment == 'strong':
            imgs, labels, motion = strong_augment(imgs, labels, motion)

        img12 = to12(imgs)
        return dict(img12=img12,
                    targets=torch.from_numpy(labels.astype(np.float32)),
                    motion=torch.from_numpy(motion.astype(np.float32)),
                    stem=stem)

    def __len__(self):
        return len(self.stems)


def semi_collate(batch):
    """整理 batch：targets → [N, 1+7]（batch_idx + cls cx cy w h dx dy）；motion → [M, 6]"""
    img12 = torch.stack([b['img12'] for b in batch])
    targets, motions = [], []
    for bi, b in enumerate(batch):
        if len(b['targets']):
            t = torch.cat([torch.full((len(b['targets']), 1), bi), b['targets']], dim=1)
            targets.append(t)
        if len(b['motion']):
            m = torch.cat([torch.full((len(b['motion']), 1), bi), b['motion']], dim=1)
            motions.append(m)
    out = dict(
        img12=img12,
        targets=torch.cat(targets) if targets else torch.zeros((0, 8)),
        motion=torch.cat(motions) if motions else torch.zeros((0, 6)),
        stems=[b['stem'] for b in batch],
    )
    if 'img12_strong' in batch[0]:
        out['img12_strong'] = torch.stack([b['img12_strong'] for b in batch])
    return out


# ======================================================================
# 4. 1:3 混合的半监督 DataLoader
# ======================================================================
class TemporalBatchSampler(Sampler):
    """按场景连续窗口组成 batch，窗口顺序随机；保证 L_temporal 有相邻帧可匹配。

    数据按 5 帧间隔采样，随机 shuffle 的 batch 几乎不会同时出现同场景
    连续帧，导致 find_adjacent_pairs 恒为空、L_temporal 恒为 0。
    这里改为：先把样本按 (场景, 帧号) 排序，同场景内按 batch_size 切
    连续窗口，再随机打乱窗口顺序（保持 batch 内时序连续）。
    """

    def __init__(self, stems, batch_size, seed=0):
        self.batch_size = int(batch_size)
        self.seed = int(seed)
        self.epoch = 0
        order = sorted(range(len(stems)),
                       key=lambda i: (parse_scene_key(stems[i]),
                                      stems[i].split('_')[-1]))
        self.windows = []
        start = 0
        while start < len(order):
            scene = parse_scene_key(stems[order[start]])
            end = start + 1
            while end < len(order) and parse_scene_key(stems[order[end]]) == scene:
                end += 1
            for i in range(start, end - self.batch_size + 1, self.batch_size):
                self.windows.append(order[i:i + self.batch_size])
            start = end

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        self.epoch += 1
        windows = [w.copy() for w in self.windows]
        rng.shuffle(windows)
        yield from windows

    def __len__(self):
        return len(self.windows)


class SemiDataLoader:
    """
    每步返回 (labeled_batch, unlabeled_weak, unlabeled_strong)：
    - labeled: 弱增强 + 标注（L_sup，走 MEM-Fusion 全损失）
    - unlabeled_weak / unlabeled_strong: 同一无标注样本的弱/强视图；
      两个视图共享同一空间翻转，保证伪标签坐标与 Student 输入对齐
    """

    def __init__(self, data_root, labeled_stems, unlabeled_stems,
                 labeled_bs=4, unlabeled_bs=12, imgsz=640, workers=2):
        ds_l = SemiDataset(data_root, labeled_stems, labeled=True, augment='weak', imgsz=imgsz)
        ds_u = SemiDataset(data_root, unlabeled_stems, labeled=False, imgsz=imgsz, paired=True)
        # persistent_workers 避免每 epoch 重建 worker（反复 fork 持有 CUDA 上下文的
        # 进程是容器环境下 DataLoader 卡死的高危因素）；timeout 兜底：单 batch 超时
        # 直接报错退出，避免无日志空转
        kw = dict(collate_fn=semi_collate, pin_memory=True,
                  persistent_workers=bool(workers), timeout=300 if workers else 0)
        self.loader_l = DataLoader(ds_l, batch_size=labeled_bs, shuffle=True,
                                   drop_last=True, num_workers=workers, **kw)
        # 无标注侧用时序 batch sampler：batch 内为同场景连续帧（L_temporal 前提），
        # 窗口顺序仍随机（不影响 SGD 的随机性）
        self.loader_u = DataLoader(
            ds_u,
            batch_sampler=TemporalBatchSampler(unlabeled_stems, unlabeled_bs),
            num_workers=workers, **kw)

    def __iter__(self):
        for bl, bu in zip(self.loader_l, self.loader_u):
            if 'img12_strong' not in bu:
                raise RuntimeError('SemiDataLoader 需要 paired=True 的无标注数据集')
            bw = dict(img12=bu['img12'], targets=bu['targets'],
                      motion=bu['motion'], stems=bu['stems'])
            bs = dict(img12=bu['img12_strong'], targets=bu['targets'],
                      motion=bu['motion'], stems=bu['stems'])
            yield bl, bw, bs

    def __len__(self):
        return min(len(self.loader_l), len(self.loader_u))


def lambda_unsup(epoch: int, ramp_epochs: int = 20) -> float:
    """λ_u ramp-up：前 ramp_epochs 个 epoch 从 0 线性升到 1"""
    if ramp_epochs <= 0:
        return 1.0
    return float(min(1.0, max(0.0, (epoch + 1) / ramp_epochs)))


# ======================================================================
# 5. 单样本 12 通道读取（供 val / 微调伪标签导出复用）
# ======================================================================
def load_img12(data_root, scene_stems_map, stem, imgsz):
    """
    读取一个样本的 12 通道输入张量（评估/推理用，不做增广）。

    参数:
        data_root: 数据集根目录
        scene_stems_map: {scene: [有序 stems]}（SequenceIndex.scenes）
        stem: 当前帧文件名
        imgsz: 输入边长

    返回:
        img12: [12, imgsz, imgsz] float32 tensor（0~1）
        native: (h, w) 原图尺寸（坐标回映射用）
    """
    root = Path(data_root)
    scene = parse_scene_key(stem)
    seq = scene_stems_map[scene]
    i = seq.index(stem)
    st1 = seq[i - 1] if i >= 1 else stem
    st2 = seq[i - 2] if i >= 2 else st1

    def rd(s, sub):
        img = cv2.imread(str(root / 'images' / sub / f'{s}.jpg'))
        if img is None:
            raise FileNotFoundError(f"图像读取失败: {sub}/{s}")
        native = img.shape[:2]
        return cv2.resize(img, (imgsz, imgsz), interpolation=cv2.INTER_LINEAR), native

    rgb_t, native = rd(stem, 'visible')
    ir_t, _ = rd(stem, 'infrared')
    rgb_t1, _ = rd(st1, 'visible')
    rgb_t2, _ = rd(st2, 'visible')

    def to_t(im):
        return torch.from_numpy(np.ascontiguousarray(im.transpose(2, 0, 1)[::-1])).float() / 255.0

    return torch.cat([to_t(rgb_t), to_t(ir_t), to_t(rgb_t1), to_t(rgb_t2)], dim=0), native
