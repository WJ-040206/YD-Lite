# -*- coding: utf-8 -*-
"""
MPDet 核心模块：运动伪标签生成器（Motion Pseudo-label Generator, MPG）
=====================================================================

功能闭环：
    1. GMC 全局运动补偿（相位相关法估计全局平移，借鉴 M3Det tfd_module.MotionCompensate）
    2. RGB / IR 双模态各自三帧差分，得到运动显著图
    3. Otsu 自适应阈值 + 连通域分析，提取运动团块（含形状先验过滤）
    4. 跨模态一致性校验（创新点①）：双模态均有响应 s_m=1.0，单模态降为 0.5
    5. 时序运动余晖（创新点②配套）：K 帧内运动可信度按 gamma 衰减保留
    6. 轨迹级滤波（创新点③）：贪心 IoU 关联成 tracklet，孤立框丢弃，断帧插值回补
    7. 双阈值裁决（创新点②）：检测置信度 s_c 与运动可信度 s_m 联合决定伪标签去留与权重

依赖：numpy + opencv-python（离线预计算，无需 GPU / PyTorch）
"""

import numpy as np

try:
    import cv2
except ImportError as e:  # pragma: no cover
    raise ImportError("MPG 依赖 opencv-python，请先执行: pip install opencv-python") from e


# ======================================================================
# 1. 全局运动补偿（GMC）
# ======================================================================
class GlobalMotionCompensator:
    """
    基于傅里叶相位相关的全局平移估计（离线 numpy/OpenCV 版）。

    与 M3Det 中可微分 MotionCompensate 模块等价的核心思想：
    先下采样加速，再用相位相关求 (dx, dy)，最后 warpAffine 把源帧对齐到参考帧。

    针对 A2A 场景的健壮性改进——分块中值投票：
    天空背景缺乏纹理时，全局相位相关容易"锁定"到运动目标本身，
    把背景错误地对齐到目标上、反而消除运动信号。
    为此把图像切成 tiles×tiles 块分别估计平移，取各块估计的中值：
    含目标的块是少数派，背景块的共识（真实 ego-motion）胜出。
    """

    def __init__(self, downsample: int = 2, tiles: int = 4):
        self.downsample = max(1, int(downsample))
        self.tiles = max(1, int(tiles))

    @staticmethod
    def _phase_shift(src: np.ndarray, ref: np.ndarray):
        """单对图像的相位相关平移估计，返回 (dx, dy, response)"""
        win = cv2.createHanningWindow(src.shape[::-1], cv2.CV_32F)
        (dx, dy), response = cv2.phaseCorrelate(src, ref, win)
        return dx, dy, float(response)

    def estimate_shift(self, src_gray: np.ndarray, ref_gray: np.ndarray):
        """
        估计 src 相对 ref 的全局平移量（分块中值投票）。

        参数:
            src_gray: [H, W] uint8/float32 源帧灰度图（如 t-1）
            ref_gray: [H, W] 参考帧灰度图（如 t）

        返回:
            (dx, dy): 将 src 平移 (dx, dy) 后与 ref 对齐
        """
        ds = self.downsample
        src = src_gray.astype(np.float32)
        ref = ref_gray.astype(np.float32)
        if ds > 1:
            h, w = src.shape
            src = cv2.resize(src, (w // ds, h // ds), interpolation=cv2.INTER_AREA)
            ref = cv2.resize(ref, (w // ds, h // ds), interpolation=cv2.INTER_AREA)

        h, w = src.shape
        nt = self.tiles
        if nt <= 1 or h < nt * 8 or w < nt * 8:  # 图太小退化为全局估计
            dx, dy, _ = self._phase_shift(src, ref)
            return dx * ds, dy * ds

        # 分块估计：收集各块平移与响应
        cand, resp = [], []
        th, tw = h // nt, w // nt
        for i in range(nt):
            for j in range(nt):
                ys, xs = i * th, j * tw
                s_tile = src[ys:ys + th, xs:xs + tw]
                r_tile = ref[ys:ys + th, xs:xs + tw]
                if s_tile.size == 0 or float(s_tile.std()) < 1e-3:
                    continue  # 纯平块无估计意义
                dx, dy, r = self._phase_shift(s_tile, r_tile)
                cand.append((dx, dy))
                resp.append(r)
        if not cand:
            return 0.0, 0.0

        cand = np.asarray(cand, np.float32)
        resp = np.asarray(resp, np.float32)
        # 仅采纳响应不低于最高分一定比例的块，排除估计失败的块
        valid = resp >= max(0.1 * float(resp.max()), 1e-6)
        if valid.sum() < 3:
            valid = np.ones(len(cand), bool)
        dx = float(np.median(cand[valid, 0]))
        dy = float(np.median(cand[valid, 1]))
        return dx * ds, dy * ds

    def compensate(self, src_gray: np.ndarray, ref_gray: np.ndarray):
        """
        将 src_gray 全局平移补偿到 ref_gray 坐标系。

        返回:
            compensated: 与 ref 对齐后的 src 灰度图 [H, W] float32
        """
        dx, dy = self.estimate_shift(src_gray, ref_gray)
        h, w = src_gray.shape
        M = np.float32([[1, 0, dx], [0, 1, dy]])
        compensated = cv2.warpAffine(
            src_gray.astype(np.float32), M, (w, h),
            flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE,
        )
        return compensated


# ======================================================================
# 2. 三帧差分运动显著图
# ======================================================================
def tri_frame_diff(frame_t2: np.ndarray, frame_t1: np.ndarray, frame_t: np.ndarray,
                   gmc: GlobalMotionCompensator = None,
                   blur_ksize: int = 11, blur_sigma: float = 1.5):
    """
    补偿后等权三帧差分（借鉴 M3Det TriFrameMotion / YOLOMG FD3_mask）。

    参数:
        frame_t2, frame_t1, frame_t: [H, W] 灰度图（uint8 或 float）
        gmc: 全局运动补偿器；为 None 时不做补偿
        blur_ksize: 高斯去噪核大小（奇数）
        blur_sigma: 高斯核标准差

    返回:
        motion: [H, W] float32，原始差分幅度（0~255 灰度级）。

    注意：M3Det 在线版本对 motion 做 min-max 归一化后送入网络；
    离线 MPG 保留绝对幅度，否则背景噪声会被归一化放大，
    导致下游 Otsu 阈值分割出大量伪团块。
    """
    def _prep(x):
        x = x.astype(np.float32)
        if blur_ksize > 1:
            x = cv2.GaussianBlur(x, (blur_ksize, blur_ksize), blur_sigma)
        return x

    g_t2, g_t1, g_t = _prep(frame_t2), _prep(frame_t1), _prep(frame_t)

    if gmc is not None:
        g_t1 = gmc.compensate(g_t1, g_t)
        g_t2 = gmc.compensate(g_t2, g_t)

    diff1 = np.abs(g_t1 - g_t)
    diff2 = np.abs(g_t2 - g_t1)
    return (diff1 + diff2) / 2.0


def centered_diff(frame_a: np.ndarray, frame_b: np.ndarray, frame_ref: np.ndarray,
                  gmc: GlobalMotionCompensator = None,
                  blur_ksize: int = 5, blur_sigma: float = 1.5):
    """
    以 frame_ref 为中心的非因果三帧差分（离线 MPG 专用）：
        motion = min( |comp(a, ref) - ref|, |comp(b, ref) - ref| )
    其中 a/b 通常为 t-1 / t+1 帧。逐像素取最小值是"软与"操作：
    只有两个差分同时响应的位置（即 ref 帧目标当前位置）被保留，
    相比等权平均（并集，框跨度翻倍、定位滞后）定位更精确。
    在线/因果场景请使用 tri_frame_diff。
    """
    def _prep(x):
        x = x.astype(np.float32)
        if blur_ksize > 1:
            x = cv2.GaussianBlur(x, (blur_ksize, blur_ksize), blur_sigma)
        return x

    g_a, g_b, g_ref = _prep(frame_a), _prep(frame_b), _prep(frame_ref)
    if gmc is not None:
        g_a = gmc.compensate(g_a, g_ref)
        g_b = gmc.compensate(g_b, g_ref)
    return np.minimum(np.abs(g_a - g_ref), np.abs(g_b - g_ref))


# ======================================================================
# 3. Otsu 阈值 + 连通域团块提取（含形状先验）
# ======================================================================
def extract_blobs(motion_map: np.ndarray,
                  min_area: int = 4, max_area: int = 1024,
                  min_aspect: float = 0.2, max_aspect: float = 5.0,
                  morph_ksize: int = 3, close_ksize: int = 0,
                  stat_k: float = 3.0, abs_floor: float = 2.0):
    """
    自适应阈值 + 连通域分析，提取运动团块外接框。

    阈值策略（面向微小目标）：运动前景占全图比例极小（<<1%）时，
    纯 Otsu 在极度不均衡直方图上容易失效，因此取
        thr = max(Otsu 阈值, mean + stat_k * std, abs_floor)
    即"Otsu 与统计显著性取较严者"。

    参数:
        motion_map: [H, W] float32，原始差分幅度（0~255 灰度级）
        min_area / max_area: 团块面积（像素）先验，覆盖 <16x16 微小目标到近距目标
        min_aspect / max_aspect: 外接框宽/高比先验，滤除细长云带等伪影
        morph_ksize: 开运算核，去除孤立噪点
        close_ksize: 闭运算核（默认 0=关闭）。适度闭运算可把同一目标
            在相邻时刻位置上的分裂团块合并为覆盖目标整体的单一团块
        stat_k: 统计阈值的标准差倍数
        abs_floor: 绝对阈值下限（灰度级），防止纯净背景误检

    返回:
        boxes: [N, 4] float32，xyxy 格式
        areas: [N] float32，团块像素面积
    """
    mm = np.clip(motion_map, 0, 255).astype(np.uint8)
    # 全图几乎无运动能量时直接返回空（避免纯净背景上的数值噪声误检）
    if float(mm.std()) < 0.1 or float(mm.max()) < abs_floor:
        return np.zeros((0, 4), np.float32), np.zeros((0,), np.float32)
    thr_otsu, _ = cv2.threshold(mm, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    thr = max(float(thr_otsu), float(mm.mean()) + stat_k * float(mm.std()), abs_floor)
    binary = ((mm > thr) * 255).astype(np.uint8)
    if morph_ksize > 1:
        kernel = np.ones((morph_ksize, morph_ksize), np.uint8)
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
    if close_ksize > 1:
        kernel = np.ones((close_ksize, close_ksize), np.uint8)
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

    num, _labels, stats, _centroids = cv2.connectedComponentsWithStats(binary, connectivity=8)
    boxes, areas = [], []
    for i in range(1, num):  # 跳过背景 0
        x, y, w, h, area = stats[i]
        if area < min_area or area > max_area:
            continue
        aspect = w / max(h, 1)
        if aspect < min_aspect or aspect > max_aspect:
            continue
        boxes.append([x, y, x + w, y + h])
        areas.append(area)
    if not boxes:
        return np.zeros((0, 4), np.float32), np.zeros((0,), np.float32)
    return np.asarray(boxes, np.float32), np.asarray(areas, np.float32)


# ======================================================================
# 通用 IoU 工具
# ======================================================================
def box_iou(a: np.ndarray, b: np.ndarray):
    """
    计算两组 xyxy 框的 IoU 矩阵。

    参数: a [M,4], b [N,4]
    返回: [M, N] float32
    """
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), np.float32)
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    wh = np.clip(rb - lt, 0, None)
    inter = wh[..., 0] * wh[..., 1]
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return (inter / np.clip(union, 1e-8, None)).astype(np.float32)


# ======================================================================
# 4. 跨模态运动一致性校验（创新点①）
# ======================================================================
def cross_modal_consistency(rgb_boxes: np.ndarray, ir_boxes: np.ndarray,
                            match_iou: float = 0.1):
    """
    对 RGB 与 IR 各自提取的运动框做一致性校验。

    规则：
        - 双模态均有运动响应（IoU >= match_iou 贪心配对）→ s_m = 1.0
        - 仅单模态出现 → s_m = 0.5（保留但降权）

    参数:
        rgb_boxes, ir_boxes: [N, 4] xyxy
        match_iou: 跨模态匹配 IoU 阈值（两路未逐帧配准，取较宽松值）

    返回:
        fused_boxes: [M, 4] xyxy（双模态匹配的取并集框，单模态的保留原框）
        s_m: [M] float32 运动可信度 ∈ {1.0, 0.5}
        matched_flag: [M] bool，是否双模态一致
    """
    fused, scores, flags = [], [], []
    if len(rgb_boxes) == 0 and len(ir_boxes) == 0:
        return (np.zeros((0, 4), np.float32), np.zeros((0,), np.float32),
                np.zeros((0,), bool))

    iou = box_iou(rgb_boxes, ir_boxes)
    rgb_matched = np.zeros(len(rgb_boxes), bool)
    ir_matched = np.zeros(len(ir_boxes), bool)

    # 贪心匹配：按 IoU 从大到小配对
    pairs = []
    if iou.size:
        flat_order = np.argsort(iou.ravel())[::-1]
        for idx in flat_order:
            r, c = np.unravel_index(idx, iou.shape)
            if iou[r, c] < match_iou:
                break
            if not rgb_matched[r] and not ir_matched[c]:
                pairs.append((r, c))
                rgb_matched[r] = ir_matched[c] = True

    for r, c in pairs:  # 双模态一致 → 并集框，s_m=1.0
        lt = np.minimum(rgb_boxes[r][:2], ir_boxes[c][:2])
        rb = np.maximum(rgb_boxes[r][2:], ir_boxes[c][2:])
        fused.append(np.concatenate([lt, rb]))
        scores.append(1.0)
        flags.append(True)
    for r in np.where(~rgb_matched)[0]:  # 仅 RGB
        fused.append(rgb_boxes[r]); scores.append(0.5); flags.append(False)
    for c in np.where(~ir_matched)[0]:  # 仅 IR
        fused.append(ir_boxes[c]); scores.append(0.5); flags.append(False)

    if not fused:
        return (np.zeros((0, 4), np.float32), np.zeros((0,), np.float32),
                np.zeros((0,), bool))
    return np.asarray(fused, np.float32), np.asarray(scores, np.float32), np.asarray(flags, bool)


# ======================================================================
# 5. 时序运动余晖（创新点②配套机制）
# ======================================================================
class TemporalMotionGlow:
    """
    运动余晖缓冲：目标悬停时当帧运动线索消失，
    若某位置在过去 K 帧内出现过运动，则保留衰减的运动可信度
        s_m(t) = s_m(t0) * gamma ** (t - t0)
    """

    def __init__(self, K: int = 5, gamma: float = 0.8, match_iou: float = 0.1,
                 min_score: float = 0.05):
        self.K = int(K)
        self.gamma = float(gamma)
        self.match_iou = float(match_iou)
        self.min_score = float(min_score)
        self._history = []  # 每项: (boxes [N,4], scores [N])

    def update(self, boxes: np.ndarray, scores: np.ndarray):
        """
        写入当帧运动框，并返回叠加余晖后的运动框集合。

        参数:
            boxes: [N, 4] xyxy 当帧 MPG 输出框
            scores: [N] 当帧运动可信度

        返回:
            out_boxes: [M, 4]，out_scores: [M]
            （当帧框保持原值，余晖框给出衰减可信度，重合框以当帧为准）
        """
        self._history.append((boxes.copy(), scores.copy()))
        if len(self._history) > self.K:
            self._history.pop(0)

        out_boxes = [b for b in boxes]
        out_scores = [s for s in scores]
        # 从最近一帧往前回溯
        for lag, (hb, hs) in enumerate(reversed(self._history[:-1]), start=1):
            decayed = hs * (self.gamma ** lag)
            keep = decayed >= self.min_score
            hb, decayed = hb[keep], decayed[keep]
            if len(hb) == 0:
                continue
            if len(boxes):
                iou = box_iou(hb, boxes)
                overlapped = iou.max(axis=1) >= self.match_iou
            else:
                overlapped = np.zeros(len(hb), bool)
            for box, sc, ov in zip(hb, decayed, overlapped):
                if not ov:  # 与当帧框不重合的历史运动 → 作为余晖框保留
                    out_boxes.append(box)
                    out_scores.append(float(sc))
        if not out_boxes:
            return np.zeros((0, 4), np.float32), np.zeros((0,), np.float32)
        return np.asarray(out_boxes, np.float32), np.asarray(out_scores, np.float32)

    def reset(self):
        self._history.clear()


# ======================================================================
# 6. 轨迹级伪标签滤波（创新点③，可插拔）
# ======================================================================
class TrackletFilter:
    """
    按伪框 IoU 贪心关联成 tracklet：
        - 长度 >= min_len 的 tracklet 保留
        - 孤立单帧伪框丢弃
        - tracklet 中间断帧用线性插值补伪框，置信度乘 interp_decay

    用法（离线批处理模式）：
        tf = TrackletFilter()
        filtered = tf.filter_sequence(frame_dets)  # frame_dets: List[(boxes, scores)]
    """

    def __init__(self, assoc_iou: float = 0.2, min_len: int = 3,
                 max_gap: int = 5, interp_decay: float = 0.6):
        self.assoc_iou = float(assoc_iou)
        self.min_len = int(min_len)
        self.max_gap = int(max_gap)
        self.interp_decay = float(interp_decay)

    def _associate(self, frame_dets):
        """贪心 IoU 关联（向量化版）：返回 tracklets，每个为 dict{frame_idx: (box, score)}

        与原逐对调用 box_iou 的实现语义一致（每帧内按 score 降序贪心），
        但 IoU 矩阵每帧只算一次，避免 N_box × N_tr 次 numpy 小调用造成的
        长时间 CPU 空转。唯一差异：同帧新建轨迹不参与当帧后续匹配（原实现
        允许同帧自关联，属无意义行为）。
        """
        active, finished = [], []
        for t, (boxes, scores) in enumerate(frame_dets):
            for tr in active:
                tr['missed'] += 1
            if len(boxes):
                order = np.argsort(-scores)
                n_active = len(active)
                if n_active:
                    last_boxes = np.stack(
                        [tr['dets'][max(tr['dets'].keys())][0] for tr in active])
                    iou_mat = box_iou(boxes, last_boxes)  # [N_box, N_tr]
                for bi in order:
                    best = None
                    if n_active:
                        ti = int(iou_mat[bi].argmax())
                        if iou_mat[bi, ti] >= self.assoc_iou:
                            best = active[ti]
                    if best is not None:
                        best['dets'][t] = (boxes[bi].copy(), float(scores[bi]))
                        best['missed'] = 0
                    else:
                        active.append({'dets': {t: (boxes[bi].copy(), float(scores[bi]))},
                                       'missed': 0})
            # 超时未关联的 tracklet 封存
            still = [tr for tr in active if tr['missed'] <= self.max_gap]
            finished += [tr for tr in active if tr['missed'] > self.max_gap]
            active = still
        return active + finished

    def filter_sequence(self, frame_dets):
        """
        参数:
            frame_dets: List of (boxes [N,4] xyxy, scores [N])，按帧序排列

        返回:
            filtered: List of (boxes, scores)，与输入等长；
                      孤立框被删除，断帧处插入线性插值框（score *= interp_decay）
        """
        T = len(frame_dets)
        out = [([], []) for _ in range(T)]
        for tr in self._associate(frame_dets):
            frames = sorted(tr['dets'].keys())
            if len(frames) < self.min_len:
                continue  # 孤立/短轨迹丢弃
            for f in frames:  # 保留原检出
                box, sc = tr['dets'][f]
                out[f][0].append(box); out[f][1].append(sc)
            for f0, f1 in zip(frames[:-1], frames[1:]):  # 断帧线性插值回补
                gap = f1 - f0
                if 1 < gap <= self.max_gap:
                    b0, s0 = tr['dets'][f0]
                    b1, s1 = tr['dets'][f1]
                    for k in range(1, gap):
                        r = k / gap
                        out[f0 + k][0].append(b0 * (1 - r) + b1 * r)
                        out[f0 + k][1].append(float(min(s0, s1) * self.interp_decay))
        result = []
        for boxes, scores in out:
            if boxes:
                result.append((np.asarray(boxes, np.float32), np.asarray(scores, np.float32)))
            else:
                result.append((np.zeros((0, 4), np.float32), np.zeros((0,), np.float32)))
        return result


# ======================================================================
# 7. 双阈值伪标签裁决（创新点②核心规则）
# ======================================================================
def adjudicate(det_boxes: np.ndarray, det_scores: np.ndarray,
               motion_boxes: np.ndarray, motion_scores: np.ndarray,
               tau_high: float = 0.6, tau_low: float = 0.2,
               support_iou: float = 0.3, suspect_weight: float = 0.3):
    """
    检测置信度 s_c 与运动可信度 s_m 联合裁决伪标签（与论文 Method 小节一一对应）。

    规则:
        a) 有运动支持（IoU > support_iou）且 s_c > tau_high → 高质量，w = s_c * s_m
        b) 有运动支持且 tau_low < s_c <= tau_high → 运动背书捞回，w = s_c * s_m
        c) s_c > tau_high 但无运动支持 → 可疑降权，w = suspect_weight * s_c
        d) 无运动支持且 s_c <= tau_high → 丢弃

    返回:
        keep_boxes: [K, 4]，keep_weights: [K] w_i，
        keep_labels: [K] int，取值 0/1/2 对应规则 a/b/c（用于可视化与统计）
    """
    if len(det_boxes) == 0:
        return (np.zeros((0, 4), np.float32), np.zeros((0,), np.float32),
                np.zeros((0,), np.int64))

    iou = box_iou(det_boxes, motion_boxes)  # [N, M]
    if iou.shape[1] > 0:
        best_idx = iou.argmax(axis=1)
        supported = iou.max(axis=1) > support_iou
        s_m = np.where(supported, motion_scores[best_idx], 0.0).astype(np.float32)
    else:
        supported = np.zeros(len(det_boxes), bool)
        s_m = np.zeros(len(det_boxes), np.float32)

    s_c = det_scores.astype(np.float32)
    high = s_c > tau_high
    mid = (s_c > tau_low) & ~high

    keep_boxes, keep_w, keep_l = [], [], []
    for i in range(len(det_boxes)):
        if supported[i] and high[i]:                       # 规则 a
            keep_boxes.append(det_boxes[i]); keep_w.append(s_c[i] * s_m[i]); keep_l.append(0)
        elif supported[i] and mid[i]:                      # 规则 b：捞回（召回增益来源）
            keep_boxes.append(det_boxes[i]); keep_w.append(s_c[i] * s_m[i]); keep_l.append(1)
        elif high[i] and not supported[i]:                 # 规则 c：可疑降权
            keep_boxes.append(det_boxes[i]); keep_w.append(s_c[i] * suspect_weight); keep_l.append(2)
        # 其余（规则 d）丢弃
    if not keep_boxes:
        return (np.zeros((0, 4), np.float32), np.zeros((0,), np.float32),
                np.zeros((0,), np.int64))
    return (np.asarray(keep_boxes, np.float32), np.asarray(keep_w, np.float32),
            np.asarray(keep_l, np.int64))


# ======================================================================
# 8. MPG 总装：单帧处理 + 序列处理 + 离线缓存
# ======================================================================
class MotionPseudoGenerator:
    """运动伪标签生成器（MPG）主类，组合 GMC/差分/校验/余晖全部环节。"""

    def __init__(self, cfg: dict = None):
        cfg = cfg or {}
        self.gmc = GlobalMotionCompensator(downsample=cfg.get('gmc_downsample', 2))
        # 离线 MPG 面向微小目标，默认较小去噪核（M3Det 在线网络输入用 11）
        self.blur_ksize = cfg.get('blur_ksize', 5)
        self.blur_sigma = cfg.get('blur_sigma', 1.5)
        self.blob_cfg = dict(
            min_area=cfg.get('min_area', 4), max_area=cfg.get('max_area', 1024),
            min_aspect=cfg.get('min_aspect', 0.2), max_aspect=cfg.get('max_aspect', 5.0),
            morph_ksize=cfg.get('morph_ksize', 3), close_ksize=cfg.get('close_ksize', 5),
            stat_k=cfg.get('stat_k', 3.0), abs_floor=cfg.get('abs_floor', 2.0),
        )
        self.match_iou = cfg.get('match_iou', 0.1)
        # 离线 MPG 默认使用以当前帧为中心的非因果差分（消除一帧定位滞后）；
        # 需要因果设定（与在线部署对齐）时置 False
        self.centered_diff = cfg.get('centered_diff', True)
        # 运动团块外接框通常小于目标真实范围（帧差分对边缘欠覆盖），
        # 且差分定位系统性滞后于目标当前位置，故对融合框做固定外扩（像素）
        self.box_expand = float(cfg.get('box_expand', 2.0))
        self.glow = TemporalMotionGlow(
            K=cfg.get('glow_K', 5), gamma=cfg.get('glow_gamma', 0.8),
            match_iou=self.match_iou, min_score=cfg.get('glow_min_score', 0.05))
        self.use_glow = cfg.get('use_glow', True)

    @staticmethod
    def _to_gray(img: np.ndarray):
        """BGR/RGB 彩图或灰度图 → 单通道 float32"""
        if img.ndim == 3:
            return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
        return img.astype(np.float32)

    def _fuse(self, motion_rgb, motion_ir, img_shape, use_glow=None):
        """双模态运动图 → 团块 → 跨模态校验 → 框外扩 → 时序余晖（共享尾段逻辑）"""
        rgb_boxes, _ = extract_blobs(motion_rgb, **self.blob_cfg)
        ir_boxes, _ = extract_blobs(motion_ir, **self.blob_cfg)
        boxes, s_m, _flags = cross_modal_consistency(rgb_boxes, ir_boxes, self.match_iou)

        # 框外扩（补偿差分欠覆盖与定位滞后），并裁剪到图像范围
        if self.box_expand > 0 and len(boxes):
            h, w = img_shape
            boxes = boxes.copy()
            boxes[:, [0, 1]] -= self.box_expand
            boxes[:, [2, 3]] += self.box_expand
            boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0, w)
            boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0, h)

        if use_glow is None:
            use_glow = self.use_glow
        if use_glow:
            boxes, s_m = self.glow.update(boxes, s_m)
        return boxes, s_m

    def process_frame(self, rgb_t2, rgb_t1, rgb_t, ir_t2, ir_t1, ir_t, use_glow=None):
        """因果三帧差分（t-2, t-1, t），与在线部署设定对齐。"""
        motion_rgb = tri_frame_diff(self._to_gray(rgb_t2), self._to_gray(rgb_t1),
                                    self._to_gray(rgb_t), self.gmc,
                                    self.blur_ksize, self.blur_sigma)
        motion_ir = tri_frame_diff(self._to_gray(ir_t2), self._to_gray(ir_t1),
                                   self._to_gray(ir_t), self.gmc,
                                   self.blur_ksize, self.blur_sigma)
        return self._fuse(motion_rgb, motion_ir, self._to_gray(rgb_t).shape, use_glow)

    def process_frame_centered(self, rgb_prev, rgb_cur, rgb_next,
                               ir_prev, ir_cur, ir_next, use_glow=None):
        """以当前帧为中心的非因果三帧差分（t-1, t, t+1），消除定位滞后。"""
        motion_rgb = centered_diff(self._to_gray(rgb_prev), self._to_gray(rgb_next),
                                   self._to_gray(rgb_cur), self.gmc,
                                   self.blur_ksize, self.blur_sigma)
        motion_ir = centered_diff(self._to_gray(ir_prev), self._to_gray(ir_next),
                                  self._to_gray(ir_cur), self.gmc,
                                  self.blur_ksize, self.blur_sigma)
        return self._fuse(motion_rgb, motion_ir, self._to_gray(rgb_cur).shape, use_glow)

    def process_sequence(self, rgb_frames, ir_frames, stride_offset=2):
        """
        处理整条视频序列（滑动三帧窗口），返回与输入等长的
        (all_boxes List[[N,4]], all_scores List[[N]])。
        centered_diff=True 时用 (t-1, t, t+1) 窗口（首末帧无输出），
        否则用因果窗口 (t-2, t-1, t)（前 stride_offset 帧无输出）。
        """
        self.glow.reset()
        T = len(rgb_frames)
        all_boxes = [np.zeros((0, 4), np.float32) for _ in range(T)]
        all_scores = [np.zeros((0,), np.float32) for _ in range(T)]
        if self.centered_diff:
            frame_range = range(1, T - 1)
        else:
            frame_range = range(stride_offset, T)
        for t in frame_range:
            if self.centered_diff:
                b, s = self.process_frame_centered(
                    rgb_frames[t - 1], rgb_frames[t], rgb_frames[t + 1],
                    ir_frames[t - 1], ir_frames[t], ir_frames[t + 1])
            else:
                b, s = self.process_frame(
                    rgb_frames[t - 2], rgb_frames[t - 1], rgb_frames[t],
                    ir_frames[t - 2], ir_frames[t - 1], ir_frames[t])
            all_boxes[t], all_scores[t] = b, s
        return all_boxes, all_scores

    # ---------------- 离线缓存 ----------------
    @staticmethod
    def save_cache(path, all_boxes, all_scores):
        """把一条序列的运动框缓存为 .npz（变长数组用 object 存储）"""
        np.savez_compressed(
            path,
            boxes=np.asarray(all_boxes, dtype=object),
            scores=np.asarray(all_scores, dtype=object),
        )

    @staticmethod
    def load_cache(path):
        """读取 .npz 缓存，返回 (List[boxes], List[scores])"""
        data = np.load(path, allow_pickle=True)
        boxes = [np.asarray(b, np.float32).reshape(-1, 4) for b in data['boxes']]
        scores = [np.asarray(s, np.float32).reshape(-1) for s in data['scores']]
        return boxes, scores
