# MPDet26：以 YOLO26 为基线的 MPDet 嫁接改进

本项目把 **MPDet 的全部创新**重新嫁接到 **Ultralytics YOLO26** 基线上（替换此前 M3Det/YOLOv5 骨架方案）。

## 基线 vs 创新对照

**YOLO26 基线特性**（2025-09 Ultralytics 发布）：
- 端到端免 NMS 检测头（一对一分配），推理无后处理；
- 移除 DFL，直接边框回归（`reg_max=1`）；
- Progressive Loss + STAL 小目标感知标签分配 + MuSGD 优化器；
- P2 变体提供 stride-4 小目标检测头（契合无人机微小目标）。

**嫁接的 MPDet 创新**（与 M3Det 版一致，逐一对应）：

| 创新 | 模块 | 在 YOLO26 上的落点 |
|---|---|---|
| ① 三帧运动引导 | `TriFrameMotion` + `MotionMamba26` | 12 通道输入解包 → 运动补偿三帧差分 → 运动引导场 |
| ② 多模态对齐融合 | `MEMFusion26`（TargetAlign + ModalWeight + 空间注意力 + 运动引导） | RGB/IR 双 YOLO26 主干，P3/P4/P5 三级显式融合，辅助损失监督 |
| ③ 运动伪标签 | MPG（`mpdet_utils/motion_pseudo.py`）+ 双阈值裁决 | Teacher 端到端输出直接阈值过滤（免 NMS），与运动框裁决 |
| ④ 轨迹级一致性 | `TrackletFilter` + `L_temporal` | 可插拔滤波尾段 + 相邻帧中心平滑损失 |
| 半监督框架 | EMA Teacher + 1:3 双数据流 + 逐目标加权 L_unsup（`w_i = s_c·s_m`）+ λ_u ramp-up | `WeightedE2ELoss`（TAL 分配不变，缩放 target_scores 注入权重） |

## 嫁接的技术要点

- ultralytics 的 `parse_model` 对未知模块只做 `c2 = ch[f]`，多输入/变通道自定义模块会报错或污染通道簿记。本项目 vendored 一份 8.4 版解析器（`mpdet26/parser.py`），为 5 个自定义模块补了通道簿记分支——与 M3Det 当年改 YOLOv5 `yolo.py` 的方式等价；
- `MPDet26Model(DetectionModel)` 仅在构造期间临时替换解析器，不影响同进程其他 ultralytics 模型；
- YOLO26 端到端损失（一对多 + 一对一，o2m 衰减）完整保留，MPDet 权重注入通过缩放 TAL 的 `target_scores` 实现，分配逻辑不变；
- `MotionMamba26` 优先使用 `mamba_ssm` 双向 Mamba 后端（需 CUDA），缺失时自动退化为纯卷积版（M3Det 自带的兜底实现），CPU 也可跑通。

## 目录结构

```
MPDet_yolo26/
├── models/mpdet26.yaml         # ★ 结构：YOLO26-P2 + 运动分支 + 双主干 + MEM-Fusion（ch=12）
├── mpdet26/                    # ★ 嫁接层
│   ├── modules.py              #   InputSplitter/TriFrameMotion/MotionMamba26/ModalitySelector/MEMFusion26
│   ├── parser.py               #   vendored parse_model + MPDet26Model
│   ├── losses.py               #   WeightedDetectionLoss/WeightedE2ELoss/memfusion_aux_loss
│   └── teacher.py              #   EMA Teacher + 双阈值伪标签裁决 + 相邻帧匹配
├── mpdet_utils/                # 框架无关模块（与 M3Det 版共用，已实测）
│   ├── motion_pseudo.py        #   MPG：GMC 补偿 + 差分 + 连通域 + 跨模态校验 + 余晖 + tracklet
│   ├── datasets.py             #   12 通道数据集 / 四图一致增广 / 1:3 半监督 DataLoader
│   └── loss.py                 #   时序平滑损失等
├── train_mpdet26.py            # ★ 三阶段训练入口
├── val_mpdet26.py              # ★ 评估入口（mAP@0.5 / mAP@[.5:.95]）
├── verify_motion_pseudo.py     # MPG 离线验证（含合成数据 --self-test）
├── precompute_motion_cache.py  # MPG 离线预计算 → motion_cache/*.npz
├── configs/mpdet26.yaml        # 全部超参数
└── requirements.txt
```

## 训练与验证指南

### 0. 环境准备

```bash
pip install -r requirements.txt        # torch + ultralytics==8.4.118 + opencv 等
# 可选（GPU 上启用 Mamba 后端）：
# pip install mamba-ssm
```

### 1. 数据准备

数据集根目录（`configs/mpdet26.yaml` 中 `data.root`）需包含：

```
<data_root>/
├── images/visible/   {group}_{scene}_{frame}.jpg   # RGB
├── images/infrared/  {group}_{scene}_{frame}.jpg   # IR（与 RGB 同名）
├── labels/visible/   {stem}.txt                    # RGB 侧 YOLO 标注（TMRGBT-U2U 实际布局）
├── labels/infrared/  {stem}.txt                    # （可选）IR 标注，供视差监督
├── splits/           train.txt / val.txt / test.txt # 场景级划分
└── motion_cache/     {group}_{scene}.npz           # 第 3 步生成
```

### 2. MPG 自检（不依赖数据集，验证运动伪标签模块本身）

```bash
python verify_motion_pseudo.py --self-test --output-dir runs/verify_mpg_selftest
# 参考指标：Recall@0.5≈0.867，中心命中率≈0.933
```

### 3. MPG 离线预计算

```bash
python precompute_motion_cache.py --config configs/mpdet26.yaml
# 生成 <data_root>/motion_cache/{scene}.npz，训练时只读
```

### 4. 三阶段训练

```bash
# 阶段1 Burn-in（50 epoch，全监督：YOLO26 端到端检测损失 + MEM-Fusion 辅助损失）
python train_mpdet26.py --config configs/mpdet26.yaml --stage burnin

# 阶段2 半监督主训练（150 epoch，标注:无标注=1:3，EMA Teacher）
python train_mpdet26.py --config configs/mpdet26.yaml --stage semi \
    --weights runs/mpdet26/exp_burnin/weights/best.pt

# 阶段3 微调（30 epoch，全量标注 + 高置信伪标签合并）
python train_mpdet26.py --config configs/mpdet26.yaml --stage finetune \
    --weights runs/mpdet26/exp_semi/weights/best.pt
```

**预训练主干迁移（加速收敛）**：`configs/mpdet26.yaml` 中 `model.pretrain: yolo26n.pt` 默认开启。
Burn-in 启动时自动把 YOLO26 官方预训练主干迁移到 RGB+IR 双主干（层映射：官方主干层 0–10 → MPDet26 层 4–14 与 16–26，形状完全一致）；运动分支、MEMFusion26、P2 检测头为新增结构，从零训练。配合 `freeze_backbone_epochs: 10`：前 10 个 epoch 冻结双主干只训新增结构，之后解冻联合微调。首次运行 `yolo26n.pt` 会经 ultralytics 自动下载。设 `pretrain: ''` 则退回从零训练。`--weights` 传入阶段权重时优先级高于预训练迁移。

### 5. 验证

```bash
python val_mpdet26.py --config configs/mpdet26.yaml \
    --weights runs/mpdet26/exp_finetune/weights/best.pt --split test
# 输出 mAP@0.5、mAP@[0.5:0.95] 与 runs/val_mpdet26_results.csv 明细
```

### 6. 常用消融与实验矩阵（`configs/mpdet26.yaml`）

- `pseudo.use_mid_rescue`：规则 b 中置信捞回开关；
- `pseudo.glow.enabled`：时序运动余晖开关；
- `tracklet.enabled`：轨迹级滤波开关；
- `data.label_ratio ∈ {0.1, 0.3, 0.5, 1.0}` × `seed ×3`：标注比例实验矩阵；
- `model.optimizer: adamw / sgd / musgd`：优化器对比；本数据集正式配方采用 AdamW（SGD+强增广已验证不收敛）；
- 基线对照：直接用 ultralytics 原版 `yolo26n.pt` 训练同数据集即得 YOLO26 基线 mAP，与 MPDet26 对比即嫁接收益。

## 与 M3Det 版的关系

- 论文契约保持一致：12 通道输入顺序 `RGB_t | IR_t | RGB_t-1 | RGB_t-2`、邻帧场景边界安全、MEM-Fusion 辅助损失（L_field/L_weight/L_motion）、逐目标权重 `w_i = s_c·s_m`；
- 骨架差异：YOLOv5 anchor-based → YOLO26 anchor-free 端到端；NMS 后处理 → 免 NMS 直接过滤；DFL → 直接回归 + L1；
- `mpdet_utils` 包与 M3Det 整合版保持一致（MPG 自检指标可直接对比）。

## 当前验证状态

- 整合代码已通过 Python 语法检查，MPG 模块通过合成数据自检（Recall@0.5≈0.867）；
- 已在 RTX 4080 SUPER + PyTorch 2.8.0 + ultralytics 8.4.118 环境完成 burn-in → semi → finetune → test 全流程；
- TMRGBT-U2U 当前划分下，最终 test mAP@0.5 = 0.8778，mAP@[0.5:0.95] = 0.3430；最终权重位于 `runs/mpdet26/exp_finetune/weights/best.pt`。
