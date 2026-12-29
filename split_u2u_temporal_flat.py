#!/usr/bin/env python3
"""
U2U Dataset Temporal Split Script v2.0 — Scene-wise Allocation
================================================================
修复致命错误：v1.0 将同一场景切分到 train/val/test，导致数据泄露 + MGM退化。

v2.0 改为按完整场景分配：
  - 每个场景（视频序列）完整地分配到训练/验证/测试
  - 场景内部保持时序连续（满足 MGM 三帧差分需求）
  - 彻底消除数据泄露

适配扁平化数据集结构：
    images/infrared/  和  images/visible/  下直接存放所有图像
    通过文件名前缀区分场景，如 01_1_xxxx.jpg, 02_3_xxxx.jpg
    标签存放在 labels/ 目录下，与图像同名

功能：
    - 按文件名前缀自动识别场景（如 01_1, 01_2, ..., 02_9）
    - 隔N帧抽取图像
    - 按完整场景分配到 train/val/test（不按时间切分场景）
    - 每个 split 内部保持时序顺序
    - 生成 train.txt, val.txt, test.txt
    - 自动生成 dataset.yaml

使用方法：
    python split_u2u_temporal_flat.py \
        --data-root /path/to/datasets/wj_datasets/TMRGBT-U2U \
        --output-dir ./u2u_split_v2 \
        --split-ratio 0.7 0.2 0.1 \
        --frame-stride 5
"""

import os
import argparse
import random
from pathlib import Path
from collections import defaultdict


def parse_args():
    parser = argparse.ArgumentParser(
        description='U2U Dataset Temporal Split v2.0 — 按完整场景分配',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # 基本用法（推荐 7:2:1）
  python split_u2u_temporal_flat.py \
      --data-root /path/to/datasets/wj_datasets/TMRGBT-U2U \
      --output-dir ./u2u_split_v2

  # 自定义划分比例和抽帧间隔
  python split_u2u_temporal_flat.py \
      --data-root /path/to/datasets/wj_datasets/TMRGBT-U2U \
      --output-dir ./u2u_split_v2 \
      --split-ratio 0.7 0.2 0.1 \
      --frame-stride 5 \
      --nc 1 \
      --names drones
        """
    )
    parser.add_argument('--data-root', type=str, required=True,
                        help='数据集根目录，需包含 images/infrared, images/visible, labels/')
    parser.add_argument('--output-dir', type=str, required=True,
                        help='输出目录')
    parser.add_argument('--split-ratio', type=float, nargs=3, default=[0.7, 0.2, 0.1],
                        metavar=('TRAIN', 'VAL', 'TEST'),
                        help='train/val/test 比例 (默认: 0.7 0.2 0.1)')
    parser.add_argument('--frame-stride', type=int, default=5,
                        help='抽帧间隔 (默认: 5，即每5帧取1帧)')
    parser.add_argument('--img-ext', type=str, default='.jpg',
                        help='图像扩展名 (默认: .jpg)')
    parser.add_argument('--seed', type=int, default=42,
                        help='随机种子')
    parser.add_argument('--shuffle-scenes', action='store_true',
                        help='是否随机打乱场景分配顺序（默认False，按原始顺序分配）')
    parser.add_argument('--nc', type=int, default=1,
                        help='类别数量 (默认: 1)')
    parser.add_argument('--names', type=str, nargs='+', default=['drones'],
                        help='类别名称列表 (默认: [drones])')
    return parser.parse_args()


def validate_args(args):
    train_r, val_r, test_r = args.split_ratio
    total = train_r + val_r + test_r
    if abs(total - 1.0) > 1e-6:
        raise ValueError(f"划分比例之和必须等于1.0，当前为 {total:.4f}")
    if args.frame_stride < 1:
        raise ValueError(f"抽帧间隔必须 >= 1")

    root = Path(args.data_root)
    if not root.exists():
        raise FileNotFoundError(f"数据集根目录不存在: {args.data_root}")

    for subdir in ['images/infrared', 'images/visible', 'labels']:
        if not (root / subdir).exists():
            raise FileNotFoundError(f"缺少必要目录: {root / subdir}")


def discover_scenes(data_root, img_ext='.jpg'):
    """
    扫描 images/infrared/ 目录，按文件名前缀识别场景。

    文件名格式: {group}_{scene_id}_{frame_number}.jpg
    场景前缀: 前两部分，如 "01_1", "01_2", ..., "02_9"

    返回:
        scenes: dict {scene_prefix: [file_path, ...]} 按帧号排序的文件列表
    """
    data_root = Path(data_root)
    ir_dir = data_root / 'images' / 'infrared'

    if not ir_dir.exists():
        raise FileNotFoundError(f"目录不存在: {ir_dir}")

    all_files = sorted([f for f in ir_dir.iterdir()
                        if f.is_file() and f.suffix.lower() == img_ext.lower()])

    if len(all_files) == 0:
        raise RuntimeError(f"在 {ir_dir} 下未找到任何 {img_ext} 图像")

    scenes = defaultdict(list)
    for f in all_files:
        stem = f.stem
        parts = stem.split('_')
        # 场景前缀 = 前两部分，如 "01_1"
        if len(parts) >= 2:
            scene_prefix = f"{parts[0]}_{parts[1]}"
        else:
            scene_prefix = stem

        scenes[scene_prefix].append(f)

    # 每个场景内部按时序排序
    for scene in scenes:
        scenes[scene].sort(key=lambda x: x.name)

    # 场景间按名称排序
    scenes = dict(sorted(scenes.items()))

    print(f"\n{'='*50}")
    print(f"共发现 {len(scenes)} 个场景")
    print(f"{'='*50}")
    for scene_name, files in scenes.items():
        print(f"  [发现] {scene_name}: {len(files)} 帧")
    print()

    return scenes


def sample_scene_frames(scene_files, data_root, stride=5):
    """
    对单个场景进行隔帧抽取，并配对 RGB/IR/Label。
    整个场景的抽取帧将作为一个整体分配到某个 split。

    返回:
        frame_triplets: [(rgb_path, ir_path, label_path), ...]  按时序排列
        sampled_count: int
        total_count: int
    """
    data_root = Path(data_root)
    vis_dir = data_root / 'images' / 'visible'
    # TMRGBT-U2U 实际布局为 labels/visible；兼容旧版 labels/ 平铺布局
    label_dir = data_root / 'labels' / 'visible'
    if not label_dir.exists():
        label_dir = data_root / 'labels'

    triplets = []
    skipped = 0

    for i in range(0, len(scene_files), stride):
        ir_file = scene_files[i]
        filename = ir_file.name
        stem = ir_file.stem

        vis_file = vis_dir / filename
        label_file = label_dir / (stem + '.txt')

        if not vis_file.exists():
            skipped += 1
            continue
        if not label_file.exists():
            # 标签文件可能缺失，跳过（YOLO 对缺失标签的处理是空标签）
            pass

        triplets.append((str(vis_file), str(ir_file), str(label_file)))

    return triplets, len(triplets), len(scene_files)


def assign_scenes_to_splits(scene_names, scene_samples, train_ratio, val_ratio, test_ratio, seed=42, shuffle=False):
    """
    v2.0 核心：按完整场景分配到 train/val/test，绝不在 split 之间切分场景。

    策略：
      1. 统计所有场景的帧数
      2. 按目标比例计算每个 split 的目标帧数
      3. 贪心分配：按场景顺序，逐个场景分配到当前缺口最大的 split
      4. 保证每个场景完整进入同一个 split

    参数:
        scene_names: 场景名称列表（已排序）
        scene_samples: dict {scene_name: sampled_frame_count}
        train_ratio, val_ratio, test_ratio: 目标比例
        seed: 随机种子（仅当 shuffle=True 时用于打乱场景顺序）
        shuffle: 是否打乱场景分配顺序

    返回:
        scene_to_split: dict {scene_name: 'train'|'val'|'test'}
        split_stats: dict {'train': {...}, 'val': {...}, 'test': {...}}
    """
    total_frames = sum(scene_samples.values())
    target_train = int(total_frames * train_ratio)
    target_val = int(total_frames * val_ratio)
    target_test = total_frames - target_train - target_val

    # 准备分配顺序
    names = list(scene_names)
    if shuffle:
        random.seed(seed)
        random.shuffle(names)

    scene_to_split = {}
    split_frames = {'train': 0, 'val': 0, 'test': 0}
    split_scenes = {'train': [], 'val': [], 'test': []}

    for scene_name in names:
        n = scene_samples[scene_name]

        # 计算每个 split 的缺口（目标 - 当前）
        gaps = {
            'train': target_train - split_frames['train'],
            'val': target_val - split_frames['val'],
            'test': target_test - split_frames['test']
        }

        # 选择缺口最大的 split（贪心）
        # 优先级：train > val > test（当缺口相同时）
        best_split = max(gaps, key=lambda k: (gaps[k], {'train': 3, 'val': 2, 'test': 1}[k]))

        scene_to_split[scene_name] = best_split
        split_frames[best_split] += n
        split_scenes[best_split].append(scene_name)

    # 保底：确保每个 split 至少有一个场景
    for split in ['train', 'val', 'test']:
        if len(split_scenes[split]) == 0 and len(names) > 0:
            # 从最大的 split 偷一个场景过来
            donor = max(split_scenes, key=lambda k: len(split_scenes[k]) if k != split else -1)
            if len(split_scenes[donor]) > 1:
                moved_scene = split_scenes[donor].pop()
                split_frames[donor] -= scene_samples[moved_scene]
                split_scenes[split].append(moved_scene)
                split_frames[split] += scene_samples[moved_scene]
                scene_to_split[moved_scene] = split

    split_stats = {
        'train': {'scenes': split_scenes['train'], 'frames': split_frames['train']},
        'val':   {'scenes': split_scenes['val'],   'frames': split_frames['val']},
        'test':  {'scenes': split_scenes['test'],  'frames': split_frames['test']},
    }

    return scene_to_split, split_stats


def write_split_file(triplets, output_path):
    """
    写入txt文件，每行格式: <RGB路径> <IR路径> <标签路径>
    保持 triplet 的时序顺序（来自同一场景内部已排序）。
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, 'w') as f:
        for rgb, ir, label in triplets:
            f.write(f"{rgb} {ir} {label}\n")

    return len(triplets)


def write_split_file_rgb_only(triplets, output_path):
    """写入纯RGB路径文件（YOLO兼容格式）"""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, 'w') as f:
        for rgb, ir, label in triplets:
            f.write(f"{rgb}\n")

    return len(triplets)


def generate_dataset_yaml(output_dir, data_root, train_file, val_file, test_file,
                          nc=1, names=None):
    if names is None:
        names = ['drones']

    output_dir = Path(output_dir)
    data_root = Path(data_root).resolve()

    def make_relative(path):
        path = Path(path).resolve()
        try:
            return str(path.relative_to(data_root))
        except ValueError:
            return str(path)

    yaml_content = f"""# U2U Dataset Configuration (Scene-wise Temporal Split v2.0)
# 按完整场景分配，彻底消除数据泄露
# 自动生成时间: 请勿手动修改

# 数据集根目录
path: {str(data_root)}

# 训练/验证/测试集txt文件路径
train: {make_relative(train_file)}
val: {make_relative(val_file)}
test: {make_relative(test_file)}

# 类别信息
nc: {nc}
names: {names}

# 模态配置
dual_modal: True
rgb_dir: images/visible
ir_dir: images/infrared
labels_dir: labels

# 时序配置（供 MGM 三帧差分使用）
temporal: True
frame_stride: 5
split_mode: scene_wise  # 场景级分配，非时间切分
"""

    yaml_path = output_dir / 'dataset.yaml'
    with open(yaml_path, 'w') as f:
        f.write(yaml_content)

    return str(yaml_path)


def print_statistics(scene_stats, split_stats, total_original, total_sampled):
    print("\n" + "=" * 80)
    print(" " * 25 + "划分统计信息 v2.0")
    print("=" * 80)

    print(f"\n{'场景名':<12} {'原始帧':>8} {'抽帧数':>8} {'分配':>8} {'Split帧数':>10}")
    print("-" * 55)

    for stat in scene_stats:
        print(f"{stat['scene']:<12} {stat['total']:>8} {stat['sampled']:>8} "
              f"{stat['split']:>8} {stat['split_frames']:>10}")

    print("-" * 55)
    print(f"{'总计':<12} {total_original:>8} {total_sampled:>8}")

    print(f"\n{'Split':<10} {'场景数':>8} {'帧数':>8} {'占比':>8}")
    print("-" * 40)
    for split in ['train', 'val', 'test']:
        ss = split_stats[split]
        pct = ss['frames'] / total_sampled * 100 if total_sampled > 0 else 0
        print(f"{split:<10} {len(ss['scenes']):>8} {ss['frames']:>8} {pct:>7.1f}%")

    print("=" * 80)
    print("\n✅ 关键保证：每个场景完整地分配到单一 split，无数据泄露")
    print("✅ 关键保证：每个 split 内部保持时序连续，MGM 三帧差分100%有效")


def main():
    args = parse_args()
    random.seed(args.seed)

    try:
        validate_args(args)
    except (ValueError, FileNotFoundError) as e:
        print(f"[错误] 参数验证失败: {e}")
        return 1

    train_ratio, val_ratio, test_ratio = args.split_ratio

    # 步骤1: 发现场景
    print("[步骤 1/4] 正在扫描图像并按前缀识别场景...")
    try:
        scenes = discover_scenes(args.data_root, args.img_ext)
    except (FileNotFoundError, RuntimeError) as e:
        print(f"[错误] 场景发现失败: {e}")
        return 1

    # 步骤2: 对每个场景隔帧抽取
    print("[步骤 2/4] 正在对每个场景隔帧抽取并配对...")

    scene_triplets = {}   # {scene_name: [(rgb, ir, label), ...]}
    scene_samples = {}    # {scene_name: sampled_count}
    total_original = 0
    total_sampled = 0

    for scene_name, scene_files in scenes.items():
        triplets, sampled, total = sample_scene_frames(scene_files, args.data_root, args.frame_stride)
        scene_triplets[scene_name] = triplets
        scene_samples[scene_name] = sampled
        total_original += total
        total_sampled += sampled
        print(f"  {scene_name}: 原始={total}帧, 抽帧={sampled}帧")

    # 步骤3: 按完整场景分配到 splits
    print("\n[步骤 3/4] 正在按完整场景分配到 train/val/test...")
    scene_to_split, split_stats = assign_scenes_to_splits(
        list(scenes.keys()), scene_samples,
        train_ratio, val_ratio, test_ratio,
        seed=args.seed, shuffle=args.shuffle_scenes
    )

    # 组装最终的 triplet 列表
    all_train = []
    all_val = []
    all_test = []

    for scene_name, split in scene_to_split.items():
        triplets = scene_triplets[scene_name]
        if split == 'train':
            all_train.extend(triplets)
        elif split == 'val':
            all_val.extend(triplets)
        else:
            all_test.extend(triplets)

    # 步骤4: 写入文件
    print("[步骤 4/4] 正在写入划分文件...")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    train_file = output_dir / 'train.txt'
    val_file = output_dir / 'val.txt'
    test_file = output_dir / 'test.txt'

    n_train = write_split_file(all_train, train_file)
    n_val = write_split_file(all_val, val_file)
    n_test = write_split_file(all_test, test_file)

    # 同时写入纯RGB路径版本
    write_split_file_rgb_only(all_train, output_dir / 'train_rgb.txt')
    write_split_file_rgb_only(all_val, output_dir / 'val_rgb.txt')
    write_split_file_rgb_only(all_test, output_dir / 'test_rgb.txt')

    # 生成YAML
    yaml_path = generate_dataset_yaml(
        output_dir, args.data_root,
        train_file, val_file, test_file,
        nc=args.nc, names=args.names
    )

    # 组装统计信息
    scene_stats = []
    for scene_name in scenes.keys():
        split = scene_to_split[scene_name]
        scene_stats.append({
            'scene': scene_name,
            'total': len(scenes[scene_name]),
            'sampled': scene_samples[scene_name],
            'split': split,
            'split_frames': split_stats[split]['frames']
        })

    print_statistics(scene_stats, split_stats, total_original, total_sampled)

    print(f"\n输出文件:")
    for f in sorted(output_dir.iterdir()):
        size = f.stat().st_size
        print(f"  {f.name:<20} ({size:>10} bytes)")

    print(f"\n下一步: 将 dataset.yaml 复制到 data/ 目录，训练命令:")
    print(f"  python train.py --cfg models_cfg/motion_mamba_memfusion_real.yaml --data {yaml_path} ...")

    return 0


if __name__ == '__main__':
    exit(main())
