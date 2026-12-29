#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
MPG 离线预计算：对数据集全部序列预计算运动框，缓存为 .npz
==========================================================

用法：
    python precompute_motion_cache.py \
        --data-root /path/to/datasets/wj_datasets/TMRGBT-U2U \
        --config configs/mpdet26.yaml \
        --splits train val test

输出：
    <data-root>/motion_cache/{scene}.npz   # 每条序列一个文件，帧序与 splits 中一致

训练时 SemiDataset 只读取缓存，不在线计算运动框。
"""

import argparse
import sys
from pathlib import Path

import cv2
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mpdet_utils.motion_pseudo import MotionPseudoGenerator  # noqa: E402


def parse_scene_key(stem: str) -> str:
    parts = stem.split('_')
    return '_'.join(parts[:2]) if len(parts) >= 3 else parts[0]


def load_split_scenes(root: Path, split: str):
    """读取 splits/<split>.txt，返回 {scene: [stems 按帧序]}"""
    txt = root / 'splits' / f'{split}.txt'
    if not txt.exists():
        print(f'[warn] 缺少 {txt}，跳过该 split')
        return {}
    scenes = {}
    for line in txt.read_text(encoding='utf-8').splitlines():
        if line.strip():
            # 兼容 stem / 单路径 / RGB-IR-label 三元组行格式
            stem = Path(line.strip().split()[0]).stem
            scenes.setdefault(parse_scene_key(stem), []).append(stem)
    return scenes


def main():
    ap = argparse.ArgumentParser(description='MPG 离线预计算运动框缓存')
    ap.add_argument('--data-root', required=True)
    ap.add_argument('--config', default='configs/mpdet26.yaml')
    ap.add_argument('--splits', nargs='+', default=['train', 'val', 'test'])
    args = ap.parse_args()

    root = Path(args.data_root)
    with open(args.config, encoding='utf-8') as f:
        cfg = yaml.safe_load(f)
    mpg = MotionPseudoGenerator(cfg.get('mpg', {}))

    out_dir = root / 'motion_cache'
    out_dir.mkdir(exist_ok=True)

    for split in args.splits:
        scenes = load_split_scenes(root, split)
        for scene, stems in sorted(scenes.items()):
            out_path = out_dir / f'{scene}.npz'
            if out_path.exists():
                print(f'[skip] {scene} 缓存已存在')
                continue
            rgb_frames, ir_frames = [], []
            for stem in stems:
                rgb = cv2.imread(str(root / 'images' / 'visible' / f'{stem}.jpg'))
                ir = cv2.imread(str(root / 'images' / 'infrared' / f'{stem}.jpg'))
                if rgb is None or ir is None:
                    continue
                rgb_frames.append(rgb)
                ir_frames.append(ir)
            if len(rgb_frames) < 3:
                print(f'[skip] {scene} 帧数不足 3')
                continue
            boxes, scores = mpg.process_sequence(rgb_frames, ir_frames)
            MotionPseudoGenerator.save_cache(out_path, boxes, scores)
            print(f'[done] {scene}: {len(rgb_frames)} 帧 → {out_path.name}')


if __name__ == '__main__':
    main()
