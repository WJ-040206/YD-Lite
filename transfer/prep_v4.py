#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Prepare shuffled train lists (seed reruns) + DroneVehicle full-train yaml."""
import random
from pathlib import Path

# 1) TMRGBT shuffled train lists for genuine data-order replicates
TMR = Path('/path/to/datasets/TMRGBT-U2U')
src = (TMR / 'comparison/lists/rgb100_train.txt').read_text().strip().splitlines()
for tag, sd in (('s1', 101), ('s2', 202)):
    rng = random.Random(sd)
    shuffled = src.copy()
    rng.shuffle(shuffled)
    (TMR / f'comparison/lists/rgb100_{tag}_train.txt').write_text('\n'.join(shuffled) + '\n')
    yaml_text = (TMR / 'comparison/rgb100.yaml').read_text().replace(
        'rgb100_train.txt', f'rgb100_{tag}_train.txt')
    (TMR / f'comparison/rgb100_{tag}.yaml').write_text(yaml_text)
    print(f'[prep] rgb100_{tag}.yaml written, {len(shuffled)} images')

# 2) DroneVehicle full-train list + yaml
DV = Path('/path/to/datasets/DroneVehicle_MPDet')
l1 = (DV / 'comparison/lists/rgb10_train.txt').read_text().strip().splitlines()
l2 = (DV / 'comparison/lists/rgb_train_unlabeled.txt').read_text().strip().splitlines()
full = l1 + l2
(DV / 'comparison/lists/rgb100_train.txt').write_text('\n'.join(full) + '\n')
yaml_dv = f"""path: {DV}
train: comparison/lists/rgb100_train.txt
val: comparison/lists/val_vis.txt
test: comparison/lists/test_vis.txt
nc: 1
names: [vehicle]
"""
(DV / 'comparison/dv_rgb100.yaml').write_text(yaml_dv)
print(f'[prep] dv_rgb100.yaml written, {len(full)} images')
