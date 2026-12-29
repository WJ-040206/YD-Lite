#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Collect v2: evaluate the already-trained pruned FT models (val+test) and
assert the trained structure matches the pruned struct. No retraining.
"""
import argparse
import json

import torch
from ultralytics import YOLO

p = argparse.ArgumentParser()
p.add_argument('--struct', required=True)
p.add_argument('--best', required=True)
p.add_argument('--data', required=True)
p.add_argument('--out', required=True, help='canonical output dir for metrics json')
p.add_argument('--name', required=True)
args = p.parse_args()

n_struct = sum(v.numel() for v in torch.load(
    args.struct, map_location='cpu', weights_only=False)['model'].state_dict().values())
ck = torch.load(args.best, map_location='cpu', weights_only=False)
n_trained = sum(v.numel() for v in ck['model'].state_dict().values())
print(f'[collect] struct {n_struct} vs trained {n_trained}', flush=True)
assert n_trained == n_struct, 'structure mismatch!'

mq = YOLO(args.best)
res = {}
for split in ('val', 'test'):
    r = mq.val(data=args.data, split=split, imgsz=640, batch=16, device=0,
               verbose=False, plots=False, save=False)
    res[split] = {'ap50': float(r.box.map50), 'ap50_95': float(r.box.map)}
    print(f'[collect] {split}: AP50={res[split]["ap50"]:.4f} '
          f'AP50:95={res[split]["ap50_95"]:.4f}', flush=True)

out_json = f'{args.out}/ft_metrics_v2_{args.name}.json'
with open(out_json, 'w') as f:
    json.dump({'struct': args.struct, 'numel_struct': int(n_struct),
               'numel_trained': int(n_trained), 'eval': res}, f, indent=1)
print(f'[done] {out_json}', flush=True)
