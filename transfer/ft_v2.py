#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""FT v2: train the ACTUAL pruned model (fix for the pretrained=False rebuild bug).

Root cause of the old bug: YOLO().train() with pretrained=False rebuilds the
model from self.model.yaml (original, unpruned config) and discards the
weights, so the old "pruned + FT" runs trained an unpruned model from scratch.
Fix: inject the pruned module into overrides and set mp.ckpt=None to skip the
post-creation rebuild block in Model.train().
"""
import argparse
import json

import torch

import ultralytics.engine.trainer as T
_orig_check = T.check_model_file_from_stem
T.check_model_file_from_stem = lambda m: m if isinstance(m, torch.nn.Module) else _orig_check(m)

from ultralytics import YOLO

p = argparse.ArgumentParser()
p.add_argument('--struct', required=True)
p.add_argument('--data', required=True)
p.add_argument('--out', required=True)
p.add_argument('--name', required=True)
p.add_argument('--epochs', type=int, default=30)
p.add_argument('--seed', type=int, default=0)
args = p.parse_args()

struct_ck = torch.load(args.struct, map_location='cpu', weights_only=False)
n_struct = sum(v.numel() for v in struct_ck['model'].state_dict().values())
print(f'[ft-v2] struct numel: {n_struct}', flush=True)

mp = YOLO(args.struct)
mp.overrides['model'] = mp.model   # inject pruned module
mp.ckpt = None                     # skip rebuild-from-yaml block
mp.train(data=args.data, epochs=args.epochs, batch=16, imgsz=640, device=0,
         optimizer='AdamW', lr0=1e-3, lrf=0.01,
         project=args.out, name=args.name, exist_ok=True,
         verbose=False, seed=args.seed, deterministic=True)

best = f'{args.out}/{args.name}/weights/best.pt'
ck = torch.load(best, map_location='cpu', weights_only=False)
n_trained = sum(v.numel() for v in ck['model'].state_dict().values())
print(f'[ft-v2] trained numel: {n_trained} (struct {n_struct})', flush=True)
assert n_trained == n_struct, 'trained model is NOT the pruned structure!'

mq = YOLO(best)
res = {}
for split in ('val', 'test'):
    r = mq.val(data=args.data, split=split, imgsz=640, batch=16, device=0,
               verbose=False, plots=False, save=False)
    res[split] = {'ap50': float(r.box.map50), 'ap50_95': float(r.box.map)}
    print(f'[ft-v2] {split}: AP50={res[split]["ap50"]:.4f} '
          f'AP50:95={res[split]["ap50_95"]:.4f}', flush=True)

metrics = {'struct': args.struct, 'numel_struct': int(n_struct),
           'numel_trained': int(n_trained), 'eval': res}
out_json = f'{args.out}/ft_metrics_v2_{args.name}.json'
with open(out_json, 'w') as f:
    json.dump(metrics, f, indent=1)
print(f'[done] {out_json}', flush=True)
