#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""E5f 迁移验证：YOLO11n 在 TMRGBT-U2U rgb100 划分上的基线训练。
与 YOLO26n / YOLOv8n 基线完全同配置：
epochs=230, batch=16, imgsz=640, optimizer=auto, lr0=0.01, seed=0。
训后输出 val/test 指标到 baseline_metrics.json。
"""
import json
from pathlib import Path

from ultralytics import YOLO

OUT = Path('/path/to/YD-Lite/runs/transfer_yolo11n')
OUT.mkdir(parents=True, exist_ok=True)
DATA = '/path/to/datasets/TMRGBT-U2U/comparison/rgb100.yaml'
CKPT0 = 'yolo11n.pt'


def main():
    m = YOLO(CKPT0)
    m.train(data=DATA, epochs=230, batch=16, imgsz=640, device=0,
            optimizer='auto', lr0=0.01, seed=0, deterministic=True,
            project=str(OUT), name='baseline', exist_ok=True, verbose=False)

    best = OUT / 'baseline' / 'weights' / 'best.pt'
    mq = YOLO(str(best))
    res = {}
    for split in ('val', 'test'):
        r = mq.val(data=DATA, split=split, imgsz=640, batch=16, device=0,
                   verbose=False, plots=False, save=False)
        res[split] = {'ap50': float(r.box.map50), 'ap50_95': float(r.box.map)}
        print(f'[v11-train] {split}: AP50={res[split]["ap50"]:.4f} '
              f'AP50:95={res[split]["ap50_95"]:.4f}', flush=True)
    n_params = sum(p.numel() for p in mq.model.parameters())
    with open(OUT / 'baseline_metrics.json', 'w') as f:
        json.dump({'params': n_params, 'eval': res}, f, indent=1)
    print('[done] ALL DONE', flush=True)


if __name__ == '__main__':
    main()
