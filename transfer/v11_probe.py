#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""E5f 迁移验证：YOLO11n 逐层敏感性探针（30% 通道清零，与 T1 同口径）。
输出 runs/transfer_yolo11n/probe.csv + probe.json（含豁免层建议）。
注意：ultralytics val() 会原地 fuse Conv+BN，故每层重新加载 ckpt。
"""
import csv
import json
from pathlib import Path

import torch
import torch.nn as nn

from ultralytics import YOLO

OUT = Path('/path/to/YD-Lite/runs/transfer_yolo11n')
DATA = '/path/to/datasets/TMRGBT-U2U/comparison/rgb100.yaml'
CKPT = str(OUT / 'baseline/weights/best.pt')


def val_ap50(yolo):
    r = yolo.val(data=DATA, split='val', imgsz=640, batch=16, device=0,
                 verbose=False, plots=False, save=False)
    return float(r.box.map50)


def main():
    ap0 = val_ap50(YOLO(CKPT))
    print(f'[probe] baseline val AP50 = {ap0:.4f}', flush=True)

    n_layers = len(YOLO(CKPT).model.model)
    rows = []
    for i in range(n_layers):
        m = YOLO(CKPT)            # 每层全新加载，避免 val 原地 fuse 污染
        model = m.model
        mod = model.model[i]
        convs = [c for c in mod.modules()
                 if isinstance(c, nn.Conv2d) and c.out_channels >= 32]
        if not convs:
            rows.append((i, type(mod).__name__, ap0, 0.0, 'skip(no conv>=32)'))
            print(f'[probe] L{i} {type(mod).__name__}: skip', flush=True)
            del m, model
            continue
        with torch.no_grad():
            for c in convs:
                k = max(1, round(c.out_channels * 0.3))
                idx = c.weight.data.abs().flatten(1).sum(1).argsort()[:k]
                c.weight.data[idx] = 0.0
        ap = val_ap50(m)
        drop = ap0 - ap
        rows.append((i, type(mod).__name__, ap, drop, ''))
        print(f'[probe] L{i} {type(mod).__name__}: AP50={ap:.4f} drop={drop:+.4f}',
              flush=True)
        del m, model
        torch.cuda.empty_cache()

    with open(OUT / 'probe.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['layer', 'type', 'val_ap50', 'drop', 'note'])
        w.writerows(rows)

    # 自动豁免名单：drop>0.03 或 Detect 头
    exempt = sorted({r[0] for r in rows if r[3] > 0.03}
                    | {n_layers - 1})
    with open(OUT / 'probe.json', 'w') as f:
        json.dump({'baseline_val_ap50': ap0, 'exempt_layers': exempt,
                   'rows': [list(r) for r in rows]}, f, indent=1)
    print(f'[probe] 豁免层: {exempt}', flush=True)
    print('[done] ALL DONE', flush=True)


if __name__ == '__main__':
    main()
