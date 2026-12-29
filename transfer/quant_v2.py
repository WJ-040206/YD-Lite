#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Quant v2: rebuild pruned FP16/INT8/INT8-mix engines from the corrected
pruned FT weights and evaluate with the ultralytics validator (same protocol
as the old t3_quant scripts).
"""
import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import torch

from ultralytics import YOLO
from ultralytics import __version__ as ULTRA_VER

p = argparse.ArgumentParser()
p.add_argument('--out', required=True)
p.add_argument('--data', required=True)
p.add_argument('--val-list', required=True)
p.add_argument('--pt', required=True)
p.add_argument('--probe-json', required=True)
p.add_argument('--prefix', default='pruned_v2')
p.add_argument('--end2end', type=int, default=1)
args = p.parse_args()

OUT = Path(args.out)
DATA = args.data
IMGSZ = 640

META = {
    'description': 'Pruned v2 engine',
    'author': 'Ultralytics',
    'date': datetime.now().astimezone().isoformat(),
    'version': ULTRA_VER,
    'license': 'AGPL-3.0 License (https://ultralytics.com/license)',
    'docs': 'https://docs.ultralytics.com',
    'stride': 32,
    'task': 'detect',
    'head': 'Detect',
    'batch': 1,
    'imgsz': [IMGSZ, IMGSZ],
    'names': {0: 'drone'},
    'end2end': bool(args.end2end),
    'args': {'dynamic': False},
}


def letterbox(img, new=IMGSZ):
    h, w = img.shape[:2]
    r = min(new / h, new / w)
    nh, nw = int(round(h * r)), int(round(w * r))
    img = cv2.resize(img, (nw, nh))
    top, left = (new - nh) // 2, (new - nw) // 2
    img = cv2.copyMakeBorder(img, top, new - nh - top, left, new - nw - left,
                             cv2.BORDER_CONSTANT, value=(114, 114, 114))
    return img


def wrap_engine(engine_bytes, out_path):
    meta = json.dumps(META)
    with open(out_path, 'wb') as f:
        f.write(len(meta).to_bytes(4, byteorder='little', signed=True))
        f.write(meta.encode())
        f.write(engine_bytes)


def main():
    exempt = json.loads(Path(args.probe_json).read_text())['exempt_layers']
    keep = [f'/model.{i}/' for i in exempt]
    print(f'[quant] keep FP16 layers: {keep}', flush=True)

    import tensorrt as trt
    logger = trt.Logger(trt.Logger.WARNING)
    device = torch.device('cuda')

    calib_paths = Path(args.val_list).read_text().strip().splitlines()[:200]

    def build_engine(onnx_bytes, int8=False, keep=None):
        builder = trt.Builder(logger)
        net = builder.create_network()
        parser = trt.OnnxParser(net, logger)
        if not parser.parse(onnx_bytes):
            raise RuntimeError('ONNX parse failed')
        if keep:
            n_keep = 0
            for i in range(net.num_layers):
                layer = net.get_layer(i)
                if layer.type != trt.LayerType.CONVOLUTION:
                    continue
                if any(k in layer.name for k in keep):
                    layer.precision = trt.DataType.HALF
                    for j in range(layer.num_outputs):
                        layer.set_output_type(j, trt.DataType.HALF)
                    n_keep += 1
            print(f'[quant] keep-FP16 convs: {n_keep}', flush=True)
        cb = builder.create_builder_config()
        cb.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 4 << 30)
        cb.set_flag(trt.BuilderFlag.FP16)
        if int8:
            cb.set_flag(trt.BuilderFlag.INT8)
            if keep and hasattr(trt.BuilderFlag, 'OBEY_PRECISION_CONSTRAINTS'):
                cb.set_flag(trt.BuilderFlag.OBEY_PRECISION_CONSTRAINTS)

            class Calib(trt.IInt8EntropyCalibrator2):
                pos = 0

                def get_batch_size(self):
                    return 1

                def get_batch(self, names):
                    if self.pos >= len(calib_paths):
                        return None
                    img0 = cv2.imread(calib_paths[self.pos])
                    self.pos += 1
                    img = letterbox(img0)
                    x = torch.from_numpy(
                        np.ascontiguousarray(img[..., ::-1]).transpose(2, 0, 1)
                    ).float()[None] / 255.
                    self._buf = x.contiguous().to(device)
                    return [int(self._buf.data_ptr())]

                def read_calibration_cache(self):
                    return None

                def write_calibration_cache(self, c):
                    pass

            cb.int8_calibrator = Calib()
        return builder.build_serialized_network(net, cb)

    def bench(engine_path):
        with open(engine_path, 'rb') as f:
            meta_len = int.from_bytes(f.read(4), byteorder='little')
            f.read(meta_len)
            raw = f.read()
        runtime = trt.Runtime(logger)
        engine = runtime.deserialize_cuda_engine(raw)
        ctx = engine.create_execution_context()
        iname = engine.get_tensor_name(0)
        oname = engine.get_tensor_name(engine.num_io_tensors - 1)
        d_in = torch.empty(1, 3, IMGSZ, IMGSZ, device=device)
        d_out = torch.empty(tuple(engine.get_tensor_shape(oname)), device=device)
        ctx.set_tensor_address(iname, int(d_in.data_ptr()))
        ctx.set_tensor_address(oname, int(d_out.data_ptr()))
        x = torch.rand(1, 3, IMGSZ, IMGSZ, device=device)
        for _ in range(30):
            d_in.copy_(x)
            ctx.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(200):
            d_in.copy_(x)
            ctx.execute_async_v3(torch.cuda.current_stream().cuda_stream)
        torch.cuda.synchronize()
        return round((time.perf_counter() - t0) / 200 * 1000, 2)

    results = {}
    qj = OUT / 'quant_metrics_v2.json'
    if qj.exists():
        try:
            results = json.loads(qj.read_text())
        except Exception:
            results = {}

    wpath = Path(args.pt)
    assert wpath.exists(), f'missing weights {wpath}'
    print(f'[quant] === {args.prefix}: {wpath} ===', flush=True)
    YOLO(str(wpath)).export(format='onnx', imgsz=IMGSZ, opset=17,
                            simplify=False)
    onnx_path = Path(str(wpath).replace('.pt', '.onnx'))
    onnx_bytes = onnx_path.read_bytes()
    print(f'[quant] ONNX: {onnx_path}', flush=True)

    for mode, kw in [('fp16', {}), ('int8', {'int8': True}),
                     ('int8_mix', {'int8': True, 'keep': keep})]:
        key = f'{args.prefix}_{mode}'
        if key in results and 'error' not in results[key]:
            print(f'[quant] {key} done, skip', flush=True)
            continue
        t0 = time.time()
        try:
            eb = build_engine(onnx_bytes, **kw)
            ep = OUT / f'{key}.engine'
            wrap_engine(bytes(eb), ep)
            engine_mb = round(ep.stat().st_size / 1e6, 1)
            lat = bench(ep)
            mq = YOLO(str(ep))
            res = {}
            for split in ('val', 'test'):
                r = mq.val(data=DATA, split=split, imgsz=IMGSZ, batch=1,
                           device=0, verbose=False, plots=False, save=False)
                res[split] = {'AP50': round(float(r.box.map50), 4),
                              'AP50_95': round(float(r.box.map), 4)}
            results[key] = {'latency_ms': lat, 'engine_MB': engine_mb,
                            **{f'{s}_{k}': res[s][k] for s in res
                               for k in res[s]}}
            print(f'[quant] {key} ({time.time()-t0:.0f}s): {lat}ms '
                  f'val={res["val"]["AP50"]:.4f} '
                  f'test={res["test"]["AP50"]:.4f}', flush=True)
        except Exception as e:
            results[key] = {'error': f'{type(e).__name__}: {e}'}
            print(f'[quant] {key} FAILED: {type(e).__name__}: {e}', flush=True)
        with open(qj, 'w') as f:
            json.dump(results, f, indent=1)
    print('[done] ALL DONE', flush=True)


if __name__ == '__main__':
    main()
