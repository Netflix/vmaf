#!/usr/bin/env python3
"""Generate seed corpora for the fuzz harnesses: make_corpus.py OUT_DIR"""
import os
import random
import struct
import sys

here = os.path.dirname(os.path.abspath(__file__))
models = os.path.join(here, '..', '..', 'model')
out = sys.argv[1]
rng = random.Random(1)


def write(sub, name, data):
    os.makedirs(os.path.join(out, sub), exist_ok=True)
    with open(os.path.join(out, sub, name), 'wb') as f:
        f.write(data)


def noise(n, flat=0.8):
    base = rng.randrange(40, 200)
    return bytes(base if rng.random() < flat else rng.randrange(256) for _ in range(n))


for name, flag in (('vmaf_v0.6.1.json', 0), ('vmaf_v0.6.1.json', 8), ('vmaf_b_v0.6.3.json', 8),
                   ('vmaf_float_v0.6.1.json', 0)):
    path = os.path.join(models, name)
    if os.path.exists(path):
        with open(path, 'rb') as f:
            write('model', '%s_%d' % (name, flag), bytes([flag]) + f.read())

for i, (fmt, bpc, w, h, frames, threads, feats) in enumerate([
        (0, 0, 64, 48, 3, 0, 0x3f), (0, 1, 33, 17, 2, 1, 0x3f), (1, 2, 97, 65, 3, 0, 0x1f),
        (2, 3, 120, 90, 2, 2, 0x3f), (3, 0, 40, 40, 4, 0, 0x30), (0, 0, 190, 150, 2, 0, 0x10),
        (0, 1, 8, 8, 3, 0, 0x3f), (0, 0, 1, 1, 2, 0, 0x3f)]):
    header = bytes([fmt, bpc]) + struct.pack('>HH', w - 1, h - 1) + bytes([frames - 1, threads, feats, 1, 2, 0, 20, 1, 3])
    write('pipeline', 'seed%d' % i, header + noise(w * h * 2 * frames * 2))

for i, (w, h, c, extra) in enumerate([(64, 48, '420jpeg', ''), (33, 17, '420p10', ''), (16, 16, '422', ''),
                                      (20, 12, '444p12', ' Ip'), (32, 32, 'mono', '')]):
    bps = 2 if 'p1' in c else 1
    plane = w * h * bps
    chroma = {'420jpeg': plane // 4, '420p10': plane // 4, '422': plane // 2, '444p12': plane, 'mono': 0}[c]
    body = b''.join(b'FRAME\n' + noise(plane + 2 * chroma) for _ in range(2))
    y4m = ('YUV4MPEG2 W%d H%d F30:1%s C%s\n' % (w, h, extra, c)).encode() + body
    write('video', 'y4m%d' % i, bytes([0, 0, 0, 0, 0, 0]) + y4m)
for mode in (1, 2, 3):
    write('video', 'raw%d' % mode, bytes([mode, 1]) + struct.pack('<HH', 31, 23) + noise(32 * 24 * 3 * 2))

for i, (name, kv) in enumerate([(4, 'window_size\x0033\x00topk\x000.5'), (4, 'cambi_high_res_speedup\x00540'),
                                (1, 'adm_csf_mode\x003\x00adm_enhn_gain_limit\x001.2'), (2, 'vif_kernelscale\x001.5'),
                                (3, 'motion_force_zero\x001'), (5, 'a\x00b'), (4, 'heatmaps_path\x00/tmp/x')]):
    write('options', 'seed%d' % i, bytes([name, i % 3]) + kv.encode())
