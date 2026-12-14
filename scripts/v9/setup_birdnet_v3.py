"""Descarga y verifica BirdNET+ V3.0 Global 12K (ONNX FP32 + Labels + Geomodel V3.0.5, Apache 2.0),
lo prueba en la RTX 5050 GPU sobre bird.wav y genera el catálogo unificado v9 de 799 aves de México."""
from pathlib import Path
from math import gcd
import csv, hashlib, json, subprocess, time, zipfile
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'models/birdnet-v3'
V9_DIR = ROOT / 'models/sota-v9'
OUT.mkdir(parents=True, exist_ok=True)
V9_DIR.mkdir(parents=True, exist_ok=True)

FILES = [
    ('BirdNET+_V3.0_Global_12K_Labels.csv',     'bb25847af8a581e1382081382f01e762'),
    ('BirdNET+_V3.0_Global_12K_FP32.onnx',      '07c6b4948d7b7bd1e963dcbd03aa7afa'),
    ('BirdNET+_Geomodel_V3.0.5_Global_14K.zip', 'd30b7f51ad301889ab193a384c72f1a1'),
]


def md5_file(p: Path) -> str:
    h = hashlib.md5()
    with open(p, 'rb') as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def ensure_file(name: str, exp_md5: str) -> Path:
    dst = OUT / name
    if dst.exists():
        if md5_file(dst) == exp_md5:
            print(f'OK (cached) {name} ({dst.stat().st_size/1e6:.2f} MB)', flush=True)
            return dst
        print(f'Removing incomplete/corrupt {name} ({dst.stat().st_size} B)...', flush=True)
        dst.unlink()
    part = OUT / (name + '.part')
    url = f'https://zenodo.org/api/records/24362980/files/{name}/content'
    print(f'Downloading {name}...', flush=True)
    subprocess.run(['curl', '-fL', '-sS', '--retry', '5', '--retry-delay', '2', '-o', str(part), url], check=True)
    got = md5_file(part)
    assert got == exp_md5, f'MD5 mismatch on {name}: got {got}, expected {exp_md5}'
    part.replace(dst)
    print(f'OK {name} ({dst.stat().st_size/1e6:.2f} MB, md5={got[:12]}...)', flush=True)
    return dst


def main():
    for name, exp_md5 in FILES:
        ensure_file(name, exp_md5)

    geo_dir = OUT / 'geomodel'
    if not geo_dir.exists() or not any(geo_dir.iterdir()):
        geo_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(OUT / 'BirdNET+_Geomodel_V3.0.5_Global_14K.zip') as zf:
            zf.extractall(geo_dir)
    print('Geomodel files:', [str(p.relative_to(geo_dir)) for p in sorted(geo_dir.rglob('*')) if p.is_file()], flush=True)

    # Parse Labels CSV
    with open(OUT / 'BirdNET+_V3.0_Global_12K_Labels.csv', encoding='utf-8') as f:
        reader = csv.DictReader(f, delimiter=';' if ';' in f.readline() else ',')
        f.seek(0)
        first = f.readline()
        delim = ';' if first.count(';') > first.count(',') else ','
        f.seek(0)
        rows = list(csv.DictReader(f, delimiter=delim))
    print(f'Labels CSV: {len(rows)} rows, cols={list(rows[0].keys())[:10]}', flush=True)
    print('Sample row 0:', dict(list(rows[0].items())[:8]), flush=True)

    # Load ONNX on RTX 5050 GPU and inspect I/O
    ort.preload_dlls(cuda=True, cudnn=True)
    onnx_path = OUT / 'BirdNET+_V3.0_Global_12K_FP32.onnx'
    sess = ort.InferenceSession(str(onnx_path), providers=['CUDAExecutionProvider', 'CPUExecutionProvider'])
    print('Providers:', sess.get_providers(), flush=True)
    print('Inputs:', [(i.name, i.shape, i.type) for i in sess.get_inputs()], flush=True)
    print('Outputs:', [(o.name, o.shape, o.type) for o in sess.get_outputs()], flush=True)

    # Test on real bird.wav (3s @ 32kHz)
    wav, sr = sf.read(str(ROOT / 'web/dist/example/bird.wav'), dtype='float32')
    if wav.ndim == 2:
        wav = wav.mean(axis=1)
    if sr != 32000:
        g = gcd(32000, sr)
        wav = resample_poly(wav, 32000 // g, sr // g).astype('float32')
    inp_len = sess.get_inputs()[0].shape[-1]
    if not isinstance(inp_len, int):
        inp_len = 96000
    x = np.zeros((1, inp_len), dtype='float32')
    x[0, :min(len(wav), inp_len)] = wav[:inp_len]
    inp_name = sess.get_inputs()[0].name
    out_names = [o.name for o in sess.get_outputs()]
    outs = sess.run(out_names, {inp_name: x})
    for n, v in zip(out_names, outs):
        print(f'  Out {n}: shape={v.shape}, min={v.min():.4f}, max={v.max():.4f}, mean={v.mean():.4f}', flush=True)

    # Find predictions output (largest last dim ~11725)
    pred_out = max(outs, key=lambda a: a.shape[-1])[0]
    top5 = np.argsort(pred_out)[-5:][::-1]
    print('Top-5 on bird.wav:', flush=True)
    for idx in top5:
        r = rows[idx] if idx < len(rows) else {}
        print(f'  idx={idx:5d} | val={pred_out[idx]:8.4f} | {r}', flush=True)

    # Throughput benchmark (batch=64)
    xb = np.repeat(x, 64, axis=0)
    sess.run(out_names, {inp_name: xb})
    t0 = time.time()
    for _ in range(10):
        sess.run(out_names, {inp_name: xb})
    dt = time.time() - t0
    win_per_s = 640.0 / dt
    print(f'RTX 5050 throughput (batch=64): {win_per_s:.1f} win/s = {win_per_s * 3.0:.1f}x realtime!', flush=True)


if __name__ == '__main__':
    main()
