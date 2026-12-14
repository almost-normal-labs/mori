"""Extrae embeddings (1280-d), logits de las 16 especies del álbum y 3 señales explícitas de confusores
(otras aves, insectos/anfibios, no-animales) usando BirdNET+ V3.0 Global 12K (Apache 2.0, 3s @ 32kHz)
en GPU RTX 5050 sobre todos los bancos de audio reales disponibles en disco:
  - wabad_train (7 sitios disjuntos, 613 archivos)
  - ext_wabad   (WABAD México 4 sitios + WABAD Américas 6 sitios, 581 archivos)
  - ext_pow     (Powdermill AudioMoth, 77 archivos)
  - dec10       (Cuarentena 10/12, 21 horas, 21 archivos)
"""
from pathlib import Path
from math import gcd
import csv, json, shutil, subprocess, sys, time
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.v4.train_v4 import TARGET
from scripts.v4.benchmark_externo import WABAD_MEXICO, WABAD_AMERICAS
from scripts.v9.eval_utils_v9 import logit_np

BN3_ONNX = ROOT / 'models/birdnet-v3/BirdNET+_V3.0_Global_12K_FP32.onnx'
BN3_LABELS = ROOT / 'models/birdnet-v3/BirdNET+_V3.0_Global_12K_Labels.csv'
PERCH_DIR = ROOT / 'data/sota/perch'
OUT_DIR = ROOT / 'data/sota/birdnet_v3'

SR = 32000
WIN = 96000  # 3.0 s @ 32 kHz


def decode_mono_32k(path: Path) -> np.ndarray:
    try:
        wav, sr = sf.read(str(path), dtype='float32', always_2d=False)
        if wav.ndim == 2:
            wav = wav.mean(axis=1)
        if sr != SR:
            g = gcd(SR, sr)
            wav = resample_poly(wav, SR // g, sr // g).astype('float32')
        return wav
    except Exception:
        ff = shutil.which('ffmpeg') or 'ffmpeg'
        p = subprocess.run([ff, '-nostdin', '-v', 'error', '-i', str(path), '-ac', '1', '-ar', str(SR), '-f', 'f32le', 'pipe:1'],
                           stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
        return np.frombuffer(p.stdout, dtype='<f4').copy()


def load_bn3_indices():
    with open(BN3_LABELS, encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    n_cls = len(rows)
    ebird_to_ix = {}
    for i, r in enumerate(rows):
        eb = (r.get('ebird_code') or '').strip().lower()
        if eb and eb not in ebird_to_ix:
            ebird_to_ix[eb] = int(r.get('ix', i))
    idx16 = np.array([ebird_to_ix[c] for c in TARGET], dtype=np.int64)
    assert len(idx16) == 16

    groups = np.array([(r.get('taxon_group') or '').strip() for r in rows])
    other_bird_mask = (groups == 'Aves')
    other_bird_mask[idx16] = False
    insect_amphib_mask = np.isin(groups, ['Insecta', 'Amphibia'])
    non_animal_mask = np.isin(groups, ['Anthropogenic', 'Geophony', 'Music'])
    print(f'BirdNET+ V3.0 masks: 16 target | {other_bird_mask.sum()} other birds | {insect_amphib_mask.sum()} insects/amphibians | {non_animal_mask.sum()} non-animal', flush=True)
    return idx16, other_bird_mask, insect_amphib_mask, non_animal_mask


def resolve_audio(group: str, key: str) -> Path | None:
    dataset, stem = key.split('__', 1)
    if group in ('wabad_train', 'ext_wabad'):
        p = ROOT / 'data/campo-externo/audio/wabad' / dataset / f'{stem}.wav'
        return p if p.exists() else None
    if group == 'ext_pow':
        base = ROOT / 'data/campo-externo/audio/powdermill'
        for sub in (base, base / 'POW', base / dataset):
            for ext in ('.wav', '.flac', '.ogg', '.mp3'):
                p = sub / f'{stem}{ext}'
                if p.exists():
                    return p
        return None
    if group == 'dec10':
        folder = ROOT / 'data/campo' / dataset
        for ext in ('.flac', '.wav', '.ogg', '.mp3'):
            hits = list(folder.rglob(f'{stem}{ext}'))
            if hits:
                return hits[0]
        return None
    return None


def main():
    t0 = time.time()
    idx16, other_bird_mask, insect_amphib_mask, non_animal_mask = load_bn3_indices()

    ort.preload_dlls(cuda=True, cudnn=True)
    sess = ort.InferenceSession(str(BN3_ONNX), providers=['CUDAExecutionProvider', 'CPUExecutionProvider'])
    inp_name = sess.get_inputs()[0].name
    outs_meta = sess.get_outputs()
    pred_name = max(outs_meta, key=lambda o: o.shape[-1] if isinstance(o.shape[-1], int) else 0).name
    emb_name = min(outs_meta, key=lambda o: o.shape[-1] if isinstance(o.shape[-1], int) else 999999).name
    print(f'BirdNET+ V3.0 GPU ready: providers={sess.get_providers()} | pred={pred_name} | emb={emb_name}', flush=True)

    groups = ['wabad_train', 'ext_wabad', 'ext_pow', 'dec10']
    total_done = 0
    for grp in groups:
        src_dir = PERCH_DIR / grp
        dst_dir = OUT_DIR / grp
        dst_dir.mkdir(parents=True, exist_ok=True)
        npzs = sorted(src_dir.glob('*.npz'))
        tg = time.time()
        skipped = missing = processed = 0
        for fi, p_npz in enumerate(npzs):
            out_p = dst_dir / p_npz.name
            if out_p.exists():
                skipped += 1
                continue
            aud = resolve_audio(grp, p_npz.stem)
            if aud is None:
                missing += 1
                continue
            pd = np.load(p_npz)
            starts = pd['start'].astype('float32')
            ends = pd['end'].astype('float32')
            silent = pd['silent'].astype(bool)
            T = len(starts)

            wav = decode_mono_32k(aud)
            n = len(wav)
            embs = np.zeros((T, 1280), dtype='float16')
            logits16 = np.full((T, 16), -12.0, dtype='float32')
            max_other_bird = np.full((T,), -12.0, dtype='float32')
            max_insect_amphib = np.full((T,), -12.0, dtype='float32')
            max_non_animal = np.full((T,), -12.0, dtype='float32')

            act = np.flatnonzero(~silent)
            for b0 in range(0, len(act), 64):
                sel = act[b0:b0 + 64]
                batch = np.zeros((len(sel), WIN), dtype='float32')
                for k, i in enumerate(sel):
                    a = int(round(float(starts[i]) * SR))
                    b = a + WIN
                    sa, sb = max(0, a), min(n, b)
                    if sb > sa:
                        batch[k, sa - a:sa - a + (sb - sa)] = wav[sa:sb]
                pred_b, emb_b = sess.run([pred_name, emb_name], {inp_name: batch})
                embs[sel] = emb_b.astype('float16')
                logits16[sel] = logit_np(pred_b[:, idx16], eps=1e-6).astype('float32')
                max_other_bird[sel] = logit_np(pred_b[:, other_bird_mask].max(axis=1), eps=1e-6).astype('float32')
                max_insect_amphib[sel] = logit_np(pred_b[:, insect_amphib_mask].max(axis=1), eps=1e-6).astype('float32')
                max_non_animal[sel] = logit_np(pred_b[:, non_animal_mask].max(axis=1), eps=1e-6).astype('float32')

            np.savez_compressed(
                out_p,
                embeddings=embs,
                logits16=logits16,
                max_other_bird=max_other_bird,
                max_insect_amphib=max_insect_amphib,
                max_non_animal=max_non_animal,
                start=starts,
                end=ends,
                silent=silent,
            )
            processed += 1
            total_done += 1
            if processed % 100 == 0 or (fi + 1) == len(npzs):
                print(f'  [{grp}] {fi+1}/{len(npzs)} (new={processed}, skip={skipped}, miss={missing}) in {time.time()-tg:.1f}s', flush=True)
        print(f'Done {grp}: new={processed}, skip={skipped}, miss={missing} ({time.time()-tg:.1f}s)', flush=True)

    print(f'\nAll BirdNET+ V3.0 extractions finished: {total_done} new files in {time.time()-t0:.1f}s', flush=True)


if __name__ == '__main__':
    main()
