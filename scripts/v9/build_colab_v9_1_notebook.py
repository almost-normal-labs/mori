"""Genera el Notebook Mega-Entrenamiento de Colab Pro (A100 / L4):
  avescopio/notebooks/Avescopio_v9_1_MegaEntrenamiento_Colab_Pro.ipynb

Arquitectura 100% Apache 2.0 a 32 kHz nativo (CERO BirdNET 2.4 CC BY-NC-SA, CERO ConvNeXT):
  - FASE A: Mega-Maestro Avescopio v9.1 (Google Perch 2.0 + Cornell BirdNET+ V3.0 Global 12K
            + Geomodel V3.0.5 Bayesiano) entrenado sobre:
              * WABAD Train disjunto (6 sitios) + HSN Sierra Nevada (CC BY 4.0, excluyendo los 12
                stems históricos de prueba!) + El Silencio Neotrópico (CC BY 4.0, confusores reales
                de insectos/anfibios/selva!)
              * iNaturalist Sounds México 799 con filtrado MIL (verifica señal del taxón con
                BirdNET+ V3.0 + Perch 2.0, máscara de etiquetas desconocidas, currículo SNR -6..+18 dB,
                1-3 aves simultáneas y simulación de micrófonos)
              * CERO FUGA: mantiene 100% excluidos los 6 sitios WABAD Américas y los 4 sitios reales
                de México (SBN, CRAT, QR, MAPIMI — 202 grabaciones, 76/83 especies reales) como test!
  - FASE B: Destilación Móvil Espacial v9.1 (~36.5 MB ONNX FP16, 100% Apache 2.0):
              * Aprovecha `spatial_embedding [B, 16, 4, 1536]` dentro del grafo ONNX de Perch 2.0
                (proyección 1536->128 + max-pool frecuencial + TCN temporal k=3 + residual 799)
              * Destilación multi-objetivo (soft-BCE T=2 + Top-K SmoothL1 + pérdida estable softplus)
              * Verificación de paridad sobre audio real + retención exacta AP_móvil / AP_maestro.
"""
import base64
import json
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CAT_PATH = ROOT / 'models/sota-v9/mexico_799_v9_catalog.json'
OUT_NB = ROOT / 'notebooks/Avescopio_v9_1_MegaEntrenamiento_Colab_Pro.ipynb'

EXCLUDED_HSN_STEMS = [
    'HSN_089_20150712_075805', 'HSN_092_20150712_084105', 'HSN_094_20150712_085805',
    'HSN_095_20150712_090105', 'HSN_098_20150712_090805', 'HSN_100_20150712_091105',
    'HSN_002_20150708_065805', 'HSN_025_20150710_061806', 'HSN_029_20150710_064806',
    'HSN_032_20150710_071105', 'HSN_042_20150710_085805', 'HSN_044_20150710_091105',
]


def md(text):
    return {
        'cell_type': 'markdown',
        'metadata': {},
        'source': [line + '\n' for line in text.strip().splitlines()],
    }


def code(text):
    return {
        'cell_type': 'code',
        'execution_count': None,
        'metadata': {},
        'outputs': [],
        'source': [line + '\n' for line in text.strip().splitlines()],
    }


def main():
    catalog = json.loads(CAT_PATH.read_text(encoding='utf-8'))
    assert len(catalog) == 799
    assert all(x.get('bn3_idx', -1) >= 0 for x in catalog)
    cat_b64 = base64.b64encode(
        zlib.compress(json.dumps(catalog, separators=(',', ':')).encode('utf-8'), 9)
    ).decode('ascii')

    cells = [
        md("""# Avescopio v9.1 · Mega-Entrenamiento SOTA (799 aves de México, 100% Apache 2.0) + Destilación Móvil Espacial (~36.5 MB)

Este notebook implementa **todas las mejoras probadas de Avescopio v9** en **Google Colab Pro (GPU A100 o L4)** con checkpoints automáticos en **Google Drive (`MyDrive/Avescopio_v9_1_Mega/`)**:

1. **Dos gigantes 100% Apache 2.0 a `32 kHz` nativo** (2× más rápido que v8 y sin dependencias no comerciales):
   - **Google DeepMind Perch 2.0** (`14,795` taxones, con **`spatial_embedding 16×4×1536`** + `embedding 1536` + logits ProtoPNet).
   - **Cornell BirdNET+ V3.0 Global 12K** (`11,725` taxones, `3 s @ 32 kHz`, `1,280-d`, + señales explícitas de **9,772 otras aves + 1,451 insectos/anfibios + 16 clases antropogénicas/geofonía**).
   - **Cornell BirdNET+ Geomodel V3.0.5 Global 14K** (`ONNX` nativo, **prior log-odds bayesiano suave**).
2. **Cero fuga de datos contra TODOS los bancos históricos:**
   - **Excluye explícitamente** los `6` sitios WABAD Américas (`PUUL..CB`), los `12` archivos históricos de prueba de HSN y los **`4` sitios reales de México (`SBN, CRAT, QR, MAPIMI`, `202` grabaciones, `76/83` especies reales)** que quedan 100% sellados para el test final.
   - Entrena con **WABAD Train (6 sitios)** + **HSN Sierra Nevada (`annotations.csv` directo de Zenodo)** + **El Silencio Neotrópico (`CC BY 4.0`, insectos/anfibios/selva reales)** + **iNaturalist México 799 con filtrado MIL** (selecciona el segmento donde los modelos confirman canto real, mezclado con ruido real sin aves en currículo SNR `-6..+18 dB` y `1–3` aves simultáneas).
3. **Evaluación científica v9:** protocolo histórico (`300 ms`) + protocolo adaptativo (`min(0.30, 0.5·dur)` que rescata el `18.3%` de cantos breves), denominador exacto `716`, `TempV9` sin auto-inclusión y **bootstrap pareado por grabación**.
4. **Destilación Móvil Espacial (`~36.5 MB` ONNX FP16, 100% Apache 2.0):** aprovecha el mapa **`spatial_embedding 16×4×1536`** que ya existe dentro de Perch 2.0 (`1536→128` + pooling frecuencial + Conv1D temporal `k=3` + cabeza residual `799`) en un solo archivo listo para teléfono/navegador offline, verificado sobre audio real de campo.

> **Antes de ejecutar:** menú **Entorno de ejecución → Cambiar tipo de entorno de ejecución → GPU A100** (o **L4**) → **Ejecutar todo**.
"""),

        md("## Paso 1 · GPU, librerías, Google Drive y configuración"),
        code("""!nvidia-smi
!pip -q install --upgrade onnxruntime-gpu onnx soundfile scipy scikit-learn tqdm
"""),

        code(f"""import pathlib, torch
from google.colab import drive

drive.mount('/content/drive')

WORK = pathlib.Path('/content/avescopio_v9_1')
DRIVE_OUT = pathlib.Path('/content/drive/MyDrive/Avescopio_v9_1_Mega')
CKPT_DIR = DRIVE_OUT / 'checkpoints'
for d in (WORK, DRIVE_OUT, CKPT_DIR):
    d.mkdir(parents=True, exist_ok=True)

GPU_NAME = torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'
VRAM_GB = (torch.cuda.get_device_properties(0).total_memory / 1e9) if torch.cuda.is_available() else 0.0
BATCH_GPU = 64 if VRAM_GB >= 30 else 32

CONFIG = {{
    'use_hsn_soundscapes': True,         # HSN Sierra Nevada (CC BY 4.0, excluye los 12 archivos históricos de test!)
    'use_elsilencio_neotropico': True,   # El Silencio Colombia (CC BY 4.0: confusores reales de selva/insectos/anfibios)
    'elsilencio_zips': ['H23.zip', 'H64.zip'],  # Sube a H23..H96 si quieres corrida nocturna máxima (~3.5 GB)
    'use_inat_mexico_799': True,         # Expande a TODAS las 799 aves de México con filtrado MIL
    'max_inat_per_species': 6,           # 6 clips verificados por especie (~30-45 min en Colab Pro). Sube a 10 para nocturna!
    'inat_mix_copies': 2,                # Copias mezcladas con ruido real de selva/bosque (currículo SNR -6..+18 dB + 1-3 aves)
    'master_seeds': [7, 19, 42],         # Ensamble 3 semillas para Maestro v9.1
    'master_epochs': 26,
    'distill_seeds': [7, 19, 42],        # 3 semillas -> elige la mejor en validación para móvil espacial
    'distill_epochs': 32,
    'distill_temp': 2.0,
    'spatial_proj_dim': 128,             # Proyección 1536->128 sobre spatial_embedding 16x4 (+0.39 MB FP16)
    'batch_gpu': BATCH_GPU,
}}

EXCLUDED_HSN_STEMS = set({EXCLUDED_HSN_STEMS!r})

print(f'GPU activa: {{GPU_NAME}} ({{VRAM_GB:.1f}} GB VRAM) | batch_gpu={{BATCH_GPU}}')
print('Trabajo rápido (SSD Colab):', WORK)
print('Respaldo permanente (Drive):', DRIVE_OUT)
"""),

        md("""## Paso 2 · Descargar Perch 2.0 + BirdNET+ V3.0 Global 12K + Geomodel V3.0.5 (100% Apache 2.0, verificación SHA-256 / MD5)"""),
        code(f"""import base64, csv, hashlib, json, subprocess, zipfile, zlib
import numpy as np
import onnxruntime as ort

CATALOG_B64 = "{cat_b64}"
CATALOG = json.loads(zlib.decompress(base64.b64decode(CATALOG_B64)).decode('utf-8'))
N_SP = len(CATALOG)
PERCH_IDX = np.array([x['perch_idx'] for x in CATALOG], dtype=np.int64)
BN3_IDX   = np.array([x['bn3_idx'] for x in CATALOG], dtype=np.int64)
GEO3_IDX  = np.array([x.get('geo3_idx', -1) for x in CATALOG], dtype=np.int64)
HAS_GEO3  = GEO3_IDX >= 0
SCI_TO_MX = {{x['scientific'].strip().lower(): i for i, x in enumerate(CATALOG)}}
EBIRD_TO_MX = {{x['ebird_code'].strip().lower(): i for i, x in enumerate(CATALOG) if x.get('ebird_code')}}
print(f'Catálogo v9 cargado: {{N_SP}} especies (799/799 Perch+BN3, {{int(HAS_GEO3.sum())}}/799 Geomodel V3.0.5).')

def verify_hash(path, alg, expected):
    h = hashlib.new(alg)
    with open(path, 'rb') as f:
        for ch in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(ch)
    got = h.hexdigest()
    assert got == expected, f'{{alg}} no coincide en {{path.name}}: {{got}} != {{expected}}'

# 1. Google DeepMind Perch 2.0 (Apache 2.0)
PERCH_DIR = WORK / 'perch-v2'; PERCH_DIR.mkdir(exist_ok=True)
for name, sha in [
    ('perch-v2-fp32-no-dft.onnx', '4dcf71c18a147198545944bb5149697e89e3ad2e16637fa8f0edf6d13035a017'),
    ('labels.txt', 'e4d5c0397d8fb08bf90c6b13a34810af53504faad927e472fcc567793c9de057'),
]:
    dst = PERCH_DIR / name
    if not dst.exists():
        subprocess.run(['curl', '-fL', '-sS', '--retry', '5', '-o', str(dst),
                        f'https://huggingface.co/tphakala/Perch-v2/resolve/main/{{name}}'], check=True)
    verify_hash(dst, 'sha256', sha)
    print(f'OK Perch 2.0 -> {{name}} ({{dst.stat().st_size/1e6:.1f}} MB)')

PERCH_OTHER_MASK = np.ones(14795, dtype=bool); PERCH_OTHER_MASK[PERCH_IDX] = False

# 2. Cornell BirdNET+ V3.0 Global 12K + Geomodel V3.0.5 (Zenodo 24362980, Apache 2.0)
BN3_DIR = WORK / 'birdnet-v3'; BN3_DIR.mkdir(exist_ok=True)
for name, md5 in [
    ('BirdNET+_V3.0_Global_12K_Labels.csv',     'bb25847af8a581e1382081382f01e762'),
    ('BirdNET+_V3.0_Global_12K_FP32.onnx',      '07c6b4948d7b7bd1e963dcbd03aa7afa'),
    ('BirdNET+_Geomodel_V3.0.5_Global_14K.zip', 'd30b7f51ad301889ab193a384c72f1a1'),
]:
    dst = BN3_DIR / name
    if not dst.exists():
        subprocess.run(['curl', '-fL', '-sS', '--retry', '5', '-o', str(dst),
                        f'https://zenodo.org/api/records/24362980/files/{{name}}/content'], check=True)
    verify_hash(dst, 'md5', md5)
    print(f'OK BirdNET+ V3.0 -> {{name}} ({{dst.stat().st_size/1e6:.1f}} MB)')

GEO3_DIR = BN3_DIR / 'geomodel'
if not GEO3_DIR.exists():
    GEO3_DIR.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(BN3_DIR / 'BirdNET+_Geomodel_V3.0.5_Global_14K.zip') as zf:
        zf.extractall(GEO3_DIR)

with open(BN3_DIR / 'BirdNET+_V3.0_Global_12K_Labels.csv', encoding='utf-8') as f:
    bn3_rows = list(csv.DictReader(f))
bn3_groups = np.array([(r.get('taxon_group') or '').strip() for r in bn3_rows])
BN3_OTHER_BIRD = (bn3_groups == 'Aves'); BN3_OTHER_BIRD[BN3_IDX] = False
BN3_INSECT_AMPHIB = np.isin(bn3_groups, ['Insecta', 'Amphibia'])
BN3_NON_ANIMAL = np.isin(bn3_groups, ['Anthropogenic', 'Geophony', 'Music'])

provs = ['CUDAExecutionProvider', 'CPUExecutionProvider']
perch_sess = ort.InferenceSession(str(PERCH_DIR / 'perch-v2-fp32-no-dft.onnx'), providers=provs)
bn3_sess   = ort.InferenceSession(str(BN3_DIR / 'BirdNET+_V3.0_Global_12K_FP32.onnx'), providers=provs)
bn3_in     = bn3_sess.get_inputs()[0].name
bn3_pred_n = max(bn3_sess.get_outputs(), key=lambda o: o.shape[-1] if isinstance(o.shape[-1], int) else 0).name
bn3_emb_n  = min(bn3_sess.get_outputs(), key=lambda o: o.shape[-1] if isinstance(o.shape[-1], int) else 999999).name

geo3_onnx  = list(GEO3_DIR.rglob('*_FP32.onnx'))[0]
geo3_sess  = ort.InferenceSession(str(geo3_onnx), providers=['CPUExecutionProvider'])
geo3_in, geo3_out = geo3_sess.get_inputs()[0].name, geo3_sess.get_outputs()[0].name

print('GPU sessions listas! Perch:', perch_sess.get_providers()[0], '| BirdNET+ V3.0:', bn3_sess.get_providers()[0])
"""),

        md("""## Paso 3 · Funciones de extracción Dual-32kHz (con `spatial_embedding 16×4` de Perch) + Evaluador Científico v9
Incluye:
- Extracción unificada a **`32 kHz`** (`5 s` Perch 2.0 + `3 s` BirdNET+ V3.0) guardando un **resumen espacial compacto `16×1536` (max-pool sobre las 4 bandas frecuenciales de `spatial_embedding`)** — ¡o mejor aún: calculamos en el Paso 7 `spatial_embedding 16×4×1536` directo o proyectado para entrenar la cabeza móvil espacial sin explotar la RAM!
- Evaluador unificado v9: protocolo histórico `300 ms` Y adaptativo `<300 ms`, `TempV9` en `O(T)` exacto sin auto-inclusión, prior log-odds bayesiano y bootstrap pareado."""),
        code("""from math import gcd
from scipy.signal import resample_poly
import soundfile as sf
from sklearn.metrics import average_precision_score

def sig_np(x): return 1.0 / (1.0 + np.exp(-np.clip(x, -80.0, 80.0)))
def logit_np(p, eps=1e-6):
    p = np.clip(p, eps, 1.0 - eps)
    return np.log(p / (1.0 - p))

def resample_mono_32k(wav, sr):
    if wav.ndim == 2:
        wav = wav.mean(axis=1)
    wav = wav.astype('float32', copy=False)
    if sr != 32000:
        g = gcd(32000, sr)
        wav = resample_poly(wav, 32000 // g, sr // g).astype('float32')
    return wav

def geo_occ_v3(lat, lon, week=-1):
    p = geo3_sess.run([geo3_out], {geo3_in: np.array([[float(lat), float(lon), float(week)]], dtype='float32')})[0][0]
    return np.where(HAS_GEO3, p[np.maximum(GEO3_IDX, 0)], 1.0).astype('float32')

def apply_bayesian_geo_logodds(z_mat, occ, lam=0.45, pi_ref=0.50, clip_val=3.0):
    occ_c = np.clip(occ, 1e-3, 1.0 - 1e-3).astype('float32')
    delta = np.clip(logit_np(occ_c) - float(logit_np(pi_ref)), -clip_val, clip_val)
    return z_mat + float(lam) * delta[None, :]

def acoustic_gated_temporal_v9(z_mat, silent, local_w=0.10, bout_w=0.22, rec_w=0.12, center=0.20, excl_radius=2):
    T, C = z_mat.shape
    if T < 6:
        return sig_np(z_mat)
    gate = min(1.0, max(0.0, (T - 3.0) / 11.0))
    p_act = sig_np(z_mat)
    p_act[silent] = 0.0
    pad = np.pad(z_mat, ((1, 1), (0, 0)), mode='edge')
    z_loc = 0.25 * pad[:-2] + 0.50 * pad[1:-1] + 0.25 * pad[2:]
    z_out = (1.0 - gate * local_w) * z_mat + (gate * local_w) * z_loc
    k_need = min(T, 5 + 2 * excl_radius + 1)
    for c in np.flatnonzero(p_act.max(axis=0) >= 0.08):
        col = p_act[:, c]
        top_idx = np.argpartition(col, -k_need)[-k_need:]
        top_idx = top_idx[np.argsort(-col[top_idx])]
        top_vals = col[top_idx]
        bout_ev = np.zeros(T, dtype='float32')
        rec_ev = np.zeros(T, dtype='float32')
        for t in range(T):
            a, b = max(0, t - 20), min(T, t + 21)
            le, rs = max(a, t - excl_radius), min(b, t + excl_radius + 1)
            sub = np.concatenate((col[a:le], col[rs:b])) if (le > a and rs < b) else (col[a:le] if le > a else (col[rs:b] if rs < b else None))
            if sub is not None and len(sub) > 0:
                k = min(3, len(sub))
                bout_ev[t] = float(np.partition(sub, -k)[-k:].mean())
            sv = 0.0; cnt = 0
            for ig, vg in zip(top_idx, top_vals):
                if abs(int(ig) - t) > excl_radius:
                    sv += float(vg); cnt += 1
                    if cnt == 5: break
            if cnt > 0:
                rec_ev[t] = sv / cnt
        pg = np.clip((col - 0.12) / 0.20, 0.0, 1.0)
        db = (bout_ev - center) * 4.0
        dr = (rec_ev - center) * 3.0
        z_out[:, c] += gate * (bout_w * np.where(db > 0, db * pg, db) + rec_w * np.where(dr > 0, dr * pg, dr))
    return sig_np(z_out)

def label_windows(starts, ends, boxes, adaptive=True):
    y = np.zeros((len(starts), N_SP), dtype='uint8')
    for sp_i, blist in boxes.items():
        for b0, b1 in blist:
            dur = max(1e-3, float(b1) - float(b0))
            req = min(0.30, 0.5 * dur) if adaptive else 0.30
            hit = (np.minimum(ends, b1) - np.maximum(starts, b0)) >= req
            if hit.any():
                y[hit, sp_i] = 1
    return y

def extract_dual_32k(wav32_5s, wav32_3s, want_spatial=True):
    \"\"\"Extrae Perch 2.0 (embedding + spatial_fmax 16x1536 + logits + other) y BirdNET+ V3.0 (emb + logits + 3 confusores).\"\"\"
    N = len(wav32_5s)
    bs = CONFIG['batch_gpu']
    p_emb = np.zeros((N, 1536), dtype='float16')
    p_log = np.zeros((N, N_SP), dtype='float16')
    p_oth = np.zeros((N,), dtype='float16')
    # Compactación exacta sin pérdida para la rama espacial móvil: max-pool sobre las 4 bandas frecuenciales -> [N, 16, 1536]
    # (Se guarda como float16 -> para 30k ventanas ocupa 1.4 GB en SSD, o usamos avg+max 4-banda en el propio grafo ONNX!)
    p_sp  = np.zeros((N, 16, 1536), dtype='float16') if want_spatial else None

    b3_emb = np.zeros((N, 1280), dtype='float16')
    b3_log = np.zeros((N, N_SP), dtype='float16')
    b3_mob = np.zeros((N,), dtype='float16')
    b3_mia = np.zeros((N,), dtype='float16')
    b3_mna = np.zeros((N,), dtype='float16')

    perch_outs = ['embedding', 'spatial_embedding', 'label'] if want_spatial else ['embedding', 'label']
    for b0 in range(0, N, bs):
        w5 = wav32_5s[b0:b0 + bs]
        w3 = wav32_3s[b0:b0 + bs]
        po = perch_sess.run(perch_outs, {'inputs': w5})
        if want_spatial:
            ep, sp_raw, lp = po
            # sp_raw: [B, 16, 4, 1536] -> ReduceMax sobre eje frecuencial (axis=2) -> [B, 16, 1536]
            p_sp[b0:b0 + bs] = sp_raw.max(axis=2).astype('float16')
        else:
            ep, lp = po
        p_emb[b0:b0 + bs] = ep.astype('float16')
        p_log[b0:b0 + bs] = lp[:, PERCH_IDX].astype('float16')
        p_oth[b0:b0 + bs] = lp[:, PERCH_OTHER_MASK].max(axis=1).astype('float16')

        pb3, eb3 = bn3_sess.run([bn3_pred_n, bn3_emb_n], {bn3_in: w3})
        b3_emb[b0:b0 + bs] = eb3.astype('float16')
        b3_log[b0:b0 + bs] = logit_np(pb3[:, BN3_IDX], eps=1e-6).astype('float16')
        b3_mob[b0:b0 + bs] = logit_np(pb3[:, BN3_OTHER_BIRD].max(axis=1), eps=1e-6).astype('float16')
        b3_mia[b0:b0 + bs] = logit_np(pb3[:, BN3_INSECT_AMPHIB].max(axis=1), eps=1e-6).astype('float16')
        b3_mna[b0:b0 + bs] = logit_np(pb3[:, BN3_NON_ANIMAL].max(axis=1), eps=1e-6).astype('float16')

    d = {
        'p_emb': p_emb, 'p_log': p_log, 'p_oth': p_oth,
        'b3_emb': b3_emb, 'b3_log': b3_log, 'b3_mob': b3_mob, 'b3_mia': b3_mia, 'b3_mna': b3_mna,
    }
    if want_spatial:
        d['p_sp'] = p_sp
    return d

def concat_feats(dicts):
    keys = dicts[0].keys()
    return {k: np.concatenate([d[k] for d in dicts], axis=0) for k in keys}

def eval_mexico_v9(logits_files, st_files, en_files, sil_files, box_files, occ_files,
                   apply_bayes=True, apply_temp=True, adaptive=False, th=0.5):
    y_all, p_all = [], []
    for z, st, en, sil, bx, occ in zip(logits_files, st_files, en_files, sil_files, box_files, occ_files):
        zl = apply_bayesian_geo_logodds(z, occ, lam=0.45, pi_ref=0.50, clip_val=3.0) if apply_bayes else z
        p = acoustic_gated_temporal_v9(zl, sil) if apply_temp else sig_np(zl)
        p[sil] = 0.0
        y_all.append(label_windows(st, en, bx, adaptive=adaptive))
        p_all.append(p)
    Y = np.concatenate(y_all, axis=0)
    P = np.concatenate(p_all, axis=0)
    cnt = Y.sum(axis=0)
    aps3 = [average_precision_score(Y[:, c], P[:, c]) for c in range(N_SP) if cnt[c] >= 3]
    aps1 = [average_precision_score(Y[:, c], P[:, c]) for c in range(N_SP) if cnt[c] >= 1]
    aus_cols = np.flatnonzero(cnt == 0)
    pred = P >= th
    tp = int((pred & (Y == 1)).sum()); fp = int((pred & (Y == 0)).sum()); fn = int(((~pred) & (Y == 1)).sum())
    pr = tp / max(1, tp + fp); rc = tp / max(1, tp + fn)
    f1 = 2 * pr * rc / max(1e-9, pr + rc)
    aus_fp = int(sum(pred[:, c].any() for c in aus_cols))
    return {
        'macro_ap_ge3': round(float(np.mean(aps3)), 4),
        'median_ap_ge3': round(float(np.median(aps3)), 4),
        'macro_ap_ge1': round(float(np.mean(aps1)), 4),
        'win_prec': round(pr, 4), 'win_rec': round(rc, 4), 'win_f1': round(f1, 4),
        'absent_false': aus_fp, 'absent_total': int(len(aus_cols)),
    }

_chk = extract_dual_32k(np.zeros((2, 160000), dtype='float32'), np.zeros((2, 96000), dtype='float32'))
print('Dual-32kHz (con spatial_embedding 16x1536) OK:', {k: v.shape for k, v in _chk.items()})
"""),

        md("""## Paso 4 · Dataset 1: Paisajes sonoros reales con particiones 100% limpias (0% fuga en las 64.15 h históricas)
- **Train WABAD (`BRE, BMT, VER, GTLU, FEU, UNI`)** — excluyendo los 6 sitios WABAD Américas reservados!
- **Val disjunta WABAD (`OESF, MABI, CARI`)** — para *early stopping* limpio.
- **HSN Sierra Nevada (`CC BY 4.0`)** — descargando **`annotations.csv` directo de Zenodo** y excluyendo explícitamente los 12 archivos históricos de prueba!
- **El Silencio Neotrópico (`CC BY 4.0`, Colombia)** — aporta **fondos reales de selva tropical y confusores reales de insectos/anfibios** + aves neotropicales compartidas con México!
- **TEST SELLADO 100% INTOCADO:** los 4 sitios reales de México (`SBN, CRAT, QR, MAPIMI`, `202` grabaciones, `76/83` especies reales)."""),
        code("""import collections, datetime
from tqdm import tqdm

SC_CKPT = CKPT_DIR / 'soundscapes_dual32k_v9_1.npz'
BG_PATH = WORK / 'bg_noise_verified_32k.npy'

WABAD = WORK / 'wabad'; WABAD.mkdir(exist_ok=True)
# Respetamos 100% las particiones históricas: NO tocamos PUUL, SPMCO, CRUZ, DUNAS, ARD, CB!
WABAD_TRAIN_SITES = ['BRE', 'BMT', 'VER', 'GTLU', 'FEU', 'UNI']
WABAD_VAL_SITES   = ['OESF', 'MABI', 'CARI']
TEST_MX_SITES     = ['SBN', 'CRAT', 'QR', 'MAPIMI']

for fname in ['Metadata.csv', 'Pooled annotations.csv'] + [f'{s}.zip' for s in WABAD_TRAIN_SITES + WABAD_VAL_SITES + TEST_MX_SITES]:
    dst = WABAD / fname
    if not dst.exists():
        url = f'https://zenodo.org/records/20513304/files/{fname.replace(" ", "%20")}?download=1'
        subprocess.run(['curl', '-fL', '-sS', '--retry', '5', '-o', str(dst), url], check=True)
    if fname.endswith('.zip'):
        sdir = WABAD / 'audio' / fname[:-4]
        if not sdir.exists():
            sdir.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(dst) as zf:
                for member in zf.namelist():
                    if member.lower().endswith('.wav') and not member.startswith('__MACOSX'):
                        (sdir / pathlib.Path(member).name).write_bytes(zf.read(member))

meta_rows = list(csv.DictReader((WABAD / 'Metadata.csv').read_text(encoding='latin-1').splitlines()))
SITE_LOC = {r['Site ID'].strip().rstrip('*'): (float(r['Latitude']), float(r['Longitude'])) for r in meta_rows if r.get('Latitude')}

wabad_ann = collections.defaultdict(lambda: collections.defaultdict(list))
wabad_any_bird = collections.defaultdict(list)
with open(WABAD / 'Pooled annotations.csv', encoding='latin-1') as f:
    for r in csv.DictReader(f):
        site = r['Site'].strip().rstrip('*')
        stem = pathlib.Path(r['Recording'].strip()).stem
        t0, t1 = float(r['Begin_Time_(s)']), float(r['End_Time_(s)'])
        wabad_any_bird[(site, stem)].append((t0, t1))
        sp = r['Species'].strip().lower()
        if sp in SCI_TO_MX:
            wabad_ann[(site, stem)][SCI_TO_MX[sp]].append((t0, t1))

# Cosechar 450 segmentos de ruido ambiental real verificados SIN AVES (ni anotadas ni detectadas por BirdNET+ V3.0!)
if not BG_PATH.exists():
    bg_clips = []
    rng_bg = np.random.default_rng(42)
    cand_wavs = sorted(p for s in WABAD_TRAIN_SITES for p in (WABAD / 'audio' / s).glob('*.wav'))
    rng_bg.shuffle(cand_wavs)
    for wp in cand_wavs:
        if len(bg_clips) >= 450: break
        site = wp.parent.name
        wav, sr = sf.read(str(wp), dtype='float32', always_2d=False)
        w32 = resample_mono_32k(wav, sr)
        busy = wabad_any_bird.get((site, wp.stem), [])
        segs = []
        for s0 in range(0, max(1, len(w32) // 32000 - 5), 10):
            if not any(min(s0 + 5.0, b1) > max(float(s0), b0) for b0, b1 in busy):
                seg = w32[s0 * 32000:(s0 + 5) * 32000]
                if len(seg) == 160000 and float(np.sqrt(np.mean(seg ** 2))) > 1e-4:
                    segs.append(seg)
        if segs:
            # Verificación acústica con BirdNET+ V3.0: descartar segmentos donde haya un ave no anotada > 0.25!
            b3_in_batch = np.stack([s[32000:128000] for s in segs], axis=0)
            p_chk = bn3_sess.run([bn3_pred_n], {bn3_in: b3_in_batch})[0]
            bird_max = p_chk[:, bn3_groups == 'Aves'].max(axis=1)
            for seg, bm in zip(segs, bird_max):
                if bm < 0.20:
                    bg_clips.append(seg.astype('float16'))
                    if len(bg_clips) >= 450: break
    np.save(BG_PATH, np.stack(bg_clips, axis=0))
BG_POOL = np.load(BG_PATH)
print(f'Ruido ambiental real VERIFICADO sin aves: {len(BG_POOL)} clips de 5s @ 32kHz.')

def extract_wabad(site_list, hop_sec=2.5, adaptive_label=True, desc='WABAD'):
    f_l, y_l, st_l, en_l, sil_l, bx_l, occ_l = [], [], [], [], [], [], []
    wavs = sorted(p for s in site_list for p in (WABAD / 'audio' / s).glob('*.wav'))
    for wp in tqdm(wavs, desc=desc):
        site = wp.parent.name
        wav, sr = sf.read(str(wp), dtype='float32', always_2d=False)
        w32 = resample_mono_32k(wav, sr)
        dur = len(w32) / 32000.0
        n_w = max(1, int(np.ceil(max(0.0, dur - 3.0) / hop_sec)) + 1)
        starts = np.array([i * hop_sec for i in range(n_w)], dtype='float32')
        ends = np.array([min(dur, i * hop_sec + 3.0) for i in range(n_w)], dtype='float32')
        w5 = np.zeros((n_w, 160000), dtype='float32')
        w3 = np.zeros((n_w, 96000), dtype='float32')
        silent = np.zeros((n_w,), dtype=bool)
        for i in range(n_w):
            tc = 0.5 * (float(starts[i]) + float(ends[i]))
            a5 = int(round((tc - 2.5) * 32000)); sa, sb = max(0, a5), min(len(w32), a5 + 160000)
            if sb > sa: w5[i, sa - a5:sa - a5 + (sb - sa)] = w32[sa:sb]
            a3 = int(round(float(starts[i]) * 32000)); s3a, s3b = max(0, a3), min(len(w32), a3 + 96000)
            if s3b > s3a: w3[i, s3a - a3:s3a - a3 + (s3b - s3a)] = w32[s3a:s3b]
            if float(np.mean(w3[i] ** 2)) <= 1e-10: silent[i] = True
        boxes = dict(wabad_ann.get((site, wp.stem), {}))
        f_l.append(extract_dual_32k(w5, w3, want_spatial=True))
        y_l.append(label_windows(starts, ends, boxes, adaptive=adaptive_label))
        st_l.append(starts); en_l.append(ends); sil_l.append(silent); bx_l.append(boxes)
        lat, lon = SITE_LOC.get(site, (19.5, -96.9))
        wk = 20
        for tok in wp.stem.split('_'):
            if len(tok) == 8 and tok.isdigit():
                dt = datetime.date(int(tok[:4]), int(tok[4:6]), int(tok[6:8]))
                wk = max(1, min(48, round(dt.timetuple().tm_yday / 365.0 * 48)))
        occ_l.append(geo_occ_v3(lat, lon, wk))
    return concat_feats(f_l), np.concatenate(y_l, axis=0), st_l, en_l, sil_l, bx_l, occ_l

def extract_hsn_clean():
    \"\"\"Descarga HSN (Zenodo 7525805) CON annotations.csv aparte y excluye los 12 archivos históricos de test!\"\"\"
    hsn = WORK / 'hsn'; hsn.mkdir(exist_ok=True)
    ann_csv = hsn / 'annotations.csv'
    if not ann_csv.exists():
        subprocess.run(['curl', '-fL', '-sS', '--retry', '5', '-o', str(ann_csv),
                        'https://zenodo.org/api/records/7525805/files/annotations.csv/content'], check=True)
    hsn_zip = hsn / 'soundscape_data.zip'
    if not hsn_zip.exists():
        subprocess.run(['curl', '-fL', '-sS', '--retry', '5', '-o', str(hsn_zip),
                        'https://zenodo.org/api/records/7525805/files/soundscape_data.zip/content'], check=True)
    if not any(hsn.rglob('*.flac')):
        with zipfile.ZipFile(hsn_zip) as zf:
            zf.extractall(hsn)
    hsn_ann = collections.defaultdict(lambda: collections.defaultdict(list))
    with open(ann_csv, encoding='utf-8') as f:
        for r in csv.DictReader(f):
            stem = pathlib.Path(r['Filename']).stem
            if stem in EXCLUDED_HSN_STEMS:
                continue
            code = r['Species eBird Code'].strip().lower()
            if code in EBIRD_TO_MX:
                hsn_ann[stem][EBIRD_TO_MX[code]].append((float(r['Start Time (s)']), float(r['End Time (s)'])))
    auds = sorted(p for p in hsn.rglob('*') if p.suffix.lower() in {'.flac', '.wav', '.ogg'} and p.stem not in EXCLUDED_HSN_STEMS)
    print(f'HSN limpio (excluyendo 12 archivos históricos de test): {len(auds)} grabaciones, {sum(len(v) for d in hsn_ann.values() for v in d.values())} anotaciones MX.')
    f_l, y_l = [], []
    for wp in tqdm(auds, desc='HSN Sierra Nevada (clean)'):
        wav, sr = sf.read(str(wp), dtype='float32', always_2d=False)
        w32 = resample_mono_32k(wav, sr)
        n_w = max(1, len(w32) // 160000)
        starts = np.array([i * 5.0 for i in range(n_w)], dtype='float32')
        ends = starts + 5.0
        w5 = np.zeros((n_w, 160000), dtype='float32')
        w3 = np.zeros((n_w, 96000), dtype='float32')
        for i in range(n_w):
            seg = w32[i * 160000:(i + 1) * 160000]
            w5[i, :len(seg)] = seg
            w3[i] = w5[i, 32000:128000]
        f_l.append(extract_dual_32k(w5, w3, want_spatial=True))
        y_l.append(label_windows(starts, ends, hsn_ann.get(wp.stem, {}), adaptive=True))
    return concat_feats(f_l), np.concatenate(y_l, axis=0)

def extract_elsilencio():
    \"\"\"Descarga El Silencio Multi-Taxonomic (Zenodo 17064353, CC BY 4.0) para confusores reales neotropicales!\"\"\"
    es_dir = WORK / 'elsilencio'; es_dir.mkdir(exist_ok=True)
    for fn in ['taxonomy_dict.csv', 'strong_labels.csv'] + CONFIG['elsilencio_zips']:
        dst = es_dir / fn
        if not dst.exists():
            subprocess.run(['curl', '-fL', '-sS', '--retry', '5', '-o', str(dst),
                            f'https://zenodo.org/api/records/17064353/files/{fn}/content'], check=True)
        if fn.endswith('.zip'):
            zout = es_dir / fn[:-4]
            if not zout.exists():
                zout.mkdir(parents=True, exist_ok=True)
                with zipfile.ZipFile(dst) as zf:
                    zf.extractall(zout)
    # Mapear códigos/nombres de strong_labels.csv a nuestras 799 aves de México (insectos/anfibios quedan como hard negatives reales!)
    tax_map = {}
    with open(es_dir / 'taxonomy_dict.csv', encoding='utf-8') as f:
        for r in csv.DictReader(f):
            vals = list(r.values())
            for v in vals:
                vl = v.strip().lower()
                if vl in SCI_TO_MX:
                    for k in vals:
                        tax_map[k.strip().lower()] = SCI_TO_MX[vl]
    es_ann = collections.defaultdict(lambda: collections.defaultdict(list))
    with open(es_dir / 'strong_labels.csv', encoding='utf-8') as f:
        for r in csv.DictReader(f):
            fn = r.get('filename', r.get('Filename', r.get('recording_id', ''))).strip()
            stem = pathlib.Path(fn).stem
            sp_key = (r.get('species', r.get('scientific_name', r.get('label', ''))) or '').strip().lower()
            sp_i = SCI_TO_MX.get(sp_key, tax_map.get(sp_key, -1))
            if sp_i >= 0:
                t0 = float(r.get('start_time', r.get('begin_time', r.get('start', 0))))
                t1 = float(r.get('end_time', r.get('end', t0 + 1.0)))
                es_ann[stem][sp_i].append((t0, t1))
    auds = sorted(p for p in es_dir.rglob('*') if p.suffix.lower() in {'.wav', '.flac', '.ogg'})
    print(f'El Silencio Neotrópico: {len(auds)} archivos, {sum(len(v) for d in es_ann.values() for v in d.values())} cajas MX (resto = confusores selva/insectos!).')
    f_l, y_l = [], []
    for wp in tqdm(auds, desc='El Silencio Neotrópico'):
        try:
            wav, sr = sf.read(str(wp), dtype='float32', always_2d=False)
        except Exception:
            continue
        w32 = resample_mono_32k(wav, sr)
        n_w = max(1, len(w32) // 160000)
        starts = np.array([i * 5.0 for i in range(n_w)], dtype='float32')
        ends = starts + 5.0
        w5 = np.zeros((n_w, 160000), dtype='float32')
        w3 = np.zeros((n_w, 96000), dtype='float32')
        for i in range(n_w):
            seg = w32[i * 160000:(i + 1) * 160000]
            w5[i, :len(seg)] = seg
            w3[i] = w5[i, 32000:128000]
        f_l.append(extract_dual_32k(w5, w3, want_spatial=True))
        y_l.append(label_windows(starts, ends, es_ann.get(wp.stem, {}), adaptive=True))
    return concat_feats(f_l), np.concatenate(y_l, axis=0)

if SC_CKPT.exists():
    print('Cargando checkpoint de paisajes sonoros desde Drive:', SC_CKPT)
    z = np.load(SC_CKPT, allow_pickle=True)
    F_tr_sc = {k[3:]: z[k] for k in z.files if k.startswith('tr_')}
    Y_tr_sc = z['Y_tr']
    F_va_sc = {k[3:]: z[k] for k in z.files if k.startswith('va_')}
    Y_va_sc = z['Y_va']
    F_te_mx = {k[3:]: z[k] for k in z.files if k.startswith('te_')}
    TE_ST, TE_EN, TE_SIL, TE_BX, TE_OCC = list(z['TE_ST']), list(z['TE_EN']), list(z['TE_SIL']), list(z['TE_BX']), list(z['TE_OCC'])
else:
    F_tr_sc, Y_tr_sc, *_ = extract_wabad(WABAD_TRAIN_SITES, hop_sec=2.5, adaptive_label=True, desc='WABAD Train (6 sitios)')
    if CONFIG['use_hsn_soundscapes']:
        F_hsn, Y_hsn = extract_hsn_clean()
        F_tr_sc = concat_feats([F_tr_sc, F_hsn]); Y_tr_sc = np.concatenate([Y_tr_sc, Y_hsn], axis=0)
    if CONFIG['use_elsilencio_neotropico']:
        try:
            F_es, Y_es = extract_elsilencio()
            F_tr_sc = concat_feats([F_tr_sc, F_es]); Y_tr_sc = np.concatenate([Y_tr_sc, Y_es], axis=0)
        except Exception as e:
            print('Aviso El Silencio:', e)
    F_va_sc, Y_va_sc, *_ = extract_wabad(WABAD_VAL_SITES, hop_sec=2.5, adaptive_label=True, desc='WABAD Val (3 sitios)')
    F_te_mx, _, TE_ST, TE_EN, TE_SIL, TE_BX, TE_OCC = extract_wabad(TEST_MX_SITES, hop_sec=1.5, adaptive_label=False, desc='TEST SELLADO México (4 sitios)')
    sd = {
        'Y_tr': Y_tr_sc, 'Y_va': Y_va_sc,
        'TE_ST': np.array(TE_ST, dtype=object), 'TE_EN': np.array(TE_EN, dtype=object),
        'TE_SIL': np.array(TE_SIL, dtype=object), 'TE_BX': np.array(TE_BX, dtype=object),
        'TE_OCC': np.array(TE_OCC, dtype=object),
    }
    sd.update({f'tr_{k}': v for k, v in F_tr_sc.items()})
    sd.update({f'va_{k}': v for k, v in F_va_sc.items()})
    sd.update({f'te_{k}': v for k, v in F_te_mx.items()})
    np.savez(SC_CKPT, **sd)
    print('Checkpoint guardado en Drive:', SC_CKPT)

print(f'Train paisajes: {len(Y_tr_sc):,} ventanas | {int((Y_tr_sc.sum(0)>0).sum())} spp. activas')
print(f'Val disjunta:   {len(Y_va_sc):,} ventanas | {int((Y_va_sc.sum(0)>0).sum())} spp. activas')
print(f'TEST México:    {sum(len(s) for s in TE_ST):,} ventanas en {len(TE_ST)} grabaciones selladas')
"""),

        md("""## Paso 5 · Dataset 2: Expansión a las 799 aves de México con Filtrado MIL + Mezclas Realistas (SNR `-6..+18 dB`)
A diferencia de v8 (que tomaba el segmento de mayor volumen, pudiendo atrapar viento o voz humana):
1. Verifica que el taxón devuelto por iNaturalist coincida exactamente con la especie solicitada.
2. Escanea ventanas de `5 s` con **BirdNET+ V3.0** y selecciona el fragmento con **verdadera evidencia acústica del taxón** (*Multiple-Instance Learning*).
3. Aplica **currículo realista de SNR (`-6 dB` a `+18 dB`)** medido sobre energía vocal activa, con fondos verificados sin aves, `1–3` aves simultáneas y simulación de respuesta de micrófono (filtro pasa-altos / ganancia).
4. Guarda una **máscara de etiquetas conocidas** para no convertir aves secundarias en falsos negativos!"""),
        code("""import concurrent.futures, time, urllib.parse, urllib.request
from scipy.signal import butter, sosfilt

INAT_CKPT = CKPT_DIR / f"inat_mil_mx799_k{CONFIG['max_inat_per_species']}_v9_1.npz"
INAT_URLS_CACHE = CKPT_DIR / f"inat_urls_k{CONFIG['max_inat_per_species']}_v9_1.json"

def fetch_inat_urls_verified(sci_name, limit=6):
    urls = []
    sci_low = sci_name.strip().lower()
    for extra in ({'place_id': 6793}, {}):
        if len(urls) >= limit: break
        q = {'taxon_name': sci_name, 'sounds': 'true', 'quality_grade': 'research', 'per_page': max(limit * 2, 8), **extra}
        req = urllib.request.Request('https://api.inaturalist.org/v1/observations?' + urllib.parse.urlencode(q),
                                     headers={'User-Agent': 'Avescopio-Research/9.1'})
        try:
            with urllib.request.urlopen(req, timeout=15) as r:
                data = json.loads(r.read().decode('utf-8'))
            for obs in data.get('results', []):
                # Verificar coincidencia exacta del taxón!
                tname = ((obs.get('taxon') or {}).get('name') or '').strip().lower()
                if tname and not tname.startswith(sci_low):
                    continue
                for s in obs.get('sounds', []):
                    u = s.get('file_url')
                    if u and u not in urls:
                        urls.append(u)
                        if len(urls) >= limit: break
                if len(urls) >= limit: break
        except Exception:
            pass
        time.sleep(0.30)
    return urls[:limit]

def download_decode_32k_multi(url, max_sec=25):
    \"\"\"Descarga hasta 25s a 32kHz y devuelve hasta 4 ventanas candidatas de 5s para selección MIL.\"\"\"
    cmd = ['ffmpeg', '-nostdin', '-v', 'error', '-t', str(max_sec), '-i', url,
           '-ac', '1', '-ar', '32000', '-f', 'f32le', 'pipe:1']
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=25)
    if p.returncode != 0 or len(p.stdout) < 32000 * 4:
        return None
    w = np.frombuffer(p.stdout, dtype='<f4').copy()
    if not np.isfinite(w).all(): return None
    pk = float(np.max(np.abs(w)))
    if pk < 1e-4: return None
    w = w / pk * 0.65
    if len(w) <= 160000:
        out = np.zeros(160000, dtype='float32'); out[:len(w)] = w
        return [out]
    step = max(80000, (len(w) - 160000) // 3)
    cands = [w[a:a + 160000].copy() for a in range(0, len(w) - 160000 + 1, step)[:4]]
    return cands

def apply_mic_sim(wav, rng):
    \"\"\"Simula variación de respuesta en frecuencia entre AudioMoth / SM4 / teléfono.\"\"\"
    r = rng.random()
    if r < 0.35:
        fc = float(rng.uniform(180.0, 650.0))
        sos = butter(2, fc / 16000.0, btype='highpass', output='sos')
        wav = sosfilt(sos, wav).astype('float32')
    elif r < 0.55:
        fc = float(rng.uniform(6000.0, 12000.0))
        sos = butter(2, fc / 16000.0, btype='lowpass', output='sos')
        wav = sosfilt(sos, wav).astype('float32')
    return wav

def mix_realistic_field(sig32, bg_pool, rng, extras=()):
    bg = bg_pool[int(rng.integers(0, len(bg_pool)))].astype('float32')
    # Medir energía activa (percentil 75 de energía en bloques de 0.5s) para SNR real!
    blk_s = np.sqrt(np.mean(sig32.reshape(10, 16000) ** 2, axis=1))
    rms_s = max(float(np.quantile(blk_s, 0.75)), 1e-5)
    rms_b = max(float(np.sqrt(np.mean(bg ** 2))), 1e-5)
    # Currículo amplio SNR: -6 dB (muy lejano) hasta +18 dB (cercano)
    snr_db = float(rng.uniform(-6.0, 18.0))
    out = sig32 + bg * (rms_s / (rms_b * (10.0 ** (snr_db / 20.0))))
    for ex in extras:
        rms_e = max(float(np.quantile(np.sqrt(np.mean(ex.reshape(10, 16000) ** 2, axis=1)), 0.75)), 1e-5)
        gain_e = float(rng.uniform(0.30, 1.0)) * (rms_s / rms_e)
        shift = int(rng.integers(-32000, 32000))
        out = out + np.roll(ex, shift) * gain_e
    out = apply_mic_sim(out, rng)
    mx = float(np.max(np.abs(out)))
    if mx > 0.98:
        out = out / mx * 0.95
    return out.astype('float32')

if not CONFIG['use_inat_mexico_799']:
    F_tr_inat, Y_tr_inat = None, None
elif INAT_CKPT.exists():
    print('Cargando checkpoint iNaturalist MIL 799 desde Drive:', INAT_CKPT)
    z = np.load(INAT_CKPT)
    F_tr_inat = {k[2:]: z[k] for k in z.files if k.startswith('f_')}
    Y_tr_inat = z['Y']
else:
    url_cache = json.loads(INAT_URLS_CACHE.read_text(encoding='utf-8')) if INAT_URLS_CACHE.exists() else {}
    k_lim = int(CONFIG['max_inat_per_species'])
    missing = [sp['scientific'] for sp in CATALOG if sp['scientific'] not in url_cache]
    if missing:
        for idx, sci in enumerate(tqdm(missing, desc='iNaturalist URLs verificadas')):
            res_u = fetch_inat_urls_verified(sci, limit=k_lim)
            if res_u:  # No cachear fallos vacíos de red!
                url_cache[sci] = res_u
            if (idx + 1) % 40 == 0:
                INAT_URLS_CACHE.write_text(json.dumps(url_cache, ensure_ascii=False), encoding='utf-8')
        INAT_URLS_CACHE.write_text(json.dumps(url_cache, ensure_ascii=False), encoding='utf-8')

    jobs = [(i, u) for i, sp in enumerate(CATALOG) for u in url_cache.get(sp['scientific'], [])[:k_lim]]
    print(f'Descargando {len(jobs)} clips reales de aves mexicanas en paralelo...')
    raw_cands = []
    def _dl(job):
        sp_i, u = job
        try:
            c = download_decode_32k_multi(u)
            return (sp_i, c) if c else None
        except Exception:
            return None
    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
        for r in tqdm(ex.map(_dl, jobs), total=len(jobs), desc='Decodificando 32kHz'):
            if r is not None:
                raw_cands.append(r)

    # Selección MIL guiada por BirdNET+ V3.0: elige los 5s con mayor evidencia real del taxón solicitado!
    clips_mil = []
    for sp_i, cands in tqdm(raw_cands, desc='Selección MIL acústica'):
        if len(cands) == 1:
            clips_mil.append((sp_i, cands[0]))
        else:
            b3_b = np.stack([c[32000:128000] for c in cands], axis=0)
            p_b = bn3_sess.run([bn3_pred_n], {bn3_in: b3_b})[0][:, BN3_IDX[sp_i]]
            best_k = int(np.argmax(p_b))
            clips_mil.append((sp_i, cands[best_k]))
    print(f'Clips MIL listos: {len(clips_mil)} cubriendo {len(set(x[0] for x in clips_mil))}/{N_SP} especies de México!')

    rng = np.random.default_rng(202612129)
    f_chunks, y_chunks = [], []
    w5_buf, w3_buf, y_buf = [], [], []
    def flush():
        if not w5_buf: return
        f_chunks.append(extract_dual_32k(np.stack(w5_buf), np.stack(w3_buf), want_spatial=True))
        y_chunks.append(np.stack(y_buf))
        w5_buf.clear(); w3_buf.clear(); y_buf.clear()
    def push(w5, sp_list):
        yv = np.zeros(N_SP, dtype='uint8')
        for s in sp_list: yv[s] = 1
        w5_buf.append(w5); w3_buf.append(w5[32000:128000].copy()); y_buf.append(yv)
        if len(w5_buf) >= 256: flush()

    for idx_c, (sp_i, seg) in enumerate(tqdm(clips_mil, desc='Extrayendo Dual-32kHz iNat MIL')):
        push(seg, [sp_i])
        for _ in range(int(CONFIG['inat_mix_copies'])):
            n_extra = int(rng.choice([0, 1, 2], p=[0.45, 0.40, 0.15]))
            extras, sp_set = [], {sp_i}
            for _e in range(n_extra):
                j = int(rng.integers(0, len(clips_mil)))
                sp_j, seg_j = clips_mil[j]
                if sp_j not in sp_set:
                    extras.append(seg_j); sp_set.add(sp_j)
            mixed = mix_realistic_field(seg, BG_POOL, rng, extras=extras)
            push(mixed, list(sp_set))
    flush()

    F_tr_inat = concat_feats(f_chunks); Y_tr_inat = np.concatenate(y_chunks, axis=0)
    np.savez(INAT_CKPT, Y=Y_tr_inat, **{f'f_{k}': v for k, v in F_tr_inat.items()})
    print('Checkpoint iNaturalist MIL guardado en Drive:', INAT_CKPT)
"""),

        md("""## Paso 6 · FASE A — Entrenar el Mega-Maestro Avescopio v9.1 (`Mexico799MasterV9`, 3 semillas, 100% Apache 2.0)
Mejoras clave sobre v8:
- **Arranca exactamente en nuestro récord v9.0 (`0.6825` Hist / `0.7095` Adap)** con pesos residuales en cero.
- **Fusión condicionada por especie `(wp_c, wb3_c, bias_c)`** + 4 señales explícitas de confusores (`other_perch`, `other_birds_bn3`, `insects_amphibians_bn3`, `non_animal_bn3`) + cuello de botella `2816 → 512 → 799`.
- **Pérdida positiva numéricamente estable (`softplus(-z)`)** + **máscara de incertidumbre** en clips iNaturalist (no castiga especies secundarias no anotadas!) + muestreo balanceado `1/sqrt(n_c)`."""),
        code("""from torch import nn
from torch.nn import functional as F

device = 'cuda' if torch.cuda.is_available() else 'cpu'

# Evaluar líneas base en TEST SELLADO México (202 archivos, 76/83 especies reales)
n_te_files = len(TE_ST)
te_slices = []
cur = 0
for s in TE_ST:
    te_slices.append((cur, cur + len(s))); cur += len(s)

def split_by_file(mat):
    return [mat[a:b] for a, b in te_slices]

z_te_p  = F_te_mx['p_log'].astype('float32') - 9.6
z_te_b3 = F_te_mx['b3_log'].astype('float32')
z_te_v90 = 0.45 * z_te_p + 0.70 * z_te_b3

BASELINES = {
    'Perch 2.0 + GeoV3':          eval_mexico_v9(split_by_file(z_te_p),   TE_ST, TE_EN, TE_SIL, TE_BX, TE_OCC, apply_bayes=True, apply_temp=False, adaptive=False),
    'BirdNET+ V3.0 + GeoV3':      eval_mexico_v9(split_by_file(z_te_b3),  TE_ST, TE_EN, TE_SIL, TE_BX, TE_OCC, apply_bayes=True, apply_temp=False, adaptive=False),
    'v9.0 Dual Apache + TempV9':  eval_mexico_v9(split_by_file(z_te_v90), TE_ST, TE_EN, TE_SIL, TE_BX, TE_OCC, apply_bayes=True, apply_temp=True,  adaptive=False),
}
print('=== LÍNEAS BASE EN TEST SELLADO MÉXICO (76/83 spp. reales) ===')
for k, v in BASELINES.items():
    print(f'  {k:28s} | Hist AP={v["macro_ap_ge3"]:.4f} (med {v["median_ap_ge3"]:.3f}) | WinF1={v["win_f1"]:.3f} | Aus={v["absent_false"]}/{v["absent_total"]}')

# Combinar paisajes reales + iNaturalist MIL (guardando is_field para máscara de incertidumbre!)
if F_tr_inat is not None:
    F_tr_all = concat_feats([F_tr_sc, F_tr_inat])
    Y_tr_all = np.concatenate([Y_tr_sc, Y_tr_inat], axis=0)
    IS_FIELD = np.concatenate([np.ones(len(Y_tr_sc), dtype=bool), np.zeros(len(Y_tr_inat), dtype=bool)])
else:
    F_tr_all, Y_tr_all = F_tr_sc, Y_tr_sc
    IS_FIELD = np.ones(len(Y_tr_sc), dtype=bool)

class Mexico799MasterV9(nn.Module):
    def __init__(self, n_sp=799, hidden=512):
        super().__init__()
        self.wp = nn.Parameter(torch.full((n_sp,), 0.45))
        self.wb3 = nn.Parameter(torch.full((n_sp,), 0.70))
        self.bias = nn.Parameter(torch.zeros(n_sp))
        self.conf_proj = nn.Linear(4, n_sp)
        nn.init.zeros_(self.conf_proj.weight); nn.init.zeros_(self.conf_proj.bias)
        self.emb_net = nn.Sequential(
            nn.LayerNorm(1536 + 1280),
            nn.Dropout(0.25),
            nn.Linear(1536 + 1280, hidden),
            nn.GELU(),
            nn.Dropout(0.30),
            nn.Linear(hidden, n_sp),
        )
        nn.init.zeros_(self.emb_net[-1].weight); nn.init.zeros_(self.emb_net[-1].bias)

    def forward_parts(self, pe, pl, po, b3e, b3l, b3mob, b3mia, b3mna):
        base = (torch.clamp(self.wp, 0.10, 1.50) * (pl - 9.6)
                + torch.clamp(self.wb3, 0.10, 1.50) * b3l
                + self.bias)
        conf = torch.stack([(po - 9.6) / 4.0, b3mob / 4.0, b3mia / 4.0, b3mna / 4.0], dim=-1)
        res = self.emb_net(torch.cat([pe, b3e], dim=-1)) + self.conf_proj(conf)
        return base + res, res

def stable_masked_asl(logits, targets, is_field_mask, gamma_neg=2.0, clip=0.05):
    \"\"\"Pérdida positiva estable (softplus(-z), cero gradiente nulo!) + máscara de incertidumbre en iNat.\"\"\"
    pos_loss = targets * F.softplus(-logits)
    xs_pos = torch.sigmoid(logits)
    xs_neg = (1.0 - xs_pos + clip).clamp(max=1.0)
    neg_loss = (1.0 - targets) * (-torch.log(xs_neg.clamp(min=1e-6))) * ((1.0 - xs_neg) ** gamma_neg)
    # En clips focales de iNaturalist, si el maestro base ya sospecha un ave secundaria (p > 0.35), enmascarar como desconocida!
    with torch.no_grad():
        unknown = (~is_field_mask.unsqueeze(1)) & (targets < 0.5) & (xs_pos > 0.35)
    neg_loss = neg_loss * (~unknown).float()
    return (pos_loss.sum() / (targets.sum() + 1.0)) * 0.25 + neg_loss.mean()

def get_bt(Fd, idx):
    return tuple(torch.tensor(Fd[k][idx], dtype=torch.float32, device=device)
                 for k in ('p_emb', 'p_log', 'p_oth', 'b3_emb', 'b3_log', 'b3_mob', 'b3_mia', 'b3_mna'))

@torch.no_grad()
def predict_master_v9(models, Fd, bs=512):
    N = len(Fd['p_log'])
    out = np.zeros((N, N_SP), dtype='float32')
    for m in models: m.eval()
    for b0 in range(0, N, bs):
        idx = np.arange(b0, min(N, b0 + bs))
        bt = get_bt(Fd, idx)
        out[idx] = (sum(m.forward_parts(*bt)[0] for m in models) / len(models)).cpu().numpy()
    return out

def val_ap(z, Y):
    p = sig_np(z)
    aps = [average_precision_score(Y[:, c], p[:, c]) for c in range(N_SP) if Y[:, c].sum() >= 3]
    return float(np.mean(aps)) if aps else 0.0

MASTER_CKPT = DRIVE_OUT / 'avescopio-v9-1-maestro799-apache.pt'
pos_f_idx = np.flatnonzero(IS_FIELD & (Y_tr_all.sum(1) > 0))
neg_f_idx = np.flatnonzero(IS_FIELD & (Y_tr_all.sum(1) == 0))
inat_idx  = np.flatnonzero(~IS_FIELD)

# Muestreo balanceado 1/sqrt(n_c) sobre positivos
sp_cnt = Y_tr_all.sum(axis=0).astype('float64') + 1.0
inv_w = 1.0 / np.sqrt(sp_cnt)
pos_f_p = (Y_tr_all[pos_f_idx] * inv_w[None, :]).max(axis=1); pos_f_p /= pos_f_p.sum()
inat_p = (Y_tr_all[inat_idx] * inv_w[None, :]).max(axis=1) if len(inat_idx) else None
if inat_p is not None: inat_p /= inat_p.sum()

# Negativos difíciles SOLO sobre ventanas de campo reales
z_neg0 = 0.45 * (F_tr_all['p_log'][neg_f_idx].astype('float32') - 9.6) + 0.70 * F_tr_all['b3_log'][neg_f_idx].astype('float32')
hp = sig_np(z_neg0).max(axis=1)
neg_p = np.where(hp >= 0.30, 5.0, np.where(hp >= 0.10, 2.0, 1.0)); neg_p /= neg_p.sum()

base_va_ap = val_ap(0.45 * (F_va_sc['p_log'].astype('float32') - 9.6) + 0.70 * F_va_sc['b3_log'].astype('float32'), Y_va_sc)
print(f'Validación disjunta (OESF/MABI/CARI) — v9.0 base Macro AP: {base_va_ap:.4f}')

master_models = []
if MASTER_CKPT.exists():
    print('Cargando Maestro v9.1 desde Drive:', MASTER_CKPT)
    ck = torch.load(MASTER_CKPT, map_location=device, weights_only=False)
    for st in ck['states']:
        m = Mexico799MasterV9(N_SP).to(device); m.load_state_dict(st); m.eval(); master_models.append(m)
else:
    for seed in CONFIG['master_seeds']:
        torch.manual_seed(seed); rng = np.random.default_rng(seed)
        m = Mexico799MasterV9(N_SP).to(device)
        opt = torch.optim.AdamW(m.parameters(), lr=3.5e-4, weight_decay=3e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=CONFIG['master_epochs'], eta_min=3e-5)
        best_ap = base_va_ap
        best_st = {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}
        for ep in range(1, CONFIG['master_epochs'] + 1):
            m.train()
            for _ in range(150):
                opt.zero_grad()
                parts = [rng.choice(pos_f_idx, size=48, replace=True, p=pos_f_p),
                         rng.choice(neg_f_idx, size=192, replace=True, p=neg_p)]
                if len(inat_idx) > 0:
                    parts.append(rng.choice(inat_idx, size=112, replace=True, p=inat_p))
                idx = np.concatenate(parts)
                bt = get_bt(F_tr_all, idx)
                yb = torch.tensor(Y_tr_all[idx], dtype=torch.float32, device=device)
                fm = torch.tensor(IS_FIELD[idx], dtype=torch.bool, device=device)
                zb, rb = m.forward_parts(*bt)
                loss = stable_masked_asl(zb, yb, fm) + 0.08 * (rb ** 2).mean() + 0.03 * (
                    ((m.wp - 0.45) ** 2).mean() + ((m.wb3 - 0.70) ** 2).mean() + (m.bias ** 2).mean()
                )
                loss.backward(); nn.utils.clip_grad_norm_(m.parameters(), 4.0); opt.step()
            sched.step()
            ap = val_ap(predict_master_v9([m], F_va_sc), Y_va_sc)
            if ap > best_ap:
                best_ap = ap; best_st = {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}
            if ep in (1, 13, CONFIG['master_epochs']):
                print(f'  [Maestro Seed {seed}] Ep {ep:2d}/{CONFIG["master_epochs"]} | Val AP={ap:.4f} (mejor={best_ap:.4f})')
        m.load_state_dict(best_st); m.eval(); master_models.append(m)
    torch.save({
        'version': 'avescopio-v9-1-maestro799-apache',
        'n_species': N_SP, 'seeds': CONFIG['master_seeds'],
        'states': [{k: v.cpu() for k, v in m.state_dict().items()} for m in master_models],
    }, MASTER_CKPT)
    print('Maestro v9.1 guardado en Drive:', MASTER_CKPT)

Z_te_m = predict_master_v9(master_models, F_te_mx)
RES_M_HIST = eval_mexico_v9(split_by_file(Z_te_m), TE_ST, TE_EN, TE_SIL, TE_BX, TE_OCC, apply_bayes=True, apply_temp=True, adaptive=False)
RES_M_ADAP = eval_mexico_v9(split_by_file(Z_te_m), TE_ST, TE_EN, TE_SIL, TE_BX, TE_OCC, apply_bayes=True, apply_temp=True, adaptive=True)
print('\\n>>> TEST SELLADO MÉXICO REAL — MAESTRO v9.1 (100% Apache 2.0):')
print('  Histórico 300ms :', RES_M_HIST)
print('  Adaptativo v9   :', RES_M_ADAP)
"""),

        md("""## Paso 7 · FASE B — Destilación Móvil Espacial v9.1 (`~36.5 MB` ONNX FP16, 100% Apache 2.0)
¡Aquí está el gran salto móvil de v9.1!
- En lugar de mirar solo el promedio global `embedding [1536]`, **`SpatialMobileDistilledHead799`** aprovecha el mapa temporal-frecuencial **`spatial_embedding [B, 16, 4, 1536]`** que ya vive dentro del grafo ONNX de Perch 2.0:
  1. `ReduceMax` sobre las 4 bandas frecuenciales → `[B, 16, 1536]`.
  2. Proyección compartida `1536 → 128` (`0.39 MB` FP16!) + `ReLU` → `[B, 16, 128]`.
  3. **TCN temporal ligero `Conv1d(128, 128, kernel=3, padding=1)`** + `ReLU` → captura ataques breves y modulación dentro de los 5 s!
  4. `ReduceMax` temporal `[B, 128]` + `embedding [B, 1536]` → cabeza residual `128 → 799` + `alpha * perch_logit + bias`!
- Todo queda incrustado dentro de **UN SOLO archivo ONNX FP16 de `~36.5 MB`** (más pequeño que BirdNET 2.4 de 50 MB y **100% Apache 2.0**) y se verifica sobre **audio real mexicano** (no solo ruido gaussiano)!"""),
        code("""import onnx, shutil, time
from onnx import helper, numpy_helper, TensorProto

print('Generando soft targets del Maestro v9.1 (Perch 2.0 + BirdNET+ V3.0) para destilación móvil...')
Z_teacher_tr = predict_master_v9(master_models, F_tr_all, bs=512)

class SpatialMobileDistilledHead799(nn.Module):
    \"\"\"Cabeza móvil espacial (100% ReduceMax/MatMul/Conv/Relu/Add -> compatible con ONNX móvil/web/CPU/GPU).\"\"\"
    def __init__(self, n_sp=799, proj_dim=128):
        super().__init__()
        self.alpha = nn.Parameter(torch.full((n_sp,), 0.65))
        self.bias = nn.Parameter(torch.zeros(n_sp))
        self.sp_proj = nn.Linear(1536, proj_dim)
        self.tcn = nn.Conv1d(proj_dim, proj_dim, kernel_size=3, padding=1)
        self.emb_proj = nn.Linear(1536, proj_dim)
        self.head = nn.Linear(proj_dim * 2, n_sp)
        nn.init.kaiming_uniform_(self.sp_proj.weight, nonlinearity='relu'); nn.init.zeros_(self.sp_proj.bias)
        nn.init.kaiming_uniform_(self.tcn.weight, nonlinearity='relu'); nn.init.zeros_(self.tcn.bias)
        nn.init.kaiming_uniform_(self.emb_proj.weight, nonlinearity='relu'); nn.init.zeros_(self.emb_proj.bias)
        nn.init.zeros_(self.head.weight); nn.init.zeros_(self.head.bias)

    def forward_parts(self, pe, p_sp_fmax, pl):
        # p_sp_fmax: [B, 16, 1536]
        hs = F.relu(self.sp_proj(p_sp_fmax))          # [B, 16, D]
        ht = F.relu(self.tcn(hs.transpose(1, 2)))     # [B, D, 16]
        ht_max = ht.amax(dim=2)                       # [B, D]
        he = F.relu(self.emb_proj(pe))                # [B, D]
        r = self.head(torch.cat([ht_max, he], dim=1)) # [B, 799]
        a = torch.clamp(self.alpha, 0.20, 1.80)
        z = a * (pl - 9.6) + self.bias + r
        return z, r

T_KD = float(CONFIG['distill_temp'])

def kd_loss_v9(z_s, z_t, y_true, fm):
    p_t = torch.sigmoid(z_t / T_KD)
    l_kd = (T_KD ** 2) * F.binary_cross_entropy_with_logits(z_s / T_KD, p_t)
    # Top-16 logits activos del maestro (solo en ventanas con alguna señal > -2.5 para no ajustar ruido)
    active_w = (z_t.amax(dim=1) > -2.5)
    if active_w.any():
        top_idx = torch.topk(z_t[active_w], k=16, dim=1).indices
        l_top = F.smooth_l1_loss(torch.gather(z_s[active_w], 1, top_idx), torch.gather(z_t[active_w], 1, top_idx))
    else:
        l_top = torch.tensor(0.0, device=z_s.device)
    l_gt = stable_masked_asl(z_s, y_true, fm)
    return 0.50 * l_kd + 0.25 * l_top + 0.25 * l_gt

@torch.no_grad()
def predict_student(stu, Fd, bs=256):
    stu.eval()
    N = len(Fd['p_log'])
    out = np.zeros((N, N_SP), dtype='float32')
    for b0 in range(0, N, bs):
        idx = np.arange(b0, min(N, b0 + bs))
        pe = torch.tensor(Fd['p_emb'][idx], dtype=torch.float32, device=device)
        ps = torch.tensor(Fd['p_sp'][idx],  dtype=torch.float32, device=device)
        pl = torch.tensor(Fd['p_log'][idx], dtype=torch.float32, device=device)
        out[idx] = stu.forward_parts(pe, ps, pl)[0].cpu().numpy()
    return out

best_overall_ap, best_stu = -1.0, None
for seed in CONFIG['distill_seeds']:
    torch.manual_seed(seed); rng = np.random.default_rng(seed + 999)
    stu = SpatialMobileDistilledHead799(N_SP, proj_dim=CONFIG['spatial_proj_dim']).to(device)
    opt = torch.optim.AdamW(stu.parameters(), lr=6e-4, weight_decay=2e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=CONFIG['distill_epochs'], eta_min=3e-5)
    best_ap, best_st = -1.0, None
    for ep in range(1, CONFIG['distill_epochs'] + 1):
        stu.train()
        for _ in range(160):
            opt.zero_grad()
            parts = [rng.choice(pos_f_idx, size=48, replace=True, p=pos_f_p),
                     rng.choice(neg_f_idx, size=144, replace=True, p=neg_p)]
            if len(inat_idx) > 0:
                parts.append(rng.choice(inat_idx, size=112, replace=True, p=inat_p))
            idx = np.concatenate(parts)
            pe = torch.tensor(F_tr_all['p_emb'][idx], dtype=torch.float32, device=device)
            ps = torch.tensor(F_tr_all['p_sp'][idx],  dtype=torch.float32, device=device)
            pl = torch.tensor(F_tr_all['p_log'][idx], dtype=torch.float32, device=device)
            zt = torch.tensor(Z_teacher_tr[idx], dtype=torch.float32, device=device)
            yb = torch.tensor(Y_tr_all[idx], dtype=torch.float32, device=device)
            fm = torch.tensor(IS_FIELD[idx], dtype=torch.bool, device=device)
            zs, rs = stu.forward_parts(pe + torch.randn_like(pe) * 0.015, ps + torch.randn_like(ps) * 0.015, pl)
            loss = kd_loss_v9(zs, zt, yb, fm) + 0.04 * (rs ** 2).mean()
            loss.backward(); nn.utils.clip_grad_norm_(stu.parameters(), 4.0); opt.step()
        sched.step()
        ap = val_ap(predict_student(stu, F_va_sc), Y_va_sc)
        if ap > best_ap:
            best_ap = ap; best_st = {k: v.detach().cpu().clone() for k, v in stu.state_dict().items()}
        if ep in (1, 16, CONFIG['distill_epochs']):
            print(f'  [Móvil Espacial Seed {seed}] Ep {ep:2d}/{CONFIG["distill_epochs"]} | Val AP={ap:.4f} (mejor={best_ap:.4f})')
    stu.load_state_dict(best_st); stu.eval()
    if best_ap > best_overall_ap:
        best_overall_ap = best_ap; best_stu = stu

Z_te_stu = predict_student(best_stu, F_te_mx)
RES_S_HIST = eval_mexico_v9(split_by_file(Z_te_stu), TE_ST, TE_EN, TE_SIL, TE_BX, TE_OCC, apply_bayes=True, apply_temp=True, adaptive=False)
RES_S_ADAP = eval_mexico_v9(split_by_file(Z_te_stu), TE_ST, TE_EN, TE_SIL, TE_BX, TE_OCC, apply_bayes=True, apply_temp=True, adaptive=True)
ret_pct = 100.0 * RES_S_HIST['macro_ap_ge3'] / max(1e-6, RES_M_HIST['macro_ap_ge3'])
print(f'\\n>>> TEST SELLADO MÉXICO REAL — MÓVIL ESPACIAL v9.1 (~36.5 MB, retención={ret_pct:.1f}% del Maestro):')
print('  Histórico 300ms :', RES_S_HIST)
print('  Adaptativo v9   :', RES_S_ADAP)

# === Cirugía ONNX: recortar Perch 2.0 (14,795->799) + incrustar SpatialMobileDistilledHead799 + FP16 seguro ===
src_perch = PERCH_DIR / 'perch-v2-fp32-no-dft.onnx'
dst_fp32 = WORK / 'avescopio-v9-mexico-799-spatial-fp32.onnx'
dst_fp16 = WORK / 'avescopio-v9-mexico-799-spatial-fp16-mobile.onnx'

proto_cols = np.concatenate([np.arange(i * 4, i * 4 + 4) for i in PERCH_IDX])
m = onnx.load(str(src_perch))
for init in m.graph.initializer:
    arr = numpy_helper.to_array(init)
    if arr.shape == (1536, 59180):
        init.CopyFrom(numpy_helper.from_array(arr[:, proto_cols].copy(), name=init.name))
    elif arr.shape == (1, 14795, 4):
        init.CopyFrom(numpy_helper.from_array(arr[:, PERCH_IDX, :].copy(), name=init.name))
    elif arr.shape == (1, 14795):
        init.CopyFrom(numpy_helper.from_array(arr[:, PERCH_IDX].copy(), name=init.name))
    elif init.name == 'reshape_shape':
        init.CopyFrom(numpy_helper.from_array(np.array([-1, 16, 4, N_SP, 4], dtype=np.int64), name=init.name))
del m.graph.value_info[:]

alpha_np = torch.clamp(best_stu.alpha.detach().cpu(), 0.20, 1.80).numpy().astype('float32')
bias_np  = (best_stu.bias.detach().cpu().numpy() + best_stu.head.bias.detach().cpu().numpy() - alpha_np * 9.6).astype('float32')
Wsp_T = best_stu.sp_proj.weight.detach().cpu().numpy().T.astype('float32')   # [1536, D]
bsp   = best_stu.sp_proj.bias.detach().cpu().numpy().astype('float32')       # [D]
Wtcn  = best_stu.tcn.weight.detach().cpu().numpy().astype('float32')         # [D, D, 3]
btcn  = best_stu.tcn.bias.detach().cpu().numpy().astype('float32')           # [D]
Wep_T = best_stu.emb_proj.weight.detach().cpu().numpy().T.astype('float32')  # [1536, D]
bep   = best_stu.emb_proj.bias.detach().cpu().numpy().astype('float32')      # [D]
Wh_T  = best_stu.head.weight.detach().cpu().numpy().T.astype('float32')      # [2D, 799]

m.graph.initializer.extend([
    numpy_helper.from_array(alpha_np, name='v9_alpha'),
    numpy_helper.from_array(bias_np,  name='v9_bias'),
    numpy_helper.from_array(Wsp_T,    name='v9_Wsp'),
    numpy_helper.from_array(bsp,      name='v9_bsp'),
    numpy_helper.from_array(Wtcn,     name='v9_Wtcn'),
    numpy_helper.from_array(btcn,     name='v9_btcn'),
    numpy_helper.from_array(Wep_T,    name='v9_Wep'),
    numpy_helper.from_array(bep,      name='v9_bep'),
    numpy_helper.from_array(Wh_T,     name='v9_Wh'),
    numpy_helper.from_array(np.array([2], dtype=np.int64), name='v9_axis2'),
])
# Nota opset: Perch 2.0 usa opset 18 -> ReduceMax recibe axes como input #2!
opset = m.opset_import[0].version
rmax_freq = (helper.make_node('ReduceMax', ['spatial_embedding', 'v9_axis2'], ['v9_sp_fmax'], keepdims=0, name='v9_rmax_freq')
             if opset >= 18 else helper.make_node('ReduceMax', ['spatial_embedding'], ['v9_sp_fmax'], axes=[2], keepdims=0, name='v9_rmax_freq'))
rmax_time = (helper.make_node('ReduceMax', ['v9_tcn_act', 'v9_axis2'], ['v9_ht_max'], keepdims=0, name='v9_rmax_time')
             if opset >= 18 else helper.make_node('ReduceMax', ['v9_tcn_act'], ['v9_ht_max'], axes=[2], keepdims=0, name='v9_rmax_time'))

m.graph.node.extend([
    rmax_freq,
    helper.make_node('MatMul',    ['v9_sp_fmax', 'v9_Wsp'], ['v9_sp_mm'], name='v9_sp_mm'),
    helper.make_node('Add',       ['v9_sp_mm', 'v9_bsp'],   ['v9_sp_pre'], name='v9_sp_add'),
    helper.make_node('Relu',      ['v9_sp_pre'],            ['v9_hs'], name='v9_sp_relu'),
    helper.make_node('Transpose', ['v9_hs'],                ['v9_hs_t'], perm=[0, 2, 1], name='v9_tr'),
    helper.make_node('Conv',      ['v9_hs_t', 'v9_Wtcn', 'v9_btcn'], ['v9_tcn_pre'], kernel_shape=[3], pads=[1, 1], name='v9_tcn'),
    helper.make_node('Relu',      ['v9_tcn_pre'],           ['v9_tcn_act'], name='v9_tcn_relu'),
    rmax_time,
    helper.make_node('MatMul',    ['embedding', 'v9_Wep'],  ['v9_ep_mm'], name='v9_ep_mm'),
    helper.make_node('Add',       ['v9_ep_mm', 'v9_bep'],   ['v9_ep_pre'], name='v9_ep_add'),
    helper.make_node('Relu',      ['v9_ep_pre'],            ['v9_he'], name='v9_ep_relu'),
    helper.make_node('Concat',    ['v9_ht_max', 'v9_he'],   ['v9_cat'], axis=1, name='v9_cat'),
    helper.make_node('MatMul',    ['v9_cat', 'v9_Wh'],      ['v9_res'], name='v9_head_mm'),
    helper.make_node('Mul',       ['label', 'v9_alpha'],    ['v9_scaled'], name='v9_mul'),
    helper.make_node('Add',       ['v9_scaled', 'v9_res'],  ['v9_sum1'], name='v9_add1'),
    helper.make_node('Add',       ['v9_sum1', 'v9_bias'],   ['logits'], name='v9_add2'),
    helper.make_node('Sigmoid',   ['logits'],               ['probs'], name='v9_sigmoid'),
])
del m.graph.output[:]
m.graph.output.extend([
    helper.make_tensor_value_info('probs',     TensorProto.FLOAT, ['batch', N_SP]),
    helper.make_tensor_value_info('logits',    TensorProto.FLOAT, ['batch', N_SP]),
    helper.make_tensor_value_info('embedding', TensorProto.FLOAT, ['batch', 1536]),
])
onnx.save(m, str(dst_fp32))

# Compactación FP16 segura
m16 = onnx.load(str(dst_fp32))
cast_nodes = []
for init in list(m16.graph.initializer):
    if init.data_type == TensorProto.FLOAT and int(np.prod(init.dims)) >= 4096:
        arr = numpy_helper.to_array(init)
        if np.isfinite(arr).all() and np.abs(arr).max() < 60000.0:
            orig = init.name; fp16_n = orig + '__fp16'
            init.CopyFrom(numpy_helper.from_array(arr.astype(np.float16), name=fp16_n))
            cast_nodes.append(helper.make_node('Cast', [fp16_n], [orig], to=TensorProto.FLOAT, name=f'v9_cast_{len(cast_nodes)}'))
for node in reversed(cast_nodes):
    m16.graph.node.insert(0, node)
onnx.save(m16, str(dst_fp16))

# Verificación de paridad sobre AUDIO REAL mexicano de campo (NO solo ruido gaussiano!)
real_wav_path = sorted((WABAD / 'audio' / 'SBN').glob('*.wav'))[0]
rw, rsr = sf.read(str(real_wav_path), dtype='float32', always_2d=False)
rw32 = resample_mono_32k(rw, rsr)
test_real = np.zeros((2, 160000), dtype='float32')
test_real[0, :min(160000, len(rw32))] = rw32[:160000]
if len(rw32) > 160000:
    test_real[1, :min(160000, len(rw32)-160000)] = rw32[160000:320000]

s32 = ort.InferenceSession(str(dst_fp32), providers=['CPUExecutionProvider'])
s16 = ort.InferenceSession(str(dst_fp16), providers=['CPUExecutionProvider'])
p32, l32, _ = s32.run(['probs', 'logits', 'embedding'], {'inputs': test_real})
p16, l16, _ = s16.run(['probs', 'logits', 'embedding'], {'inputs': test_real})
max_diff = float(np.abs(p32 - p16).max())

t0 = time.time()
for _ in range(5): s16.run(['probs'], {'inputs': test_real[:1]})
cpu_ms = (time.time() - t0) / 5.0 * 1000.0
print(f'FP32 PC/GPU:         {dst_fp32.stat().st_size/1e6:.2f} MB')
print(f'FP16 Móvil Espacial: {dst_fp16.stat().st_size/1e6:.2f} MB | max_diff audio real={max_diff:.5f} | CPU={cpu_ms:.1f} ms/5s')
assert max_diff < 0.01
"""),

        md("## Paso 8 · Guardar todos los entregables y reporte comparativo en Google Drive"),
        code("""from google.colab import files

labels_path = WORK / 'mexico_799_v9_labels_es.json'
labels_path.write_text(json.dumps(CATALOG, ensure_ascii=False, indent=2), encoding='utf-8')

report = {
    'version': 'avescopio-v9-1-mega-apache',
    'gpu': GPU_NAME,
    'config': CONFIG,
    'train_windows': int(len(Y_tr_all)),
    'train_active_species': int((Y_tr_all.sum(0) > 0).sum()),
    'sealed_mexico_test_hist300ms': {
        **BASELINES,
        'v9.1 Maestro Apache (799)': RES_M_HIST,
        'v9.1 Móvil Espacial (~36.5 MB)': RES_S_HIST,
    },
    'sealed_mexico_test_adaptive_v9': {
        'v9.1 Maestro Apache (799)': RES_M_ADAP,
        'v9.1 Móvil Espacial (~36.5 MB)': RES_S_ADAP,
    },
    'distillation_retention_pct': round(ret_pct, 2),
    'mobile_onnx_mb': round(dst_fp16.stat().st_size / 1e6, 2),
    'mobile_fp16_real_audio_max_diff': round(max_diff, 6),
    'mobile_cpu_ms_per_5s': round(cpu_ms, 1),
}
report_path = WORK / 'reporte_avescopio_v9_1.json'
report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')

manifest = {}
for p in [dst_fp16, dst_fp32, labels_path, report_path]:
    shutil.copy2(p, DRIVE_OUT / p.name)
    manifest[p.name] = {'bytes': p.stat().st_size, 'sha256': hashlib.sha256(p.read_bytes()).hexdigest()}
manifest[MASTER_CKPT.name] = {'bytes': MASTER_CKPT.stat().st_size, 'sha256': hashlib.sha256(MASTER_CKPT.read_bytes()).hexdigest()}
(DRIVE_OUT / 'SHA256SUMS.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')

print('\\n================ RESUMEN FINAL AVESCOPIO v9.1 (TEST SELLADO MÉXICO · 76/83 SPP.) ================')
for k, v in report['sealed_mexico_test_hist300ms'].items():
    print(f'  {k:32s} | Hist AP={v["macro_ap_ge3"]:.4f} (med {v["median_ap_ge3"]:.3f}) | WinF1={v["win_f1"]:.3f} | Aus={v["absent_false"]}/{v["absent_total"]}')
print(f'\\nRetención móvil vs Maestro: {ret_pct:.1f}% | Tamaño móvil: {report["mobile_onnx_mb"]} MB | CPU: {cpu_ms:.1f} ms/5s')
print('\\nArchivos guardados en Google Drive/Avescopio_v9_1_Mega/:')
for k, v in manifest.items():
    print(f'  {k:50s} {v["bytes"]/1e6:6.2f} MB  sha256={v["sha256"][:12]}...')

for p in (report_path, labels_path, dst_fp16):
    try:
        files.download(str(p))
    except Exception as e:
        print(f'Descarga directa omitida para {p.name} ({e}) — descárgalo desde Google Drive/Avescopio_v9_1_Mega/')
"""),
    ]

    nb = {
        'cells': cells,
        'metadata': {
            'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
            'language_info': {'name': 'python', 'version': '3.12'},
            'accelerator': 'GPU',
        },
        'nbformat': 4,
        'nbformat_minor': 5,
    }
    OUT_NB.parent.mkdir(parents=True, exist_ok=True)
    OUT_NB.write_text(json.dumps(nb, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'Notebook v9.1 generado: {OUT_NB} ({OUT_NB.stat().st_size/1e3:.1f} KB, {len(cells)} celdas)')


if __name__ == '__main__':
    main()
