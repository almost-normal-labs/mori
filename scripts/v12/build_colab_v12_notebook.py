"""Genera el notebook listo para Google Colab (T4 / L4 / A100):
    notebooks/Mori_v12_Colab_Pipeline.ipynb

Flujo 100% reproducible y con respaldo automático en Google Drive:
  1. Clona `almost-normal-labs/mori`, instala dependencias GPU y verifica la GPU activa.
  2. Descarga y verifica por SHA-256 / MD5:
       - Google Perch 2.0 (ONNX FP32, Apache-2.0)
       - Cornell BirdNET+ V3.0 Global 12K + Geomodel V3.0.5 (ONNX FP32, Apache-2.0)
       - Opcional: BirdCODE (`EarthSpeciesProject/sed-birdcode`, MIT)
  3. Descarga sitios de WABAD v4 desde Zenodo (`20513304`) con caché en Drive.
  4. Construye el catálogo canónico v12 (`scripts/v12/build_v12_catalog.py`).
  5. Extrae features secuenciales en caché FP16 con SHA-256 (`scripts/v12/extract_v12_features.py`).
  6. Entrena Mori v12 con validación cruzada anidada sin fuga por sitio y continente (`scripts/v12/train_v12_oof.py`).
  7. Evalúa en los 5 sitios reservados (Oceanía, Sudamérica, Asia, Europa, África) comparando
     Perch 2.0, BirdNET+ V3.0, v9 Dual, v11 corregida y Mori v12 (inductivo vs adaptativo)
     con el evaluador P0 (AP, R@P75/80 tie-safe, WinF1, Event-F1 bipartito, Brier, ECE y ausentes).
"""
import ast
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT_NB = ROOT / "notebooks" / "Mori_v12_Colab_Pipeline.ipynb"


def md(text: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in text.strip().splitlines()],
    }


def code(text: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in text.strip().splitlines()],
    }


def build_notebook() -> dict:
    cells = [
        md(
            """# mori. v12 — Entrenamiento y Evaluación en Google Colab (GPU T4 / L4 / A100)

Este notebook descarga los modelos base, baja los audios de WABAD, extrae las pistas de audio, entrena **Mori v12** sin fuga de datos y te muestra la tabla final comparando **Perch 2.0**, **BirdNET+ V3.0**, **v9**, **v11** y **Mori v12** (con respaldo automático en Google Drive).

### Antes de darle «Ejecutar todo»
1. En el menú superior ve a **Entorno de ejecución → Cambiar tipo de entorno de ejecución → GPU** (recomendado: **L4** o **A100**; también corre en **T4** gratuita).
2. En el **Paso 1** elige `MODO`:
   - `'piloto'` (por defecto): usa hasta **12 grabaciones por sitio** (~15–25 min en T4 / ~8 min en L4) para validar todo de principio a fin rápido.
   - `'completo'`: usa **todas las grabaciones** de los sitios seleccionados para el entrenamiento final.
3. Si activas `USE_BIRDCODE = True`, añade el tercer experto (**BirdCODE**, licencia MIT) — requiere más tiempo/VRAM (ideal en L4/A100).
"""
        ),
        md("## Paso 1 · Configuración rápida (edita aquí si quieres)"),
        code(
            """#@title Parámetros de la corrida { display-mode: "form" }
MODO = "piloto"  #@param ["piloto", "completo"]
USE_BIRDCODE = False  #@param {type:"boolean"}
USE_DRIVE = True  #@param {type:"boolean"}
DRIVE_FOLDER = "Mori_v12_Colab"  #@param {type:"string"}
BN3_WINDOW_SEC = 3.0  #@param [3.0, 5.0] {type:"raw"}
EPOCHS = 6 if MODO == "piloto" else 8
SEEDS = [7] if MODO == "piloto" else [7, 19, 42]
FOLDS = 3 if MODO == "piloto" else 5
INNER_FOLDS = 2 if MODO == "piloto" else 3
PROTOCOLS = ["site"] if MODO == "piloto" else ["site", "continent"]
BATCH_TRAIN = 512  # Usa lotes grandes en GPU (25x más rápido que batch=32)

MAX_WAVS_PER_SITE = 12 if MODO == "piloto" else None
BATCH_EXTRACT = 16  # Sube a 32 en L4/A100 si quieres más velocidad

# Sitios de entrenamiento OOF (Américas + Hawái: 3 continentes/regiones para OOF anidado)
TRAIN_SITES = {
    "ARD":   "SA",  # Argentina
    "DUNAS": "SA",  # Brasil
    "SPMCO": "SA",  # Colombia
    "CRUZ":  "NA",  # Costa Rica
    "CB":    "NA",  # Canadá
    "PUUL":  "OC",  # Hawái
}

# Sitios reservados de prueba (nunca entran al entrenamiento)
TEST_SITES = {
    "DEVA":  "OC",  # Nueva Caledonia
    "BMT":   "SA",  # Pantanal, Brasil
    "DONG":  "AS",  # Vietnam
    "BOLIN": "EU",  # Doñana, España
    "BUR":   "AF",  # Burkina Faso
}

print(f"Modo: {MODO} (max wavs/sitio={MAX_WAVS_PER_SITE}) | BirdCODE={USE_BIRDCODE} | "
      f"epochs={EPOCHS} | folds={FOLDS}/{INNER_FOLDS} | protocols={PROTOCOLS} | batch={BATCH_TRAIN} | seeds={SEEDS}")
"""
        ),
        md("## Paso 2 · GPU, repositorio `mori.`, dependencias y Google Drive"),
        code(
            """import os, pathlib, subprocess, sys, torch

subprocess.run(["nvidia-smi"], check=False)
subprocess.run([sys.executable, "-m", "pip", "-q", "install", "--upgrade",
                "onnxruntime-gpu", "soundfile", "scipy", "scikit-learn", "tqdm", "huggingface_hub"], check=True)
if USE_BIRDCODE:
    subprocess.run([sys.executable, "-m", "pip", "-q", "install", "--upgrade",
                    "git+https://github.com/earthspecies/sound-event-detection.git"], check=False)

REPO_DIR = pathlib.Path("/content/mori")
if not REPO_DIR.exists():
    subprocess.run(["git", "clone", "--depth", "1", "https://github.com/almost-normal-labs/mori.git", str(REPO_DIR)], check=True)
else:
    subprocess.run(["git", "-C", str(REPO_DIR), "pull", "--ff-only"], check=True)

if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

if USE_DRIVE:
    from google.colab import drive
    drive.mount("/content/drive")
    SAVE_ROOT = pathlib.Path("/content/drive/MyDrive") / DRIVE_FOLDER
else:
    SAVE_ROOT = pathlib.Path("/content/mori_v12_out")

WORK_DIR = pathlib.Path("/content/mori_v12_work")
MODELS_DIR = SAVE_ROOT / "models"
WABAD_DIR = WORK_DIR / "wabad"
CACHE_DIR = SAVE_ROOT / "feature_cache"
TRAIN_OUT = SAVE_ROOT / f"train_v12_{MODO}"
for d in (SAVE_ROOT, WORK_DIR, MODELS_DIR, WABAD_DIR, CACHE_DIR, TRAIN_OUT):
    d.mkdir(parents=True, exist_ok=True)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
GPU_NAME = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
print(f"GPU: {GPU_NAME} | Device: {DEVICE}")
print(f"Respaldo permanente: {SAVE_ROOT}")
"""
        ),
        md("## Paso 3 · Descargar modelos base (Perch 2.0 + BirdNET+ V3.0 + Geomodel V3.0.5, 100 % Apache-2.0)"),
        code(
            """import hashlib, subprocess, zipfile

def verify_hash(path, alg, expected):
    h = hashlib.new(alg)
    with open(path, "rb") as f:
        for ch in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(ch)
    got = h.hexdigest()
    assert got == expected, f"{alg} mismatch en {path.name}: {got} != {expected}"

def download_verified(url, dst, alg=None, expected=None):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        if alg is None:
            print(f"OK (caché) {dst.name}")
            return dst
        try:
            verify_hash(dst, alg, expected)
            print(f"OK (caché verificado) {dst.name} ({dst.stat().st_size/1e6:.1f} MB)")
            return dst
        except AssertionError:
            dst.unlink()
    part = dst.with_suffix(dst.suffix + ".part")
    print(f"Descargando {dst.name}...")
    subprocess.run(["curl", "-fL", "-sS", "--retry", "5", "--retry-delay", "2", "-o", str(part), url], check=True)
    if alg is not None:
        verify_hash(part, alg, expected)
    part.replace(dst)
    print(f"OK {dst.name} ({dst.stat().st_size/1e6:.1f} MB)")
    return dst

# 1. Perch 2.0 (Apache-2.0)
PERCH_DIR = MODELS_DIR / "perch-v2"
PERCH_ONNX = download_verified(
    "https://huggingface.co/tphakala/Perch-v2/resolve/main/perch-v2-fp32-no-dft.onnx",
    PERCH_DIR / "perch-v2-fp32-no-dft.onnx",
    "sha256", "4dcf71c18a147198545944bb5149697e89e3ad2e16637fa8f0edf6d13035a017",
)
PERCH_LABELS = download_verified(
    "https://huggingface.co/tphakala/Perch-v2/resolve/main/labels.txt",
    PERCH_DIR / "labels.txt",
    "sha256", "e4d5c0397d8fb08bf90c6b13a34810af53504faad927e472fcc567793c9de057",
)

# 2. BirdNET+ V3.0 Global 12K + Geomodel V3.0.5 (Zenodo 24362980, Apache-2.0)
BN3_DIR = MODELS_DIR / "birdnet-v3"
BN3_LABELS = download_verified(
    "https://zenodo.org/api/records/24362980/files/BirdNET+_V3.0_Global_12K_Labels.csv/content",
    BN3_DIR / "BirdNET+_V3.0_Global_12K_Labels.csv",
    "md5", "bb25847af8a581e1382081382f01e762",
)
BN3_ONNX = download_verified(
    "https://zenodo.org/api/records/24362980/files/BirdNET+_V3.0_Global_12K_FP32.onnx/content",
    BN3_DIR / "BirdNET+_V3.0_Global_12K_FP32.onnx",
    "md5", "07c6b4948d7b7bd1e963dcbd03aa7afa",
)
GEO3_ZIP = download_verified(
    "https://zenodo.org/api/records/24362980/files/BirdNET+_Geomodel_V3.0.5_Global_14K.zip/content",
    BN3_DIR / "BirdNET+_Geomodel_V3.0.5_Global_14K.zip",
    "md5", "d30b7f51ad301889ab193a384c72f1a1",
)
GEO3_DIR = BN3_DIR / "geomodel"
if not list(GEO3_DIR.rglob("*_FP32.onnx")):
    GEO3_DIR.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(GEO3_ZIP) as zf:
        zf.extractall(GEO3_DIR)
GEO3_ONNX = sorted(GEO3_DIR.rglob("*_FP32.onnx"))[0]
GEO3_LABELS = sorted(GEO3_DIR.rglob("*Labels*.csv"))[0]
print("Geomodel listo:", GEO3_ONNX.name)

# 3. Opcional: BirdCODE (MIT)
BIRDCODE_LABELS = []
if USE_BIRDCODE:
    import csv as _csv, json as _json
    from huggingface_hub import snapshot_download
    BC_DIR = MODELS_DIR / "birdcode"
    snapshot_download("EarthSpeciesProject/sed-birdcode", local_dir=str(BC_DIR))
    print("BirdCODE descargado en:", BC_DIR)
    for cand in sorted(list(BC_DIR.rglob("*label*.json")) + list(BC_DIR.rglob("*label*.csv"))):
        if cand.suffix == ".json":
            obj = _json.loads(cand.read_text(encoding="utf-8"))
            if isinstance(obj, list):
                BIRDCODE_LABELS = [str(x) for x in obj]
            elif isinstance(obj, dict):
                try:
                    BIRDCODE_LABELS = [v for _, v in sorted(obj.items(), key=lambda kv: int(kv[0]))]
                except ValueError:
                    BIRDCODE_LABELS = [k for k, _ in sorted(obj.items(), key=lambda kv: int(kv[1]))]
        else:
            with open(cand, encoding="utf-8") as _f:
                rows_bc = list(_csv.DictReader(_f))
            if rows_bc:
                col_bc = next((c for c in ("scientific_name", "species", "label", "name") if c in rows_bc[0]), list(rows_bc[0].keys())[0])
                BIRDCODE_LABELS = [r[col_bc].strip() for r in rows_bc]
        if BIRDCODE_LABELS:
            print(f"  Etiquetas BirdCODE cargadas ({len(BIRDCODE_LABELS):,}) desde {cand.name}")
            break
else:
    BC_DIR = None
"""
        ),
        md("## Paso 4 · Construir el catálogo canónico v12 y descargar audios de WABAD v4"),
        code(
            """import collections, csv, json, zipfile
from urllib.parse import quote
from scripts.v12.build_v12_catalog import reconcile_v12_catalog

# 1. Reconciliar catálogo v12 (Perch 2.0 ∪ BirdNET+ V3.0 ∪ BirdCODE + GeoModel)
perch_labels = [l.strip() for l in PERCH_LABELS.read_text(encoding="utf-8").splitlines()[1:] if l.strip()]
with open(BN3_LABELS, encoding="utf-8") as f:
    first = f.readline(); delim = ";" if first.count(";") > first.count(",") else ","
    f.seek(0)
    bn3_rows = list(csv.DictReader(f, delimiter=delim))
with open(GEO3_LABELS, encoding="utf-8") as f:
    first = f.readline(); delim = ";" if first.count(";") > first.count(",") else ","
    f.seek(0)
    g_rows = list(csv.DictReader(f, delimiter=delim))
g_col = "scientific_name" if "scientific_name" in g_rows[0] else list(g_rows[0].keys())[1]
geo3_map = {r[g_col].strip(): i for i, r in enumerate(g_rows)}

reconc_v11 = json.loads((REPO_DIR / "models/sota-v11/taxonomic_reconciliation.json").read_text(encoding="utf-8"))
synonyms = dict(reconc_v11.get("synonyms_table", {}))

CATALOG_PATH = SAVE_ROOT / "v12_canonical_catalog.json"
catalog = reconcile_v12_catalog(perch_labels, bn3_rows, BIRDCODE_LABELS, geo3_map, synonyms)
CATALOG_PATH.write_text(json.dumps(catalog, ensure_ascii=False), encoding="utf-8")
print(f"Catálogo canónico v12 listo: {len(catalog):,} taxones | "
      f"Perch={sum(r['has_perch'] for r in catalog):,} | BN3={sum(r['has_bn3'] for r in catalog):,} | "
      f"BirdCODE={sum(r['has_birdcode'] for r in catalog):,} | Geo={sum(r['has_geo3'] for r in catalog):,}")

# 2. Descargar metadatos, anotaciones y ZIPs de WABAD v4 (Zenodo 20513304)
# Si ya existen los datos procesados en Drive, saltamos Zenodo por completo!
DATASET_JSON = SAVE_ROOT / f"dataset_v12_{MODO}.json"
SKIP_WABAD_DOWNLOAD = DATASET_JSON.exists() and (SAVE_ROOT / f"labels_{MODO}").exists()
ALL_SITES = {**TRAIN_SITES, **TEST_SITES}
SITE_AUDIO_DIRS = {}
if SKIP_WABAD_DOWNLOAD:
    print(f"OK: {DATASET_JSON.name} ya existe en Drive -> saltando descarga de WABAD/Zenodo.")
else:
    ZENODO_WABAD = "https://zenodo.org/api/records/20513304/files"
    WABAD_META_DIR = SAVE_ROOT / "wabad_meta"
    WABAD_META_DIR.mkdir(parents=True, exist_ok=True)
    META_CSV = download_verified(f"{ZENODO_WABAD}/Metadata.csv/content", WABAD_META_DIR / "Metadata.csv")
    ANN_CSV  = download_verified(f"{ZENODO_WABAD}/{quote('Pooled annotations.csv')}/content", WABAD_META_DIR / "Pooled annotations.csv")

    for site in ALL_SITES:
        sdir = WABAD_DIR / site
        wavs = sorted(list(sdir.rglob("*.wav")) + list(sdir.rglob("*.WAV")) + list(sdir.rglob("*.flac")))
        if not wavs:
            zpath = download_verified(f"{ZENODO_WABAD}/{site}.zip/content", WABAD_DIR / f"{site}.zip")
            sdir.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(zpath) as zf:
                zf.extractall(sdir)
            wavs = sorted(list(sdir.rglob("*.wav")) + list(sdir.rglob("*.WAV")) + list(sdir.rglob("*.flac")))
        SITE_AUDIO_DIRS[site] = wavs
        print(f"  {site:6s} ({ALL_SITES[site]}): {len(wavs)} audios disponibles")
"""
        ),
        md(
            """## Paso 5 · Extraer pistas (features FP16 en caché) para todos los sitios

Esta es la parte que hace el trabajo pesado en GPU (**Perch 2.0 + BirdNET+ V3.0 + GeoModel 48 semanas**, y opcionalmente BirdCODE). Todo se guarda en `feature_cache` en tu Drive: si Colab se corta y vuelves a correr esta celda, **se salta automáticamente los audios ya procesados**.
"""
        ),
        code(
            """import collections, csv, json, pathlib
from math import gcd
import numpy as np
import onnxruntime as ort
import soundfile as sf
from scipy.signal import resample_poly
from tqdm.auto import tqdm

from avescopio.v12_model import taxon_key
from scripts.v9.eval_utils_v9 import label_windows_from_boxes
from scripts.v11.exp1_2_moe_hierarchical_v11 import clean_boxes
from scripts.v12.extract_v12_features import extract_recording, file_digest, load_cache
from scripts.v12.birdcode_adapter import BirdCodeAdapter, SR

DATASET_JSON = SAVE_ROOT / f"dataset_v12_{MODO}.json"
if globals().get("SKIP_WABAD_DOWNLOAD", False) and DATASET_JSON.exists():
    _ds_cached = json.loads(DATASET_JSON.read_text(encoding="utf-8"))
    FROZEN_COLS = _ds_cached["columns"]
    train_records = _ds_cached["records"]
    _tr_json = SAVE_ROOT / f"test_records_v12_{MODO}.json"
    test_records = json.loads(_tr_json.read_text(encoding="utf-8"))["records"] if _tr_json.exists() else []
    print(f"OK (caché en Drive): {len(train_records)} grabaciones de entrenamiento listas sin re-extraer.")
else:
    # Leer coordenadas y anotaciones de WABAD
    meta_rows = list(csv.DictReader(META_CSV.read_text(encoding="latin-1").splitlines()))
    site_coords = {r["Site ID"].strip().rstrip("*"): (float(r["Latitude"]), float(r["Longitude"])) for r in meta_rows}

    cat_by_key = {taxon_key(r["scientific"]): r["id"] for r in catalog}
    syn_low = {taxon_key(k): taxon_key(v) for k, v in synonyms.items() if isinstance(v, str)}

    ann_by_site = collections.defaultdict(lambda: collections.defaultdict(lambda: collections.defaultdict(list)))
    with open(ANN_CSV, encoding="latin-1") as f:
        for r in csv.DictReader(f):
            st = r["Site"].strip().rstrip("*")
            if st not in ALL_SITES:
                continue
            stem = pathlib.Path(r["Recording"].strip()).stem.lower()
            sp = taxon_key(r["Species"])
            cid = cat_by_key.get(sp, cat_by_key.get(syn_low.get(sp, ""), -1))
            if cid >= 0:
                ann_by_site[st][stem][cid].append((float(r["Begin_Time_(s)"]), float(r["End_Time_(s)"])))

    # Seleccionar subconjunto de especies activas + distractores geográficos de los sitios de entrenamiento
    # (mantiene RAM y disco ligeros sin consultar jamás las etiquetas de TEST_SITES!)
    train_ann_ids = set()
    for st in TRAIN_SITES:
        for d in ann_by_site[st].values():
            train_ann_ids.update(d.keys())

    providers = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in ort.get_available_providers()]
    print("ONNX Runtime providers:", providers)

    # Agregamos especies con presencia anual >= 0.01 en cualquiera de los sitios (vía GeoModel 48 semanas)
    from avescopio.p0_core import geo_annual_occurrence
    geo_sess = ort.InferenceSession(str(GEO3_ONNX), providers=["CPUExecutionProvider"])
    g_in, g_out = geo_sess.get_inputs()[0].name, geo_sess.get_outputs()[0].name
    g_idx_all = np.array([r["geo3_idx"] for r in catalog], dtype=np.int64)
    has_g_all = g_idx_all >= 0
    geo_union = set()
    for st in ALL_SITES:
        lat, lon = site_coords[st]
        occ_y = geo_annual_occurrence(geo_sess, g_in, g_out, lat, lon, agg="max")
        occ_c = np.where(has_g_all, occ_y[np.maximum(g_idx_all, 0)], 0.0)
        geo_union.update(np.flatnonzero(occ_c >= 0.01).tolist())
    del geo_sess

    # Columnas congeladas (sin mirar etiquetas de test!)
    FROZEN_COLS = sorted(train_ann_ids | geo_union)
    if len(FROZEN_COLS) > 1500:
        rest = [c for c in FROZEN_COLS if c not in train_ann_ids]
        FROZEN_COLS = sorted(list(train_ann_ids) + rest[:max(0, 1500 - len(train_ann_ids))])
    col_to_loc = {cid: i for i, cid in enumerate(FROZEN_COLS)}
    print(f"Columnas congeladas para entrenamiento/prueba: {len(FROZEN_COLS)} especies")

    # Fábricas secuenciales (solo 1 modelo en GPU a la vez -> cero OOM incluso en T4!)
    model_ids = {
        "perch": file_digest(PERCH_ONNX),
        "bn3":   file_digest(BN3_ONNX),
        "geo3":  file_digest(GEO3_ONNX),
    }
    factories = {
        "perch": lambda: ort.InferenceSession(str(PERCH_ONNX), providers=providers),
        "bn3":   lambda: ort.InferenceSession(str(BN3_ONNX), providers=providers),
        "geo3":  lambda: ort.InferenceSession(str(GEO3_ONNX), providers=["CPUExecutionProvider"]),
    }
    if USE_BIRDCODE and BC_DIR is not None:
        model_ids["birdcode"] = ["avex", "EarthSpeciesProject/sed-birdcode"]
        factories["birdcode"] = lambda: BirdCodeAdapter("avex", BC_DIR, device=DEVICE)

    LABELS_DIR = SAVE_ROOT / f"labels_{MODO}"
    LABELS_DIR.mkdir(parents=True, exist_ok=True)
    train_records, test_records = [], []

    for site, continent in ALL_SITES.items():
        lat, lon = site_coords[site]
        wav_by_low = {w.stem.lower(): w for w in SITE_AUDIO_DIRS[site]}
        stems = [s for s in sorted(ann_by_site[site]) if s in wav_by_low]
        if MAX_WAVS_PER_SITE is not None:
            stems = stems[:MAX_WAVS_PER_SITE]
        print(f"\\nExtrayendo {site} ({continent}): {len(stems)} grabaciones...")
        for stem in tqdm(stems, desc=site):
            wav, sr = sf.read(str(wav_by_low[stem]), dtype="float32", always_2d=True)
            wav = wav.mean(axis=1)
            if sr != SR:
                d = gcd(sr, SR)
                wav = resample_poly(wav, SR // d, sr // d).astype("float32")
            cache_path = extract_recording(
                wav, catalog, CACHE_DIR, factories, model_ids, lat, lon,
                hop=1.5, bn3_window_sec=float(BN3_WINDOW_SEC), batch_size=BATCH_EXTRACT, block=128,
            )
            grid = np.load(cache_path / "grid.npz")
            starts_s = grid["starts"].astype("float32") / SR
            ends_s = grid["ends"].astype("float32") / SR
            loc_boxes = {col_to_loc[cid]: bl for cid, bl in ann_by_site[site][stem].items() if cid in col_to_loc}
            loc_boxes, _ = clean_boxes(loc_boxes)
            y_mat = label_windows_from_boxes(starts_s, ends_s, loc_boxes, len(FROZEN_COLS), adaptive=True).astype("float32")
            lbl_path = LABELS_DIR / f"{site}_{stem}.npy"
            np.save(lbl_path, y_mat)
            entry = {
                "site": site,
                "continent": continent,
                "stem": stem,
                "cache": str(cache_path),
                "labels": str(lbl_path),
                "boxes": {str(k): v for k, v in loc_boxes.items()},
            }
            if site in TRAIN_SITES:
                train_records.append(entry)
            else:
                test_records.append(entry)

    DATASET_JSON.write_text(json.dumps({
        "columns": FROZEN_COLS,
        "records": [{"site": r["site"], "continent": r["continent"], "cache": r["cache"], "labels": r["labels"]} for r in train_records],
    }, indent=2), encoding="utf-8")
    TEST_RECORDS_JSON = SAVE_ROOT / f"test_records_v12_{MODO}.json"
    TEST_RECORDS_JSON.write_text(json.dumps({
        "columns": FROZEN_COLS,
        "records": test_records,
    }, indent=2), encoding="utf-8")
    print(f"\\nExtracción lista: {len(train_records)} grabaciones de entrenamiento | {len(test_records)} de prueba reservada.")
"""
        ),
        md(
            """## Paso 6 · Entrenar **Mori v12** (validación cruzada anidada sin fuga)

Ejecuta `scripts/v12/train_v12_oof.py` sobre los 6 sitios de desarrollo (`TRAIN_SITES`), entrenando calibración OOF por experto, compuerta contextual + TCN/BiGRU residual, cabeza de presencia OOF y adaptación no supervisada acotada. El checkpoint final queda guardado en Google Drive como `mori-v12-p1.pt`.
"""
        ),
        code(
            """import json, os, subprocess, sys

_folds = globals().get("FOLDS", 3 if MODO == "piloto" else 5)
_inner = globals().get("INNER_FOLDS", 2 if MODO == "piloto" else 3)
_protos = globals().get("PROTOCOLS", ["site"] if MODO == "piloto" else ["site", "continent"])
_batch = globals().get("BATCH_TRAIN", 512)
_epochs = globals().get("EPOCHS", 6 if MODO == "piloto" else 8)
_seeds = globals().get("SEEDS", [7] if MODO == "piloto" else [7, 19, 42])

cmd = [
    sys.executable, "-u", str(REPO_DIR / "scripts/v12/train_v12_oof.py"),
    str(DATASET_JSON), str(TRAIN_OUT),
    "--device", DEVICE,
    "--epochs", str(_epochs),
    "--folds", str(_folds),
    "--inner-folds", str(_inner),
    "--batch", str(_batch),
    "--protocols", *_protos,
    "--seeds", *[str(s) for s in _seeds],
]
print("Ejecutando:", " ".join(cmd), flush=True)
env = dict(os.environ, PYTHONUNBUFFERED="1")
proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, env=env)
for line in proc.stdout:
    print(line, end="", flush=True)
ret = proc.wait()
if ret != 0:
    raise subprocess.CalledProcessError(ret, cmd)

manifest = json.loads((TRAIN_OUT / "manifest.json").read_text(encoding="utf-8"))
print("\\n=== Resumen de entrenamiento OOF Mori v12 ===")
print("Preset ganador en validación OOF:", manifest["selected_preset"])
print("NLL de validación por preset:", manifest["validation_nll"])
print("Checkpoint guardado en:", TRAIN_OUT / "mori-v12-p1.pt")
"""
        ),
        md(
            """## Paso 7 · Evaluación real en los 5 sitios reservados (Perch vs BirdNET+ vs v9 vs v11 vs **Mori v12**)

Evalúa todos los modelos **en igualdad de condiciones (3 vistas TTA)** sobre los 5 sitios reservados (`DEVA`, `BMT`, `DONG`, `BOLIN`, `BUR`) usando el evaluador P0 corregido (AP macro, AP micro, `R@P75` y `R@P80` sin romper empates, `WinF1`, `Event-F1` bipartito con `IoU>=0.30`, Brier, ECE y especies ausentes biológicas).
"""
        ),
        code(
            """import json
import numpy as np
from avescopio.p0_core import geo_logodds_delta, fuse_noisy_or_np, sigmoid_np
from scripts.v9.eval_utils_v9 import apply_bayesian_geo_logodds, acoustic_gated_temporal_v9
from scripts.v11.exp1_2_moe_hierarchical_v11 import full_field_metrics
from scripts.v12.extract_v12_features import load_cache
from scripts.v12.train_v12_oof import predict_site

v11_params = json.loads((REPO_DIR / "models/sota-v11/v11_fusion_params.json").read_text(encoding="utf-8"))
CKPT_V12 = TRAIN_OUT / "mori-v12-p1.pt"
_use_cached_eval = False
if "test_records" not in globals() or not test_records:
    _tr_path = SAVE_ROOT / f"test_records_v12_{MODO}.json"
    if _tr_path.exists():
        _tr_obj = json.loads(_tr_path.read_text(encoding="utf-8"))
        FROZEN_COLS = _tr_obj["columns"]
        test_records = _tr_obj["records"]
    else:
        _use_cached_eval = True

if _use_cached_eval:
    from scripts.v12.eval_v12_cached_sites import evaluate_cached_sites
    summary = evaluate_cached_sites(SAVE_ROOT, modo=MODO, device=DEVICE)
else:
    site_reports = {}
    models_order = [
        "Perch 2.0 (3-view TTA)",
        "BirdNET+ V3.0 (3-view TTA)",
        "v9 Dual Lineal (3-view TTA)",
        "v11 Noisy-OR (3-view TTA)",
        "Mori v12 (inductive)",
        "Mori v12 (adaptive)",
    ]

    for site in TEST_SITES:
        s_recs = [r for r in test_records if r["site"] == site]
        if not s_recs:
            continue
        starts_l, ends_l, boxes_l = [], [], []
        preds_by_model = {m: [] for m in models_order}

        # Predicciones de Mori v12 (inductivo y adaptativo) sobre el sitio completo
        v12_rows = [{"site": site, "cache": r["cache"]} for r in s_recs]
        preds_by_model["Mori v12 (inductive)"] = predict_site(v12_rows, CKPT_V12, device=DEVICE, preset="inductive")
        preds_by_model["Mori v12 (adaptive)"]  = predict_site(v12_rows, CKPT_V12, device=DEVICE, preset="adaptive")

        # Baselines P0 con TTA equiparada sobre exactamente los mismos cachés y columnas
        for r in s_recs:
            d = load_cache(r["cache"], FROZEN_COLS)
            sil = d["silent"].astype(bool)
            occ = np.where(d["has_geo3"], d["occurrence"], 0.5).astype("float32")
            has_p = d["coverage"][:, 0].astype(bool)
            zp = d["logits"][:, :, 0]
            zb = d["logits"][:, :, 1]
            starts_l.append(d["starts"].astype("float32") / SR)
            ends_l.append(d["ends"].astype("float32") / SR)
            boxes_l.append({int(k): v for k, v in r["boxes"].items()})

            p_p2 = acoustic_gated_temporal_v9(apply_bayesian_geo_logodds(zp, occ, lam=0.45, pi_ref=0.50), sil); p_p2[sil] = 0.0
            p_b3 = acoustic_gated_temporal_v9(apply_bayesian_geo_logodds(zb, occ, lam=0.45, pi_ref=0.50), sil); p_b3[sil] = 0.0
            z9 = np.where(has_p[None, :], 0.45 * zp + 0.70 * zb, zb)
            p_v9 = acoustic_gated_temporal_v9(apply_bayesian_geo_logodds(z9, occ, lam=0.45, pi_ref=0.50), sil); p_v9[sil] = 0.0
            gd = geo_logodds_delta(occ, pi_ref=0.50, clip_val=3.0)
            z11 = fuse_noisy_or_np(zb, zp, has_p, gd, v11_params)
            p_v11 = acoustic_gated_temporal_v9(z11, sil); p_v11[sil] = 0.0

            preds_by_model["Perch 2.0 (3-view TTA)"].append(p_p2)
            preds_by_model["BirdNET+ V3.0 (3-view TTA)"].append(p_b3)
            preds_by_model["v9 Dual Lineal (3-view TTA)"].append(p_v9)
            preds_by_model["v11 Noisy-OR (3-view TTA)"].append(p_v11)

        site_reports[site] = {
            m: full_field_metrics(preds_by_model[m], starts_l, ends_l, boxes_l, len(FROZEN_COLS), th=0.50, adaptive=True)
            for m in models_order
        }
        print(f"\\n=== {site} ({TEST_SITES[site]}, {len(s_recs)} wavs) ===")
        print(f"{'Modelo':28s} | {'AP>=3':>6s} {'uAP':>6s} {'R@75':>6s} {'R@80':>6s} | {'WinF1':>6s} {'EvIoU3':>6s} {'Brier':>7s} {'Aus':>4s}")
        for m in models_order:
            v = site_reports[site][m]
            print(f"{m:28s} | {v['macro_ap_ge3']:6.4f} {v['ap_micro']:6.4f} {v['r_at_p75']:6.4f} {v['r_at_p80']:6.4f} | "
                  f"{v['win_f1']:6.4f} {v['event_f1_iou03']:6.4f} {v['brier']:7.5f} {v['absent_species_false']:4d}")

    # Resumen promedio 5 sitios
    print("\\n================ RESUMEN GLOBAL 5 SITIOS RESERVADOS (TTA EQUIPARADA) ================")
    print(f"{'Modelo':28s} | {'AP>=3':>6s} {'uAP':>6s} {'R@75':>6s} {'R@80':>6s} | {'WinF1':>6s} {'EvIoU3':>6s} {'Brier':>7s} {'AusTot':>6s}")
    summary = {}
    for m in models_order:
        ms = [site_reports[s][m] for s in site_reports]
        summary[m] = {
            "mean_ap_ge3": round(float(np.mean([x["macro_ap_ge3"] for x in ms])), 4),
            "mean_ap_micro": round(float(np.mean([x["ap_micro"] for x in ms])), 4),
            "mean_r75": round(float(np.mean([x["r_at_p75"] for x in ms])), 4),
            "mean_r80": round(float(np.mean([x["r_at_p80"] for x in ms])), 4),
            "mean_winf1": round(float(np.mean([x["win_f1"] for x in ms])), 4),
            "mean_ev_iou03": round(float(np.mean([x["event_f1_iou03"] for x in ms])), 4),
            "mean_brier": round(float(np.mean([x["brier"] for x in ms])), 5),
            "total_aus": int(sum(x["absent_species_false"] for x in ms)),
        }
        sm = summary[m]
        print(f"{m:28s} | {sm['mean_ap_ge3']:6.4f} {sm['mean_ap_micro']:6.4f} {sm['mean_r75']:6.4f} {sm['mean_r80']:6.4f} | "
              f"{sm['mean_winf1']:6.4f} {sm['mean_ev_iou03']:6.4f} {sm['mean_brier']:7.5f} {sm['total_aus']:6d}")

    REP_PATH = TRAIN_OUT / f"report_v12_vs_baselines_{MODO}.json"
    REP_PATH.write_text(json.dumps({"modo": MODO, "use_birdcode": USE_BIRDCODE, "sites": site_reports, "summary": summary}, indent=2), encoding="utf-8")
    print(f"\\nReporte completo guardado en: {REP_PATH}")
"""
        ),
    ]

    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "colab": {
                "name": "Mori_v12_Colab_Pipeline.ipynb",
                "provenance": [],
                "gpuType": "L4",
            },
            "kernelspec": {
                "name": "python3",
                "display_name": "Python 3",
            },
            "language_info": {
                "name": "python",
            },
            "accelerator": "GPU",
        },
        "cells": cells,
    }


def main():
    nb = build_notebook()
    # Validate syntax of every Python code cell (ignoring Colab '!' magic lines)
    for idx, cell in enumerate(nb["cells"]):
        if cell["cell_type"] != "code":
            continue
        src = "".join(line if not line.lstrip().startswith("!") else "\n" for line in cell["source"])
        ast.parse(src, filename=f"cell_{idx}")

    OUT_NB.parent.mkdir(parents=True, exist_ok=True)
    OUT_NB.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"Generado y verificado ({len(nb['cells'])} celdas): {OUT_NB} ({OUT_NB.stat().st_size/1024:.1f} KB)")


if __name__ == "__main__":
    main()
