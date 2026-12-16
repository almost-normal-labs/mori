"""Genera un notebook nuevo y limpio para la corrida definitiva de Mori v12 (modo completo):
    notebooks/Mori_v12_Completo.ipynb

Reutiliza automáticamente los modelos y el caché de features ya guardados en Google Drive
(`MyDrive/Mori_v12_Colab/`), descarga el resto de WABAD v4 con pausas y reintentos,
entrena Mori v12 con calibración justa + 3 semillas + validación cruzada por sitio y continente,
evalúa los 5 sitios reservados completos y opcionalmente envía aviso automático por webhook.
"""
import ast
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT_NB = ROOT / "notebooks" / "Mori_v12_Completo.ipynb"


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
            """# mori. v12 — Entrenamiento Completo y Evaluación Oficial (5 Continentes)

Notebook limpio para la corrida definitiva de **Mori v12** sobre **todos los audios de WABAD v4**.

- **Reutiliza tu Google Drive (`Mori_v12_Colab/`):** no vuelve a descargar los modelos ni a procesar audios que ya estén en `feature_cache/`.
- **Recomendación:** usa GPU **L4** o **A100** (*Entorno de ejecución → Cambiar tipo de entorno de ejecución → GPU*).
- **Cómo correrlo:** pega opcionalmente tu `WEBHOOK_URL` en el Paso 1 y dale **Entorno de ejecución → Ejecutar todo**.
"""
        ),
        md("## Paso 1 · Configuración"),
        code(
            """#@title Parámetros de la corrida definitiva { display-mode: "form" }
MODO = "completo"  #@param ["completo", "piloto"]
DRIVE_FOLDER = "Mori_v12_Colab"  #@param {type:"string"}
WEBHOOK_URL = ""  #@param {type:"string"}
USE_BIRDCODE = False  #@param {type:"boolean"}

MAX_WAVS_PER_SITE = None if MODO == "completo" else 12
EPOCHS = 8 if MODO == "completo" else 10
FOLDS = 5 if MODO == "completo" else 3
INNER_FOLDS = 2
PROTOCOLS = ["site", "continent"] if MODO == "completo" else ["site"]
SEEDS = [7, 19, 42]
BATCH_EXTRACT = 24
BATCH_TRAIN = 512

# 6 sitios de desarrollo (Américas + Hawái -> 3 continentes)
TRAIN_SITES = {
    "ARD":   "SA",  # Argentina
    "DUNAS": "SA",  # Brasil
    "SPMCO": "SA",  # Colombia
    "CRUZ":  "NA",  # Costa Rica
    "CB":    "NA",  # Canadá
    "PUUL":  "OC",  # Hawái
}

# 5 sitios reservados de prueba (nunca entran al entrenamiento)
TEST_SITES = {
    "DEVA":  "OC",  # Nueva Caledonia
    "BMT":   "SA",  # Pantanal, Brasil
    "DONG":  "AS",  # Vietnam
    "BOLIN": "EU",  # Doñana, España
    "BUR":   "AF",  # Burkina Faso
}

print(f"Modo={MODO} | epochs={EPOCHS} | folds={FOLDS}/{INNER_FOLDS} | protocols={PROTOCOLS} | seeds={SEEDS} | webhook={'SI' if WEBHOOK_URL.strip() else 'NO'}")
"""
        ),
        md("## Paso 2 · GPU, Google Drive y repositorio `mori.`"),
        code(
            """import os, pathlib, subprocess, sys, torch
from google.colab import drive

subprocess.run(["nvidia-smi"], check=False)
subprocess.run(
    [sys.executable, "-m", "pip", "-q", "install", "--upgrade",
     "onnxruntime-gpu", "soundfile", "scipy", "scikit-learn", "tqdm", "huggingface_hub"],
    check=True,
)
if USE_BIRDCODE:
    subprocess.run(
        [sys.executable, "-m", "pip", "-q", "install", "--upgrade",
         "git+https://github.com/earthspecies/sound-event-detection.git"],
        check=False,
    )

drive.mount("/content/drive")

REPO_DIR = pathlib.Path("/content/mori")
if not REPO_DIR.exists():
    subprocess.run(["git", "clone", "--depth", "1", "https://github.com/almost-normal-labs/mori.git", str(REPO_DIR)], check=True)
else:
    subprocess.run(["git", "-C", str(REPO_DIR), "pull", "--ff-only"], check=True)

if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

SAVE_ROOT = pathlib.Path("/content/drive/MyDrive") / DRIVE_FOLDER
WORK_DIR = pathlib.Path("/content/mori_v12_work")
MODELS_DIR = SAVE_ROOT / "models"
WABAD_META_DIR = SAVE_ROOT / "wabad_meta"
WABAD_DIR = WORK_DIR / "wabad"
CACHE_DIR = SAVE_ROOT / "feature_cache"
LABELS_DIR = SAVE_ROOT / f"labels_{MODO}"
TRAIN_OUT = SAVE_ROOT / f"train_v12_{MODO}"
DATASET_JSON = SAVE_ROOT / f"dataset_v12_{MODO}.json"
TEST_RECORDS_JSON = SAVE_ROOT / f"test_records_v12_{MODO}.json"

for d in (SAVE_ROOT, WORK_DIR, MODELS_DIR, WABAD_META_DIR, WABAD_DIR, CACHE_DIR, LABELS_DIR, TRAIN_OUT):
    d.mkdir(parents=True, exist_ok=True)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
GPU_NAME = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
print(f"GPU: {GPU_NAME} ({DEVICE}) | Respaldo Drive: {SAVE_ROOT}")
"""
        ),
        md("## Paso 3 · Verificar modelos base en Drive (Perch 2.0 + BirdNET+ V3.0 + GeoModel)"),
        code(
            """import hashlib, subprocess, time, zipfile

def verify_hash(path, alg, expected):
    h = hashlib.new(alg)
    with open(path, "rb") as f:
        for ch in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(ch)
    got = h.hexdigest()
    assert got == expected, f"{alg} mismatch en {path.name}: {got} != {expected}"

def download_verified(url, dst, alg=None, expected=None, retries=6):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and dst.stat().st_size > 0:
        if alg is None:
            print(f"OK (caché) {dst.name} ({dst.stat().st_size/1e6:.1f} MB)")
            return dst
        try:
            verify_hash(dst, alg, expected)
            print(f"OK (caché verificado) {dst.name} ({dst.stat().st_size/1e6:.1f} MB)")
            return dst
        except AssertionError:
            dst.unlink()
    part = dst.with_suffix(dst.suffix + ".part")
    for attempt in range(1, retries + 1):
        print(f"Descargando {dst.name} (intento {attempt}/{retries})...", flush=True)
        res = subprocess.run(
            ["curl", "-fL", "-sS", "--retry", "3", "--retry-delay", "5", "-o", str(part), url],
            check=False,
        )
        if res.returncode == 0 and part.exists() and part.stat().st_size > 0:
            if alg is not None:
                verify_hash(part, alg, expected)
            part.replace(dst)
            print(f"OK {dst.name} ({dst.stat().st_size/1e6:.1f} MB)")
            return dst
        wait = min(60, 5 * (2 ** (attempt - 1)))
        print(f"  Respuesta HTTP temporal (código {res.returncode}), reintentando en {wait}s...", flush=True)
        time.sleep(wait)
    raise RuntimeError(f"No se pudo descargar {url}")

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
print("Todos los modelos base verificados y listos.")
"""
        ),
        md("## Paso 4 · Descargar WABAD v4 y extraer features (salta automáticamente lo ya cacheado)"),
        code(
            """import collections, csv, json, pathlib, time, zipfile
from math import gcd
from urllib.parse import quote
import numpy as np
import onnxruntime as ort
import soundfile as sf
from scipy.signal import resample_poly
from tqdm.auto import tqdm

from avescopio.p0_core import geo_annual_occurrence
from avescopio.v12_model import taxon_key
from scripts.v9.eval_utils_v9 import label_windows_from_boxes
from scripts.v11.exp1_2_moe_hierarchical_v11 import clean_boxes
from scripts.v12.build_v12_catalog import reconcile_v12_catalog
from scripts.v12.birdcode_adapter import SR
from scripts.v12.extract_v12_features import extract_recording, file_digest

ALL_SITES = {**TRAIN_SITES, **TEST_SITES}

if DATASET_JSON.exists() and TEST_RECORDS_JSON.exists():
    _ds = json.loads(DATASET_JSON.read_text(encoding="utf-8"))
    _tr = json.loads(TEST_RECORDS_JSON.read_text(encoding="utf-8"))
    FROZEN_COLS = _ds["columns"]
    train_records = _ds["records"]
    test_records = _tr["records"]
    print(f"OK (todo en Drive): {len(train_records)} entrenamiento | {len(test_records)} prueba reservada. Saltando extracción.")
else:
    # 1. Catálogo canónico v12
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
    catalog = reconcile_v12_catalog(perch_labels, bn3_rows, [], geo3_map, synonyms)
    (SAVE_ROOT / "v12_canonical_catalog.json").write_text(json.dumps(catalog, ensure_ascii=False), encoding="utf-8")
    print(f"Catálogo canónico v12 listo: {len(catalog):,} taxones")

    # 2. Metadatos y audios de WABAD v4 (Zenodo 20513304)
    ZENODO_WABAD = "https://zenodo.org/api/records/20513304/files"
    META_CSV = download_verified(f"{ZENODO_WABAD}/Metadata.csv/content", WABAD_META_DIR / "Metadata.csv")
    time.sleep(1.5)
    ANN_CSV  = download_verified(f"{ZENODO_WABAD}/{quote('Pooled annotations.csv')}/content", WABAD_META_DIR / "Pooled annotations.csv")

    SITE_AUDIO_DIRS = {}
    for site in ALL_SITES:
        sdir = WABAD_DIR / site
        wavs = sorted(list(sdir.rglob("*.wav")) + list(sdir.rglob("*.WAV")) + list(sdir.rglob("*.flac")))
        if not wavs:
            time.sleep(2.0)
            zpath = download_verified(f"{ZENODO_WABAD}/{site}.zip/content", WABAD_DIR / f"{site}.zip")
            sdir.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(zpath) as zf:
                zf.extractall(sdir)
            zpath.unlink(missing_ok=True)  # Libera disco local tras descomprimir
            wavs = sorted(list(sdir.rglob("*.wav")) + list(sdir.rglob("*.WAV")) + list(sdir.rglob("*.flac")))
        SITE_AUDIO_DIRS[site] = wavs
        print(f"  {site:6s} ({ALL_SITES[site]}): {len(wavs)} audios")

    # 3. Coordenadas, anotaciones y columnas congeladas (sin mirar etiquetas de TEST_SITES!)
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

    train_ann_ids = set()
    for st in TRAIN_SITES:
        for d in ann_by_site[st].values():
            train_ann_ids.update(d.keys())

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

    FROZEN_COLS = sorted(train_ann_ids | geo_union)
    if len(FROZEN_COLS) > 1500:
        rest = [c for c in FROZEN_COLS if c not in train_ann_ids]
        FROZEN_COLS = sorted(list(train_ann_ids) + rest[:max(0, 1500 - len(train_ann_ids))])
    col_to_loc = {cid: i for i, cid in enumerate(FROZEN_COLS)}
    print(f"Columnas congeladas: {len(FROZEN_COLS)} especies")

    # 4. Extracción en GPU (salta automáticamente cualquier audio ya presente en feature_cache/)
    providers = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in ort.get_available_providers()]
    model_ids = {"perch": file_digest(PERCH_ONNX), "bn3": file_digest(BN3_ONNX), "geo3": file_digest(GEO3_ONNX)}
    factories = {
        "perch": lambda: ort.InferenceSession(str(PERCH_ONNX), providers=providers),
        "bn3":   lambda: ort.InferenceSession(str(BN3_ONNX), providers=providers),
        "geo3":  lambda: ort.InferenceSession(str(GEO3_ONNX), providers=["CPUExecutionProvider"]),
    }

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
                hop=1.5, bn3_window_sec=3.0, batch_size=BATCH_EXTRACT, block=128,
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
                "site": site, "continent": continent, "stem": stem,
                "cache": str(cache_path), "labels": str(lbl_path),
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
    TEST_RECORDS_JSON.write_text(json.dumps({"columns": FROZEN_COLS, "records": test_records}, indent=2), encoding="utf-8")
    print(f"\\nListo: {len(train_records)} grabaciones de entrenamiento | {len(test_records)} de prueba reservada.")
"""
        ),
        md("## Paso 5 · Entrenar **Mori v12** definitivo (calibración justa + 3 semillas + OOF sitio y continente)"),
        code(
            """import json, os, subprocess, sys

cmd = [
    sys.executable, "-u", str(REPO_DIR / "scripts/v12/train_v12_oof.py"),
    str(DATASET_JSON), str(TRAIN_OUT),
    "--device", DEVICE,
    "--epochs", str(EPOCHS),
    "--folds", str(FOLDS),
    "--inner-folds", str(INNER_FOLDS),
    "--batch", str(BATCH_TRAIN),
    "--protocols", *PROTOCOLS,
    "--seeds", *[str(s) for s in SEEDS],
]
print("Ejecutando:", " ".join(cmd), flush=True)
proc = subprocess.Popen(
    cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
    env=dict(os.environ, PYTHONUNBUFFERED="1"),
)
for line in proc.stdout:
    print(line, end="", flush=True)
if proc.wait() != 0:
    raise RuntimeError("Falló el entrenamiento de Mori v12")

manifest = json.loads((TRAIN_OUT / "manifest.json").read_text(encoding="utf-8"))
print("\\n=== Entrenamiento Mori v12 completado ===")
print("Preset ganador OOF:", manifest["selected_preset"])
print("NLL validación:", manifest["validation_nll"])
print("Checkpoint final:", TRAIN_OUT / "mori-v12-p1.pt")
"""
        ),
        md("## Paso 6 · Evaluación oficial en los 5 sitios reservados completos + aviso automático"),
        code(
            """import json, urllib.request
import numpy as np
from avescopio.p0_core import geo_logodds_delta, fuse_noisy_or_np
from scripts.v9.eval_utils_v9 import apply_bayesian_geo_logodds, acoustic_gated_temporal_v9
from scripts.v11.exp1_2_moe_hierarchical_v11 import full_field_metrics
from scripts.v12.birdcode_adapter import SR
from scripts.v12.extract_v12_features import load_cache
from scripts.v12.train_v12_oof import predict_site

_tr = json.loads(TEST_RECORDS_JSON.read_text(encoding="utf-8"))
FROZEN_COLS = _tr["columns"]
test_records = _tr["records"]
v11_params = json.loads((REPO_DIR / "models/sota-v11/v11_fusion_params.json").read_text(encoding="utf-8"))
CKPT_V12 = TRAIN_OUT / "mori-v12-p1.pt"

models_order = [
    "Perch 2.0 (3-view TTA)",
    "BirdNET+ V3.0 (3-view TTA)",
    "v9 Dual Lineal (3-view TTA)",
    "v11 Noisy-OR (3-view TTA)",
    "Mori v12 (inductive)",
    "Mori v12 (adaptive)",
]

site_reports = {}
for site in TEST_SITES:
    s_recs = [r for r in test_records if r["site"] == site]
    if not s_recs:
        continue
    starts_l, ends_l, boxes_l = [], [], []
    preds_by_model = {m: [] for m in models_order}

    v12_rows = [{"site": site, "cache": r["cache"]} for r in s_recs]
    preds_by_model["Mori v12 (inductive)"] = predict_site(v12_rows, CKPT_V12, device=DEVICE, preset="inductive")
    preds_by_model["Mori v12 (adaptive)"]  = predict_site(v12_rows, CKPT_V12, device=DEVICE, preset="adaptive")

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
    print(f"{'Modelo':28s} | {'AP>=3':>6s} {'uAP':>6s} {'R@75':>6s} {'R@80':>6s} | {'WinF1':>6s} {'EvIoU3':>6s} {'RecAP':>6s} {'Brier':>7s} {'Aus':>4s}")
    for m in models_order:
        v = site_reports[site][m]
        print(f"{m:28s} | {v['macro_ap_ge3']:6.4f} {v['ap_micro']:6.4f} {v['r_at_p75']:6.4f} {v['r_at_p80']:6.4f} | "
              f"{v['win_f1']:6.4f} {v['event_f1_iou03']:6.4f} {v['rec_sp_ap']:6.4f} {v['brier']:7.5f} {v['absent_species_false']:4d}")

print("\\n================ RESUMEN GLOBAL 5 SITIOS RESERVADOS COMPLETOS (TTA EQUIPARADA) ================")
print(f"{'Modelo':28s} | {'AP>=3':>6s} {'uAP':>6s} {'R@75':>6s} {'R@80':>6s} | {'WinF1':>6s} {'EvIoU3':>6s} {'RecAP':>6s} {'Brier':>7s} {'AusTot':>6s}")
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
        "mean_rec_ap": round(float(np.mean([x["rec_sp_ap"] for x in ms])), 4),
        "mean_brier": round(float(np.mean([x["brier"] for x in ms])), 5),
        "total_aus": int(sum(x["absent_species_false"] for x in ms)),
    }
    sm = summary[m]
    print(f"{m:28s} | {sm['mean_ap_ge3']:6.4f} {sm['mean_ap_micro']:6.4f} {sm['mean_r75']:6.4f} {sm['mean_r80']:6.4f} | "
          f"{sm['mean_winf1']:6.4f} {sm['mean_ev_iou03']:6.4f} {sm['mean_rec_ap']:6.4f} {sm['mean_brier']:7.5f} {sm['total_aus']:6d}")

REP_PATH = TRAIN_OUT / f"report_v12_vs_baselines_{MODO}.json"
REP_PATH.write_text(json.dumps({"modo": MODO, "sites": site_reports, "summary": summary}, indent=2), encoding="utf-8")
print(f"\\nReporte oficial guardado en: {REP_PATH}")

if WEBHOOK_URL.strip():
    payload = json.dumps({"modo": MODO, "summary": summary, "sites": site_reports}).encode("utf-8")
    req = urllib.request.Request(
        WEBHOOK_URL.strip(), data=payload,
        headers={"Content-Type": "application/json"}, method="POST",
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        print("Aviso automático enviado:", resp.status)
"""
        ),
    ]

    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "colab": {
                "name": "Mori_v12_Completo.ipynb",
                "provenance": [],
                "gpuType": "L4",
            },
            "kernelspec": {"name": "python3", "display_name": "Python 3"},
            "language_info": {"name": "python"},
            "accelerator": "GPU",
        },
        "cells": cells,
    }


def main():
    nb = build_notebook()
    for idx, cell in enumerate(nb["cells"]):
        if cell["cell_type"] != "code":
            continue
        ast.parse("".join(cell["source"]), filename=f"cell_{idx}")
    OUT_NB.parent.mkdir(parents=True, exist_ok=True)
    OUT_NB.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"Generado y verificado ({len(nb['cells'])} celdas): {OUT_NB} ({OUT_NB.stat().st_size/1024:.1f} KB)")


if __name__ == "__main__":
    main()
