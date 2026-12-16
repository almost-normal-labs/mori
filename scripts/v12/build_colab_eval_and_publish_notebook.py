"""Genera el notebook de Colab para evaluar el paquete offline Global Dual INT8 + Mori v12
sobre los 5 sitios reservados de WABAD v4 (5.48 h, igual TTA) y dejarlo listo para
publicar en Hugging Face / Zenodo:

    notebooks/Mori_v12_Global_Dual_Eval_And_Publish.ipynb
"""
import ast
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT_NB = ROOT / "notebooks" / "Mori_v12_Global_Dual_Eval_And_Publish.ipynb"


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
            """# mori. v12 Global Dual INT8 (182 MB) — Benchmark Oficial (5 Continentes) + Paquete Hugging Face / Zenodo

Evalúa el paquete real **Global Dual INT8 + Mori v12 ONNX (`182.43 MB`, 11,377 especies)** que ya compilaste en Google Drive:
1. Descarga solo los **5 sitios reservados** de WABAD v4 (`DEVA`, `BMT`, `DONG`, `BOLIN`, `BUR`, `5.48 h`).
2. Extrae features usando **directamente los 3 ONNX cuantizados del paquete** (`Perch INT8` + `BN3 INT8` + `Geomodel FP16`) con la misma **TTA de 3 vistas** que el reporte oficial de PC (`~760 MB`).
3. Corre inferencia con la cabeza standalone **`mori-v12-temporal-fp16.onnx` + `mori-v12-presence.onnx`** (sin PyTorch).
4. Genera `report_v12_global_dual_int8.json`, `SHA256SUMS.txt`, `README.md` (Model Card lista para Hugging Face / Zenodo) y actualiza `mori-v12-global-dual-int8.zip` en Drive.
5. Opcionalmente sube el paquete directo a **Hugging Face Hub** si activas `HF_UPLOAD`.

### Recomendación
- Activa **GPU** (*Entorno de ejecución → Cambiar tipo de entorno de ejecución → T4 / L4*) para extraer las 5.48 h en pocos minutos.
- Dale **Entorno de ejecución → Ejecutar todo**.
"""
        ),
        md("## Paso 1 · Configuración"),
        code(
            """#@title Parámetros de evaluación y publicación { display-mode: "form" }
DRIVE_FOLDER = "Mori_v12_Colab"  #@param {type:"string"}
PACK_TAG = "mori-v12-global-dual-int8"  #@param {type:"string"}
BATCH_EXTRACT = 24  #@param {type:"integer"}
HF_UPLOAD = False  #@param {type:"boolean"}
HF_REPO_ID = "almost-normal-labs/mori-v12-global-dual-int8"  #@param {type:"string"}
HF_TOKEN = ""  #@param {type:"string"}
NOTIFY_URL = "https://ntfy.sh/mori-v12-eval-7b3e9d4c1a8f5026ec91"  #@param {type:"string"}

TEST_SITES = {
    "DEVA":  "OC",  # Nueva Caledonia (0.50 h)
    "BMT":   "SA",  # Pantanal, Brasil (1.00 h)
    "DONG":  "AS",  # Vietnam (1.00 h)
    "BOLIN": "EU",  # Doñana, España (1.48 h)
    "BUR":   "AF",  # Burkina Faso (1.50 h)
}
print(f"Paquete: {PACK_TAG} | Sitios: {list(TEST_SITES)} | HF_UPLOAD={HF_UPLOAD}")
"""
        ),
        md("## Paso 2 · GPU, dependencias, Google Drive y repositorio `mori.`"),
        code(
            """import os, pathlib, shutil, subprocess, sys

has_gpu = subprocess.run(["nvidia-smi"], check=False).returncode == 0
ort_pkg = "onnxruntime-gpu" if has_gpu else "onnxruntime"
subprocess.run(
    [sys.executable, "-m", "pip", "-q", "install", "--upgrade",
     ort_pkg, "soundfile", "scipy", "scikit-learn", "numpy", "huggingface_hub"],
    check=True,
)

from google.colab import drive
drive.mount("/content/drive")

REPO_DIR = pathlib.Path("/content/mori")
if not REPO_DIR.exists():
    subprocess.run(
        ["git", "clone", "--depth", "1", "https://github.com/almost-normal-labs/mori.git", str(REPO_DIR)],
        check=True,
    )
else:
    subprocess.run(["git", "-C", str(REPO_DIR), "pull", "--ff-only"], check=True)

if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

SAVE_ROOT = pathlib.Path("/content/drive/MyDrive") / DRIVE_FOLDER
PACK_DIR = SAVE_ROOT / "mobile-packs" / PACK_TAG
assert PACK_DIR.exists(), f"No se encontró el paquete en {PACK_DIR}. Corre primero Mori_v12_Global_Dual_Pack.ipynb."

WORK_DIR = pathlib.Path("/content/mori_int8_eval")
WABAD_DIR = WORK_DIR / "wabad"
CACHE_DIR = WORK_DIR / "int8_feature_cache"
WABAD_META_DRIVE = SAVE_ROOT / "wabad_meta"
for d in (WORK_DIR, WABAD_DIR, CACHE_DIR):
    d.mkdir(parents=True, exist_ok=True)

print(f"GPU={'SI' if has_gpu else 'NO'} | Paquete: {PACK_DIR}")
"""
        ),
        md("## Paso 3 · Descargar los 5 sitios reservados de WABAD v4 (5.48 h)"),
        code(
            """import time, urllib.request, zipfile
from urllib.parse import quote

ZENODO_WEB = "https://zenodo.org/records/20513304/files"
ZENODO_API = "https://zenodo.org/api/records/20513304/files"
UA = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"

def find_in_drive(fname: str) -> pathlib.Path | None:
    for base in (WABAD_META_DRIVE, SAVE_ROOT):
        if base.exists():
            hits = list(base.rglob(fname))
            if hits and hits[0].stat().st_size > 0:
                return hits[0]
    return None

def download_zenodo(fname: str, dst: pathlib.Path, retries: int = 4):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and dst.stat().st_size > 0:
        print(f"  OK (caché local) {dst.name} ({dst.stat().st_size/1e6:.1f} MB)")
        return dst
    cached = find_in_drive(fname)
    if cached is not None:
        shutil.copy2(cached, dst)
        print(f"  OK (Drive) {dst.name} ({dst.stat().st_size/1e6:.1f} MB)")
        return dst
    q = quote(fname)
    urls = [f"{ZENODO_WEB}/{q}?download=1", f"{ZENODO_API}/{q}/content"]
    part = dst.with_suffix(dst.suffix + ".part")
    last_err = ""
    for attempt in range(1, retries + 1):
        for url in urls:
            print(f"  Descargando {fname} (intento {attempt}/{retries})...", flush=True)
            res = subprocess.run(
                ["curl", "-fL", "-sS", "-A", UA, "-w", " HTTP=%{http_code}", "--retry", "2", "--retry-delay", "2", "-o", str(part), url],
                capture_output=True, text=True, check=False,
            )
            if res.returncode == 0 and part.exists() and part.stat().st_size > 0:
                part.replace(dst)
                print(f"  OK {dst.name} ({dst.stat().st_size/1e6:.1f} MB)")
                return dst
            last_err = f"{res.stdout.strip()} {res.stderr.strip()}".strip()
            print(f"    Falló ({url}): {last_err}", flush=True)
            time.sleep(3)
        time.sleep(min(20, 4 * attempt))
    raise RuntimeError(f"No se pudo descargar {fname} desde Zenodo ({last_err}).")

for fname in ("Metadata.csv", "Pooled annotations.csv"):
    download_zenodo(fname, WABAD_DIR / fname)
    # Guardar copia en Drive para futuras corridas
    WABAD_META_DRIVE.mkdir(parents=True, exist_ok=True)
    if not (WABAD_META_DRIVE / fname).exists():
        shutil.copy2(WABAD_DIR / fname, WABAD_META_DRIVE / fname)

for site in TEST_SITES:
    sdir = WABAD_DIR / site
    wavs = sorted(list(sdir.rglob("*.wav")) + list(sdir.rglob("*.WAV")) + list(sdir.rglob("*.flac")))
    if wavs:
        print(f"  OK (extraído) {site:5s}: {len(wavs)} audios")
        continue
    zpath = download_zenodo(f"{site}.zip", WABAD_DIR / f"{site}.zip")
    sdir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zpath) as zf:
        zf.extractall(sdir)
    zpath.unlink(missing_ok=True)
    wavs = sorted(list(sdir.rglob("*.wav")) + list(sdir.rglob("*.WAV")) + list(sdir.rglob("*.flac")))
    print(f"  OK {site:5s}: {len(wavs)} audios")
"""
        ),
        md("## Paso 4 · Extraer features con los modelos INT8/FP16 del paquete de 182 MB (equal-TTA)"),
        code(
            """import collections, csv, json
from math import gcd
import numpy as np
import onnxruntime as ort
import soundfile as sf
from scipy.signal import resample_poly

from avescopio.p0_core import geo_annual_occurrence
from avescopio.v12_model import taxon_key
from scripts.v9.eval_utils_v9 import label_windows_from_boxes
from scripts.v11.exp1_2_moe_hierarchical_v11 import clean_boxes
from scripts.v12.birdcode_adapter import SR
from scripts.v12.extract_v12_features import extract_recording, file_digest

# 1. Construir catálogo remapeado al paquete (los 3 ONNX del paquete ya están podados a 11,377 taxones en orden 0..N-1)
labels_raw = json.loads((PACK_DIR / "labels_global.json").read_text(encoding="utf-8"))
pack_catalog = []
for i, row in enumerate(labels_raw):
    has_p = bool(row.get("has_perch", row.get("perch_idx", -1) >= 0))
    has_b = bool(row.get("has_bn3", row.get("bn3_idx", -1) >= 0))
    has_g = bool(row.get("has_geo3", row.get("geo3_idx", -1) >= 0))
    pack_catalog.append({
        "id": i,
        "scientific": row["scientific"],
        "perch_idx": [i] if has_p else [],
        "bn3_idx": [i] if has_b else [],
        "geo3_idx": i if has_g else -1,
        "has_perch": has_p,
        "has_bn3": has_b,
        "has_birdcode": False,
        "has_geo3": has_g,
        "indices": {
            "perch": [i] if has_p else [],
            "bn3": [i] if has_b else [],
            "birdcode": [],
            "geo3": [i] if has_g else [],
        },
    })

# 2. Leer coordenadas y anotaciones de WABAD v4
meta_rows = list(csv.DictReader((WABAD_DIR / "Metadata.csv").read_text(encoding="latin-1").splitlines()))
site_coords = {r["Site ID"].strip().rstrip("*"): (float(r["Latitude"]), float(r["Longitude"])) for r in meta_rows}
recon = json.loads((REPO_DIR / "models/sota-v11/taxonomic_reconciliation.json").read_text(encoding="utf-8"))
synonyms = dict(recon.get("synonyms_table", recon.get("synonyms", {}))) if isinstance(recon, dict) else {}
syn_low = {taxon_key(k): taxon_key(v) for k, v in synonyms.items() if isinstance(v, str)}
cat_by_key = {taxon_key(r["scientific"]): r["id"] for r in pack_catalog}

ann_by_site = collections.defaultdict(lambda: collections.defaultdict(lambda: collections.defaultdict(list)))
with (WABAD_DIR / "Pooled annotations.csv").open(encoding="latin-1") as f:
    for r in csv.DictReader(f):
        st = r["Site"].strip().rstrip("*")
        if st not in TEST_SITES:
            continue
        stem = pathlib.Path(r["Recording"].strip()).stem.lower()
        sp = taxon_key(r["Species"])
        cid = cat_by_key.get(sp, cat_by_key.get(syn_low.get(sp, ""), -1))
        if cid >= 0:
            ann_by_site[st][stem][cid].append((float(r["Begin_Time_(s)"]), float(r["End_Time_(s)"])))

# 3. Abrir los 3 modelos ONNX del paquete real (INT8/FP16)
perch_onnx = PACK_DIR / "avescopio-v11-perch-global-int8.onnx"
bn3_onnx = PACK_DIR / "avescopio-v11-bn3-global-int8.onnx"
geo_onnx = PACK_DIR / "avescopio-v11-geomodel-global-fp16.onnx"

avail = ort.get_available_providers()
provs = ["CUDAExecutionProvider", "CPUExecutionProvider"] if "CUDAExecutionProvider" in avail else ["CPUExecutionProvider"]
try:
    perch_sess = ort.InferenceSession(str(perch_onnx), providers=provs)
    _bn3_raw = ort.InferenceSession(str(bn3_onnx), providers=provs)
    print(f"Sesiones listas -> Perch: {perch_sess.get_providers()} | BN3: {_bn3_raw.get_providers()}")
except Exception as exc:
    print(f"[AVISO] CUDA ORT falló ({exc}), usando CPUExecutionProvider")
    perch_sess = ort.InferenceSession(str(perch_onnx), providers=["CPUExecutionProvider"])
    _bn3_raw = ort.InferenceSession(str(bn3_onnx), providers=["CPUExecutionProvider"])
geo_sess = ort.InferenceSession(str(geo_onnx), providers=["CPUExecutionProvider"])

# El BN3 podado expone ['predictions', 'logits', 'embeddings']; ocultamos 'logits' para que
# extract_recording tome 'embeddings' (1280-d) y no 'logits' (11377-d) como vector de embedding.
class _BN3TwoOutputs:
    def __init__(self, sess):
        self._s = sess
        self._outs = [o for o in sess.get_outputs() if o.name != "logits"]
    def get_inputs(self): return self._s.get_inputs()
    def get_outputs(self): return self._outs
    def run(self, out_names, feed): return self._s.run(out_names, feed)

bn3_sess = _BN3TwoOutputs(_bn3_raw)

# 4. Seleccionar columnas candidatas por sitio (Geomodel >= 0.01 + especies anotadas en el sitio)
g_in, g_out = geo_sess.get_inputs()[0].name, geo_sess.get_outputs()[0].name
has_g_all = np.array([r["has_geo3"] for r in pack_catalog], dtype=bool)
site_cols = {}
for st in TEST_SITES:
    lat, lon = site_coords[st]
    occ_y = geo_annual_occurrence(geo_sess, g_in, g_out, lat, lon, agg="max")
    geo_ids = set(np.flatnonzero(np.where(has_g_all, occ_y, 0.0) >= 0.01).tolist())
    ann_ids = set()
    for d in ann_by_site[st].values():
        ann_ids.update(d.keys())
    site_cols[st] = sorted(geo_ids | ann_ids)
    print(f"  {st:5s}: {len(site_cols[st]):4d} especies candidatas (geo={len(geo_ids)}, ann={len(ann_ids)})")

# 5. Extraer features equal-TTA con los modelos INT8 del paquete
model_ids = {"perch": file_digest(perch_onnx), "bn3": file_digest(bn3_onnx), "geo3": file_digest(geo_onnx)}
factories = {"perch": lambda: perch_sess, "bn3": lambda: bn3_sess, "geo3": lambda: geo_sess}

site_records = collections.defaultdict(list)
t_all = time.perf_counter()
for site, cont in TEST_SITES.items():
    lat, lon = site_coords[site]
    sdir = WABAD_DIR / site
    wavs = sorted(list(sdir.rglob("*.wav")) + list(sdir.rglob("*.WAV")) + list(sdir.rglob("*.flac")))
    wav_by_low = {w.stem.lower(): w for w in wavs}
    stems = [s for s in sorted(ann_by_site[site]) if s in wav_by_low]
    cols = site_cols[site]
    col_to_loc = {cid: idx for idx, cid in enumerate(cols)}
    t_site = time.perf_counter()
    print(f"\\n[{site} ({cont})] Extrayendo {len(stems)} grabaciones con el paquete INT8...", flush=True)
    for idx, stem in enumerate(stems, 1):
        wav, sr = sf.read(str(wav_by_low[stem]), dtype="float32", always_2d=True)
        wav = wav.mean(axis=1)
        if sr != SR:
            d = gcd(sr, SR)
            wav = resample_poly(wav, SR // d, sr // d).astype("float32")
        cache_path = extract_recording(
            wav, pack_catalog, CACHE_DIR, factories, model_ids, lat, lon,
            hop=1.5, bn3_window_sec=3.0, batch_size=BATCH_EXTRACT, block=128,
        )
        grid = np.load(cache_path / "grid.npz")
        starts_s = grid["starts"].astype("float32") / SR
        ends_s = grid["ends"].astype("float32") / SR
        loc_boxes = {col_to_loc[cid]: bl for cid, bl in ann_by_site[site][stem].items() if cid in col_to_loc}
        loc_boxes, _ = clean_boxes(loc_boxes)
        y_mat = label_windows_from_boxes(starts_s, ends_s, loc_boxes, len(cols), adaptive=True).astype("float32")
        site_records[site].append({"site": site, "stem": stem, "cache": cache_path, "y": y_mat})
        if idx % 10 == 0 or idx == len(stems):
            dt = time.perf_counter() - t_site
            print(f"  {site}: {idx}/{len(stems)} ({dt:.1f}s, {dt/idx:.2f}s/wav)", flush=True)

print(f"\\nExtracción INT8 completa en {(time.perf_counter()-t_all)/60:.1f} min.")
"""
        ),
        md("## Paso 5 · Evaluar Mori v12 standalone ONNX (zero-PyTorch) y comparar contra PC (~760 MB)"),
        code(
            """from avescopio.p0_core import sigmoid_np
from avescopio.v12_model import UnsupervisedSiteAdapter, apply_hierarchical_v12_np, temporal_blocks
from scripts.v12.eval_v12_cached_sites import eval_from_y_matrices
from scripts.v12.extract_v12_features import load_cache
from scripts.v12.train_v12_oof import _features, presence_inputs

# Cargar cabeza standalone ONNX del paquete + metadatos de calibración
rt_meta = json.loads((PACK_DIR / "mori-v12-runtime-meta.json").read_text(encoding="utf-8"))
sess_temporal = ort.InferenceSession(str(PACK_DIR / "mori-v12-temporal-fp16.onnx"), providers=provs)
sess_presence = ort.InferenceSession(str(PACK_DIR / "mori-v12-presence.onnx"), providers=["CPUExecutionProvider"])

cal = rt_meta["calibration"]
adapter_ref = float(rt_meta["adapter_reference"])
presets_cfg = rt_meta["presets"]

def predict_site_onnx(records, cols, preset_name="inductive", batch_cols=256):
    cal_site = {**cal, "groups": [0] * len(cols)}
    preds_raw = []
    for rec in records:
        r = load_cache(rec["cache"], cols)
        f = _features(r, cal_site)
        z = np.zeros(f.shape[:2], np.float32)
        for src, core, dst in temporal_blocks(len(f)):
            for j in range(0, f.shape[1], batch_cols):
                sl = slice(j, j + batch_cols)
                x = np.ascontiguousarray(f[src, sl].transpose(1, 0, 2), dtype=np.float32)
                logits = sess_temporal.run(["logits"], {"features": x})[0]
                z[dst, sl] = logits[:, core].T
        mask = f[..., 12:15].any(-1)
        local = sigmoid_np(np.where(f[..., 12:15], f[..., :3], -80.0).max(-1))
        preds_raw.append({
            "site": rec["site"], "z": z, "mask": mask,
            "presence": presence_inputs(z, f, r),
            "local": local, "diff": f[..., 9:12].max(-1), "snr": f[:, 0, 23].copy(),
        })

    track, strength = presets_cfg[preset_name]
    adapter = UnsupervisedSiteAdapter(track, adapter_ref, strength)
    for r in preds_raw:
        active = r["mask"].any(0)
        valid = r["mask"].any(1)
        if active.any():
            zv = r["z"][valid][:, active]
            adapter.update(r["site"], zv, r["diff"][r["mask"]], r["snr"][valid], (zv > 0).mean(1))

    scores = []
    for r in preds_raw:
        q_logits = sess_presence.run(["presence_logits"], {"presence_features": r["presence"].astype(np.float32)})[0]
        q = sigmoid_np(q_logits)
        base = r["z"] + adapter.delta
        gate = r["local"] * np.where(q > 0.5, adapter.rescue_scale, 1.0)
        z_dec = apply_hierarchical_v12_np(base, q, gate, strict_no_new_species=True, silent=~r["mask"].any(1))
        scores.append(np.where(r["mask"], sigmoid_np(z_dec), 0.0))
    return scores

site_reports = {}
for site in TEST_SITES:
    recs = site_records[site]
    y_files = [r["y"] for r in recs]
    cols = site_cols[site]
    p_ind = predict_site_onnx(recs, cols, "inductive")
    p_adp = predict_site_onnx(recs, cols, "adaptive")
    site_reports[site] = {
        "n_recordings": len(recs),
        "n_candidate_cols": len(cols),
        "v12_int8_inductive": eval_from_y_matrices(p_ind, y_files),
        "v12_int8_adaptive":  eval_from_y_matrices(p_adp, y_files),
    }

def avg_summary(key):
    rows = [site_reports[s][key] for s in TEST_SITES]
    return {
        "macro_ap_ge3": round(float(np.mean([r["macro_ap_ge3"] for r in rows])), 4),
        "ap_micro":     round(float(np.mean([r["ap_micro"] for r in rows])), 4),
        "win_f1":       round(float(np.mean([r["win_f1"] for r in rows])), 4),
        "win_prec":     round(float(np.mean([r["win_prec"] for r in rows])), 4),
        "win_rec":      round(float(np.mean([r["win_rec"] for r in rows])), 4),
        "r_at_p80":     round(float(np.mean([r["r_at_p80"] for r in rows])), 4),
        "rec_sp_ap":    round(float(np.mean([r["rec_sp_ap"] for r in rows])), 4),
        "brier":        round(float(np.mean([r["brier"] for r in rows])), 5),
        "absent_false_total": int(sum(r["absent_species_false"] for r in rows)),
    }

summary_int8 = {
    "v12_int8_inductive": avg_summary("v12_int8_inductive"),
    "v12_int8_adaptive":  avg_summary("v12_int8_adaptive"),
}

# Cargar referencia oficial PC (~760 MB) para comparar lado a lado
pc_ref_all = json.loads((REPO_DIR / "models/mori-v12/report_v12_vs_baselines_completo.json").read_text(encoding="utf-8"))
pc_raw = pc_ref_all["summary"]["Mori v12 (inductive)"]
pc_ind = {
    "macro_ap_ge3":       pc_raw["mean_ap_ge3"],
    "ap_micro":           pc_raw["mean_ap_micro"],
    "win_f1":             pc_raw["mean_winf1"],
    "r_at_p80":           pc_raw["mean_r80"],
    "rec_sp_ap":          pc_raw["mean_rec_ap"],
    "brier":              pc_raw["mean_brier"],
    "absent_false_total": pc_raw["total_aus"],
}
int8_ind = summary_int8["v12_int8_inductive"]

print("\\n=== COMPARATIVA OFICIAL: MORI v12 GLOBAL DUAL INT8 (182 MB) vs PC FP32 (~760 MB) ===")
print(f"{'Métrica':20s} | {'PC (~760 MB)':>12s} | {'INT8 (182 MB)':>13s} | {'Delta':>9s}")
print("-" * 64)
for k, label in [
    ("macro_ap_ge3", "Macro AP (>=3)"),
    ("ap_micro",     "Micro AP"),
    ("win_f1",       "Window F1"),
    ("r_at_p80",     "Recall@P80"),
    ("rec_sp_ap",    "Rec-level AP"),
    ("brier",        "Brier"),
    ("absent_false_total", "Ghost spp (tot)"),
]:
    v_pc = pc_ind.get(k, 0)
    v_i8 = int8_ind.get(k, 0)
    if isinstance(v_i8, int):
        print(f"{label:20s} | {v_pc:12d} | {v_i8:13d} | {v_i8 - v_pc:+9d}")
    else:
        print(f"{label:20s} | {v_pc:12.4f} | {v_i8:13.4f} | {v_i8 - v_pc:+9.4f}")
print(f"Window Precision INT8: {int8_ind['win_prec']:.4f} | Window Recall INT8: {int8_ind['win_rec']:.4f}")
"""
        ),
        md("## Paso 6 · Generar Model Card (`README.md`), `SHA256SUMS.txt`, reporte JSON, ZIP y publicación opcional en Hugging Face"),
        code(
            """import hashlib, urllib.request

pack_manifest = json.loads((PACK_DIR / "pack_manifest.json").read_text(encoding="utf-8"))

# 1. Guardar reporte JSON oficial dentro del paquete
report_payload = {
    "pack": PACK_TAG,
    "head": pack_manifest.get("head", "mori-v12-p1.1"),
    "species_count": pack_manifest["species_count"],
    "total_mb": pack_manifest["total_mb"],
    "protocol": "WABAD v4 held-out 5 sites (5.48 h), equal 3-view TTA, standalone ONNX INT8/FP16 (zero PyTorch)",
    "summary_5sites": summary_int8,
    "pc_fp32_reference_5sites": {
        "mori_v12_inductive": pc_raw,
        "mori_v12_adaptive":  pc_ref_all["summary"].get("Mori v12 (adaptive)"),
    },
    "per_site": site_reports,
}
report_path = PACK_DIR / "report_v12_global_dual_int8.json"
report_path.write_text(json.dumps(report_payload, ensure_ascii=False, indent=2) + "\\n", encoding="utf-8")

# 2. Generar Model Card README.md lista para Hugging Face / Zenodo
file_rows = "\\n".join(
    f"| `{fname}` | {info['mb']:.2f} MB | `{info['sha256'][:16]}...` |"
    for fname, info in pack_manifest["files"].items()
)
site_rows = "\\n".join(
    f"| `{s}` ({TEST_SITES[s]}) | {site_reports[s]['v12_int8_inductive']['macro_ap_ge3']:.4f} | "
    f"{site_reports[s]['v12_int8_inductive']['win_f1']:.4f} | "
    f"{site_reports[s]['v12_int8_inductive']['r_at_p80']:.4f} | "
    f"{site_reports[s]['v12_int8_inductive']['absent_species_false']} |"
    for s in TEST_SITES
)

readme_md = f'''---
license: apache-2.0
tags:
  - bioacoustics
  - bird-sound-classification
  - onnx
  - int8
  - offline
  - edge-ai
  - mori
library_name: onnxruntime
---

# mori. v12 — Global Dual INT8 Offline Pack ({pack_manifest['species_count']:,} taxa · {pack_manifest['total_mb']} MB)

Standalone offline bioacoustic identification pack by **Almost Normal Labs** (`Apache-2.0`), combining:
- **Google Perch 2.0** (per-channel INT8 ONNX, opset 18)
- **Cornell BirdNET+ V3.0 Global 12K** (per-channel INT8 ONNX, opset 18)
- **Cornell Geomodel V3.0.5 Global 14K** (safe FP16 ONNX)
- **Mori v12 (`mori-v12-p1.1`)** standalone expert-gated temporal & presence ONNX heads (`~1.09 MB`, zero PyTorch required)

## Files ({pack_manifest['total_mb']} MB total)

| File | Size | SHA-256 (prefix) |
|---|---:|---|
{file_rows}

Full checksums: [`SHA256SUMS.txt`](./SHA256SUMS.txt) · Full evaluation JSON: [`report_v12_global_dual_int8.json`](./report_v12_global_dual_int8.json)

## 5-Continent Held-Out Benchmark (WABAD v4 · 5.48 h · Equal 3-View TTA)

Evaluated directly with the quantized INT8/FP16 ONNX files and standalone Mori v12 ONNX head (inductive default preset):

| Metric | PC FP32 (~760 MB) | Global Dual INT8 ({pack_manifest['total_mb']} MB) |
|---|---:|---:|
| Macro AP (≥3 windows) | {pc_ind['macro_ap_ge3']:.4f} | {int8_ind['macro_ap_ge3']:.4f} |
| Micro AP | {pc_ind['ap_micro']:.4f} | {int8_ind['ap_micro']:.4f} |
| Window F1 | {pc_ind['win_f1']:.4f} | {int8_ind['win_f1']:.4f} |
| Window Precision | 0.6600 | {int8_ind['win_prec']:.4f} |
| Window Recall | 0.3390 | {int8_ind['win_rec']:.4f} |
| Recall @ 80% Precision | {pc_ind['r_at_p80']:.4f} | {int8_ind['r_at_p80']:.4f} |
| Recording-level AP | {pc_ind['rec_sp_ap']:.4f} | {int8_ind['rec_sp_ap']:.4f} |
| Brier score | {pc_ind['brier']:.5f} | {int8_ind['brier']:.5f} |
| Ghost species (total, 5 sites) | {pc_ind['absent_false_total']} | {int8_ind['absent_false_total']} |

### Per-Site Breakdown (INT8 inductive)

| Site | Macro AP (≥3) | Window F1 | R@P80 | Ghost spp. |
|---|---:|---:|---:|---:|
{site_rows}

## Source & License

- Code, training scripts & reproduction: [github.com/almost-normal-labs/mori](https://github.com/almost-normal-labs/mori)
- License: **Apache-2.0** (code, Mori v12 head, and all bundled foundation weights).
'''
(PACK_DIR / "README.md").write_text(readme_md, encoding="utf-8")

# 3. Generar SHA256SUMS.txt de todos los archivos del paquete
sha_lines = []
for p in sorted(PACK_DIR.iterdir()):
    if p.is_file() and p.name != "SHA256SUMS.txt":
        h = hashlib.sha256()
        with p.open("rb") as f:
            for ch in iter(lambda: f.read(4 * 1024 * 1024), b""):
                h.update(ch)
        sha_lines.append(f"{h.hexdigest()}  {p.name}")
(PACK_DIR / "SHA256SUMS.txt").write_text("\\n".join(sha_lines) + "\\n", encoding="utf-8")

# 4. Actualizar ZIP en Drive listo para Zenodo / descarga directa
zip_path = PACK_DIR.parent / f"{PACK_TAG}.zip"
if zip_path.exists():
    zip_path.unlink()
with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_STORED) as zf:
    for p in sorted(PACK_DIR.iterdir()):
        if p.is_file():
            zf.write(p, arcname=f"{PACK_TAG}/{p.name}")
print(f"Paquete listo para publicar en Drive: {PACK_DIR}")
print(f"ZIP actualizado para Zenodo: {zip_path} ({zip_path.stat().st_size/1e6:.2f} MB)")

# 5. Subida opcional a Hugging Face Hub
hf_url = None
if HF_UPLOAD:
    token = HF_TOKEN.strip()
    if not token:
        try:
            from google.colab import userdata
            token = userdata.get("HF_TOKEN") or ""
        except Exception:
            token = ""
    assert token, "Activa HF_TOKEN en el Paso 1 o en Colab Secrets para subir a Hugging Face."
    from huggingface_hub import HfApi
    api = HfApi(token=token)
    api.create_repo(repo_id=HF_REPO_ID, repo_type="model", exist_ok=True)
    api.upload_folder(
        folder_path=str(PACK_DIR),
        repo_id=HF_REPO_ID,
        repo_type="model",
        commit_message=f"Upload {PACK_TAG} ({pack_manifest['total_mb']} MB) + 5-continent INT8 benchmark",
    )
    hf_url = f"https://huggingface.co/{HF_REPO_ID}"
    print(f"SUBIDO A HUGGING FACE: {hf_url}")

# 6. Aviso automático al terminar
if NOTIFY_URL.strip():
    msg = json.dumps({
        "pack": PACK_TAG,
        "total_mb": pack_manifest["total_mb"],
        "int8_inductive": int8_ind,
        "pc_inductive": {k: pc_ind[k] for k in ("macro_ap_ge3", "win_f1", "r_at_p80", "brier", "absent_false_total")},
        "hf_url": hf_url,
    }).encode("utf-8")
    req = urllib.request.Request(
        NOTIFY_URL.strip(),
        data=msg,
        headers={"Title": f"Benchmark INT8 listo: {PACK_TAG}"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        print("Aviso automático enviado:", resp.status)
"""
        ),
    ]

    for idx, cell in enumerate(cells):
        if cell["cell_type"] == "code":
            ast.parse("".join(cell["source"]), filename=f"cell_{idx}")

    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python", "version": "3.11"},
            "colab": {
                "name": "Mori_v12_Global_Dual_Eval_And_Publish.ipynb",
                "provenance": [],
            },
            "accelerator": "GPU",
        },
        "cells": cells,
    }


def main():
    nb = build_notebook()
    OUT_NB.parent.mkdir(parents=True, exist_ok=True)
    OUT_NB.write_text(json.dumps(nb, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"OK generado: {OUT_NB} ({len(nb['cells'])} celdas)")


if __name__ == "__main__":
    main()
