"""Genera el notebook todo-en-uno nocturno de Google Colab para mori. v1:
    notebooks/Mori_v1_Overnight_Suite.ipynb

En una sola corrida ("Ejecutar todo") descarga los 5 sitios reservados de WABAD v4 (5.48 h)
UNA sola vez y ejecuta:
  Parte A · Benchmark oficial de mori. v1 Pocket (182.43 MB, Global Dual INT8, zero-PyTorch ONNX)
            + generación de README.md (Model Card), SHA256SUMS.txt, report JSON y ZIP en Drive
            (+ subida opcional a Hugging Face Hub).
  Parte B · Benchmark de competidores externos BirdSet XCL sobre los mismos 5 sitios (3-view TTA,
            crudo y + Geomodel V3.0.5):
            - DBD-research-group/AudioProtoPNet-20-BirdSet-XCL
            - DBD-research-group/ConvNeXT-Base-BirdSet-XCL
            - DBD-research-group/BirdMAE-XCL
"""
import ast
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT_NB = ROOT / "notebooks" / "Mori_v1_Overnight_Suite.ipynb"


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
            """# mori. v1 — Suite Nocturna Completa (Pocket 182 MB + Competidores Externos)

Un solo notebook para dejar corriendo toda la noche (**Entorno de ejecución → Ejecutar todo**, con **GPU T4 o L4**):

1. **Descarga una sola vez** los 5 sitios reservados de WABAD v4 (`DEVA`, `BMT`, `DONG`, `BOLIN`, `BUR`, `5.48 h`).
2. **Parte A — `mori. v1 Pocket` (`182.43 MB`, Global Dual INT8):**
   - Evalúa los 5 ONNX cuantizados reales del paquete sin PyTorch (3-view TTA).
   - Genera `report_v12_global_dual_int8.json`, `README.md` (Model Card), `SHA256SUMS.txt` y actualiza `mori-v12-global-dual-int8.zip` en Drive (y sube a Hugging Face si activas `HF_UPLOAD`).
   - Envía aviso parcial automático al terminar la Parte A.
3. **Parte B — Competidores externos (BirdSet XCL, 3-view TTA, crudo y + Geomodel V3.0.5):**
   - `DBD-research-group/AudioProtoPNet-20-BirdSet-XCL`
   - `DBD-research-group/ConvNeXT-Base-BirdSet-XCL`
   - `DBD-research-group/BirdMAE-XCL`
   - Cada modelo corre aislado en `try/except`, guarda el reporte JSON en Drive y envía el aviso final automático.
"""
        ),
        md("## Paso 1 · Configuración"),
        code(
            """#@title Parámetros de la corrida nocturna { display-mode: "form" }
DRIVE_FOLDER = "Mori_v12_Colab"  #@param {type:"string"}
PACK_TAG = "mori-v12-global-dual-int8"  #@param {type:"string"}
RUN_POCKET_EVAL = True  #@param {type:"boolean"}
RUN_AUDIOPROTOPNET = True  #@param {type:"boolean"}
RUN_CONVNEXT_XCL = True  #@param {type:"boolean"}
RUN_BIRDMAE_XCL = True  #@param {type:"boolean"}
BATCH_EXTRACT = 24  #@param {type:"integer"}
BATCH_EXT = 32  #@param {type:"integer"}
HF_UPLOAD = False  #@param {type:"boolean"}
HF_REPO_ID = "almost-normal-labs/mori-v1-pocket-global"  #@param {type:"string"}
HF_TOKEN = ""  #@param {type:"string"}
NOTIFY_URL = "https://ntfy.sh/mori-v1-overnight-8c5e3a1d9b7f4026ea39"  #@param {type:"string"}

TEST_SITES = {
    "DEVA":  "OC",  # Nueva Caledonia (0.50 h)
    "BMT":   "SA",  # Pantanal, Brasil (1.00 h)
    "DONG":  "AS",  # Vietnam (1.00 h)
    "BOLIN": "EU",  # Doñana, España (1.48 h)
    "BUR":   "AF",  # Burkina Faso (1.50 h)
}
print(
    f"Pocket={RUN_POCKET_EVAL} | AudioProtoPNet={RUN_AUDIOPROTOPNET} | "
    f"ConvNeXT={RUN_CONVNEXT_XCL} | BirdMAE={RUN_BIRDMAE_XCL} | HF_UPLOAD={HF_UPLOAD}"
)
"""
        ),
        md("## Paso 2 · GPU, dependencias, Drive y repositorio `mori.`"),
        code(
            """import json, os, pathlib, shutil, subprocess, sys, urllib.request, torch

has_gpu = torch.cuda.is_available()
subprocess.run(["nvidia-smi"], check=False)
ort_pkg = "onnxruntime-gpu" if has_gpu else "onnxruntime"
subprocess.run(
    [sys.executable, "-m", "pip", "-q", "install", "--upgrade",
     ort_pkg, "transformers>=4.44,<5.0", "accelerate", "torchaudio", "timm",
     "soundfile", "scipy", "scikit-learn", "numpy", "huggingface_hub"],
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
BENCH_DIR = SAVE_ROOT / "benchmarks"
WABAD_META_DRIVE = SAVE_ROOT / "wabad_meta"

WORK_DIR = pathlib.Path("/content/mori_overnight")
WABAD_DIR = WORK_DIR / "wabad"
CACHE_DIR = WORK_DIR / "int8_feature_cache"
for d in (WORK_DIR, WABAD_DIR, CACHE_DIR, BENCH_DIR):
    d.mkdir(parents=True, exist_ok=True)

DEVICE = "cuda" if has_gpu else "cpu"
print(f"Device: {DEVICE} ({torch.cuda.get_device_name(0) if has_gpu else 'CPU'}) | Pack: {PACK_DIR}")

def send_notify(title: str, payload: dict):
    if not NOTIFY_URL.strip():
        return
    try:
        req = urllib.request.Request(
            NOTIFY_URL.strip(),
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Title": title},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            print(f"Aviso enviado ({title}): HTTP {resp.status}", flush=True)
    except Exception as exc:
        print(f"[AVISO] No se pudo enviar notificación ({exc})", flush=True)
"""
        ),
        md("## Paso 3 · Descargar los 5 sitios reservados de WABAD v4 (una sola vez, 5.48 h)"),
        code(
            """import time, zipfile
from urllib.parse import quote

ZENODO_WEB = "https://zenodo.org/records/20513304/files"
ZENODO_API = "https://zenodo.org/api/records/20513304/files"
UA = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"

def find_in_drive(fname: str):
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
        md("## Paso 4 · Cargar catálogo, audios (32 kHz), etiquetas WABAD y Geomodel"),
        code(
            """import collections, csv
from math import gcd
import numpy as np
import onnxruntime as ort
import soundfile as sf
from scipy.signal import resample_poly

from avescopio.p0_core import geo_annual_occurrence, sigmoid_np
from avescopio.v12_model import taxon_key
from scripts.v9.eval_utils_v9 import apply_bayesian_geo_logodds, label_windows_from_boxes
from scripts.v11.exp1_2_moe_hierarchical_v11 import clean_boxes
from scripts.v12.birdcode_adapter import SR

# Usar labels_global.json del paquete si existe, o el catálogo global del repo (son idénticos, 11,377 taxones)
cat_src = (PACK_DIR / "labels_global.json") if (PACK_DIR / "labels_global.json").exists() else (REPO_DIR / "models/sota-v11/avescopio_global_catalog.json")
labels_raw = json.loads(cat_src.read_text(encoding="utf-8"))
pack_catalog = []
for i, row in enumerate(labels_raw):
    has_p = bool(row.get("has_perch", row.get("perch_idx", -1) >= 0))
    has_b = bool(row.get("has_bn3", row.get("bn3_idx", -1) >= 0))
    has_g = bool(row.get("has_geo3", row.get("geo3_idx", -1) >= 0))
    pack_catalog.append({
        "id": i,
        "scientific": row["scientific"],
        "ebird_code": row.get("ebird_code", ""),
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
assert len(pack_catalog) == 11377, f"Esperados 11377 taxones, recibidos {len(pack_catalog)}"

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

geo_onnx = PACK_DIR / "avescopio-v11-geomodel-global-fp16.onnx"
assert geo_onnx.exists(), f"Falta {geo_onnx}. Corre primero Mori_v12_Global_Dual_Pack.ipynb."
geo_sess = ort.InferenceSession(str(geo_onnx), providers=["CPUExecutionProvider"])
g_in, g_out = geo_sess.get_inputs()[0].name, geo_sess.get_outputs()[0].name
has_g_all = np.array([r["has_geo3"] for r in pack_catalog], dtype=bool)

site_cols = {}
site_geo_occ = {}
site_audio_data = collections.defaultdict(list)
for site in TEST_SITES:
    lat, lon = site_coords[site]
    occ_y = geo_annual_occurrence(geo_sess, g_in, g_out, lat, lon, agg="max")
    occ_all = np.where(has_g_all, occ_y, 0.0)
    geo_ids = set(np.flatnonzero(occ_all >= 0.01).tolist())
    ann_ids = set()
    for d in ann_by_site[site].values():
        ann_ids.update(d.keys())
    cols = sorted(geo_ids | ann_ids)
    col_to_loc = {cid: idx for idx, cid in enumerate(cols)}
    site_cols[site] = cols
    site_geo_occ[site] = occ_all[cols].astype(np.float32)

    sdir = WABAD_DIR / site
    wavs = sorted(list(sdir.rglob("*.wav")) + list(sdir.rglob("*.WAV")) + list(sdir.rglob("*.flac")))
    wav_by_low = {w.stem.lower(): w for w in wavs}
    stems = [s for s in sorted(ann_by_site[site]) if s in wav_by_low]
    for stem in stems:
        wav, sr = sf.read(str(wav_by_low[stem]), dtype="float32", always_2d=True)
        wav = wav.mean(axis=1)
        if sr != SR:
            d = gcd(sr, SR)
            wav = resample_poly(wav, SR // d, sr // d).astype("float32")
        starts = np.arange(0, max(1, len(wav) - int(1.5 * SR)), int(1.5 * SR))
        ends = np.minimum(starts + 3 * SR, len(wav))
        centers = (starts + ends) // 2
        loc_boxes = {col_to_loc[cid]: bl for cid, bl in ann_by_site[site][stem].items() if cid in col_to_loc}
        loc_boxes, _ = clean_boxes(loc_boxes)
        y_mat = label_windows_from_boxes(starts / SR, ends / SR, loc_boxes, len(cols), adaptive=True).astype("float32")
        site_audio_data[site].append({"site": site, "stem": stem, "wav": wav, "centers": centers, "y": y_mat})
    print(f"  {site:5s}: {len(stems):3d} audios | {len(cols):4d} candidatas (geo={len(geo_ids)}, ann={len(ann_ids)})")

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
print("Audios y etiquetas listos en memoria.")
"""
        ),
        md("## Paso 5 · Parte A — Benchmark `mori. v1 Pocket` (182 MB INT8) + Model Card / HF / Zenodo"),
        code(
            """import gc, hashlib
from avescopio.v12_model import UnsupervisedSiteAdapter, apply_hierarchical_v12_np, temporal_blocks
from scripts.v12.eval_v12_cached_sites import eval_from_y_matrices
from scripts.v12.extract_v12_features import extract_recording, file_digest, load_cache
from scripts.v12.train_v12_oof import _features, presence_inputs

pocket_summary = None
pocket_hf_url = None
pocket_error = None

if RUN_POCKET_EVAL:
    try:
        perch_onnx = PACK_DIR / "avescopio-v11-perch-global-int8.onnx"
        bn3_onnx = PACK_DIR / "avescopio-v11-bn3-global-int8.onnx"
        avail = ort.get_available_providers()
        provs = ["CUDAExecutionProvider", "CPUExecutionProvider"] if "CUDAExecutionProvider" in avail else ["CPUExecutionProvider"]
        try:
            perch_sess = ort.InferenceSession(str(perch_onnx), providers=provs)
            _bn3_raw = ort.InferenceSession(str(bn3_onnx), providers=provs)
            print(f"Sesiones Pocket -> Perch: {perch_sess.get_providers()} | BN3: {_bn3_raw.get_providers()}")
        except Exception as exc:
            print(f"[AVISO] CUDA ORT falló ({exc}), usando CPUExecutionProvider")
            provs = ["CPUExecutionProvider"]
            perch_sess = ort.InferenceSession(str(perch_onnx), providers=provs)
            _bn3_raw = ort.InferenceSession(str(bn3_onnx), providers=provs)

        class _BN3TwoOutputs:
            def __init__(self, sess):
                self._s = sess
                self._outs = [o for o in sess.get_outputs() if o.name != "logits"]
            def get_inputs(self): return self._s.get_inputs()
            def get_outputs(self): return self._outs
            def run(self, out_names, feed): return self._s.run(out_names, feed)

        bn3_sess = _BN3TwoOutputs(_bn3_raw)
        model_ids = {"perch": file_digest(perch_onnx), "bn3": file_digest(bn3_onnx), "geo3": file_digest(geo_onnx)}
        factories = {"perch": lambda: perch_sess, "bn3": lambda: bn3_sess, "geo3": lambda: geo_sess}

        # 1. Extracción INT8 equal-TTA
        pocket_records = collections.defaultdict(list)
        t_all = time.perf_counter()
        for site, cont in TEST_SITES.items():
            lat, lon = site_coords[site]
            recs = site_audio_data[site]
            t_site = time.perf_counter()
            print(f"\\n[{site} ({cont})] Extrayendo {len(recs)} audios con mori. v1 Pocket INT8...", flush=True)
            for idx, rec in enumerate(recs, 1):
                cpath = extract_recording(
                    rec["wav"], pack_catalog, CACHE_DIR, factories, model_ids, lat, lon,
                    hop=1.5, bn3_window_sec=3.0, batch_size=BATCH_EXTRACT, block=128,
                )
                pocket_records[site].append({"site": site, "stem": rec["stem"], "cache": cpath, "y": rec["y"]})
                if idx % 10 == 0 or idx == len(recs):
                    dt = time.perf_counter() - t_site
                    print(f"  {site}: {idx}/{len(recs)} ({dt:.1f}s, {dt/idx:.2f}s/wav)", flush=True)

        del perch_sess, _bn3_raw, bn3_sess
        gc.collect()
        if has_gpu:
            torch.cuda.empty_cache()

        # 2. Inferencia standalone ONNX (zero-PyTorch)
        rt_meta = json.loads((PACK_DIR / "mori-v12-runtime-meta.json").read_text(encoding="utf-8"))
        sess_t = ort.InferenceSession(str(PACK_DIR / "mori-v12-temporal-fp16.onnx"), providers=provs)
        sess_p = ort.InferenceSession(str(PACK_DIR / "mori-v12-presence.onnx"), providers=["CPUExecutionProvider"])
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
                        logits = sess_t.run(["logits"], {"features": x})[0]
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
                active, valid = r["mask"].any(0), r["mask"].any(1)
                if active.any():
                    zv = r["z"][valid][:, active]
                    adapter.update(r["site"], zv, r["diff"][r["mask"]], r["snr"][valid], (zv > 0).mean(1))
            scores = []
            for r in preds_raw:
                q = sigmoid_np(sess_p.run(["presence_logits"], {"presence_features": r["presence"].astype(np.float32)})[0])
                base = r["z"] + adapter.delta
                gate = r["local"] * np.where(q > 0.5, adapter.rescue_scale, 1.0)
                z_dec = apply_hierarchical_v12_np(base, q, gate, strict_no_new_species=True, silent=~r["mask"].any(1))
                scores.append(np.where(r["mask"], sigmoid_np(z_dec), 0.0))
            return scores

        site_reports = {}
        for site in TEST_SITES:
            recs = pocket_records[site]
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

        del sess_t, sess_p
        gc.collect()
        if has_gpu:
            torch.cuda.empty_cache()

        def avg_pocket(key):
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
            "v12_int8_inductive": avg_pocket("v12_int8_inductive"),
            "v12_int8_adaptive":  avg_pocket("v12_int8_adaptive"),
        }
        int8_ind = summary_int8["v12_int8_inductive"]
        pocket_summary = int8_ind

        # 3. Guardar reporte, Model Card README.md, SHA256SUMS.txt y ZIP en Drive
        pack_manifest = json.loads((PACK_DIR / "pack_manifest.json").read_text(encoding="utf-8"))
        report_payload = {
            "product": "mori. v1 Pocket",
            "pack": PACK_TAG,
            "head": pack_manifest.get("head", "mori-v12-p1.1"),
            "species_count": pack_manifest["species_count"],
            "total_mb": pack_manifest["total_mb"],
            "elapsed_min": round((time.perf_counter() - t_all) / 60.0, 2),
            "protocol": "WABAD v4 held-out 5 sites (5.48 h), equal 3-view TTA, standalone ONNX INT8/FP16 (zero PyTorch)",
            "summary_5sites": summary_int8,
            "pc_fp32_reference_5sites": {
                "mori_v1_inductive": pc_raw,
                "mori_v1_adaptive":  pc_ref_all["summary"].get("Mori v12 (adaptive)"),
            },
            "per_site": site_reports,
        }
        (PACK_DIR / "report_v12_global_dual_int8.json").write_text(json.dumps(report_payload, ensure_ascii=False, indent=2) + "\\n", encoding="utf-8")
        (BENCH_DIR / "report_v12_global_dual_int8.json").write_text(json.dumps(report_payload, ensure_ascii=False, indent=2) + "\\n", encoding="utf-8")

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

# mori. v1 Pocket — Global Dual INT8 Offline Pack ({pack_manifest['species_count']:,} taxa · {pack_manifest['total_mb']} MB)

Standalone offline bioacoustic identification pack by **Almost Normal Labs** (`Apache-2.0`), combining:
- **Google Perch 2.0** (per-channel INT8 ONNX, opset 18)
- **Cornell BirdNET+ V3.0 Global 12K** (per-channel INT8 ONNX, opset 18)
- **Cornell Geomodel V3.0.5 Global 14K** (safe FP16 ONNX)
- **mori. v1 (`mori-v12-p1.1`)** standalone expert-gated temporal & presence ONNX heads (`~1.09 MB`, zero PyTorch required)

## Files ({pack_manifest['total_mb']} MB total)

| File | Size | SHA-256 (prefix) |
|---|---:|---|
{file_rows}

Full checksums: [`SHA256SUMS.txt`](./SHA256SUMS.txt) · Full evaluation JSON: [`report_v12_global_dual_int8.json`](./report_v12_global_dual_int8.json)

## 5-Continent Held-Out Benchmark (WABAD v4 · 5.48 h · Equal 3-View TTA)

| Metric | mori. v1 PC (~760 MB) | mori. v1 Pocket ({pack_manifest['total_mb']} MB) |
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

### Per-Site Breakdown (Pocket INT8 inductive)

| Site | Macro AP (≥3) | Window F1 | R@P80 | Ghost spp. |
|---|---:|---:|---:|---:|
{site_rows}

## Source & License
- Repository: [github.com/almost-normal-labs/mori](https://github.com/almost-normal-labs/mori)
- License: **Apache-2.0**
'''
        (PACK_DIR / "README.md").write_text(readme_md, encoding="utf-8")

        sha_lines = []
        for p in sorted(PACK_DIR.iterdir()):
            if p.is_file() and p.name != "SHA256SUMS.txt":
                h = hashlib.sha256()
                with p.open("rb") as f:
                    for ch in iter(lambda: f.read(4 * 1024 * 1024), b""):
                        h.update(ch)
                sha_lines.append(f"{h.hexdigest()}  {p.name}")
        (PACK_DIR / "SHA256SUMS.txt").write_text("\\n".join(sha_lines) + "\\n", encoding="utf-8")

        zip_path = PACK_DIR.parent / f"{PACK_TAG}.zip"
        if zip_path.exists():
            zip_path.unlink()
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_STORED) as zf:
            for p in sorted(PACK_DIR.iterdir()):
                if p.is_file():
                    zf.write(p, arcname=f"{PACK_TAG}/{p.name}")
        print(f"\\nParte A lista -> ZIP: {zip_path} ({zip_path.stat().st_size/1e6:.2f} MB)")

        if HF_UPLOAD:
            token = HF_TOKEN.strip()
            if not token:
                try:
                    from google.colab import userdata
                    token = userdata.get("HF_TOKEN") or ""
                except Exception:
                    token = ""
            if token:
                from huggingface_hub import HfApi
                api = HfApi(token=token)
                api.create_repo(repo_id=HF_REPO_ID, repo_type="model", exist_ok=True)
                api.upload_folder(folder_path=str(PACK_DIR), repo_id=HF_REPO_ID, repo_type="model",
                                  commit_message=f"Upload mori. v1 Pocket ({pack_manifest['total_mb']} MB) + 5-continent benchmark")
                pocket_hf_url = f"https://huggingface.co/{HF_REPO_ID}"
                print(f"SUBIDO A HUGGING FACE: {pocket_hf_url}")

        send_notify("Parte A lista: mori. v1 Pocket", {
            "phase": "part_a_pocket",
            "total_mb": pack_manifest["total_mb"],
            "pocket_inductive": int8_ind,
            "pocket_adaptive": summary_int8["v12_int8_adaptive"],
            "pc_inductive": pc_ind,
            "hf_url": pocket_hf_url,
        })
    except Exception as exc:
        import traceback
        pocket_error = f"{type(exc).__name__}: {exc}"
        traceback.print_exc()
        send_notify("Error en Parte A (Pocket)", {"phase": "part_a_error", "error": pocket_error})
"""
        ),
        md("## Paso 6 · Parte B — Competidores Externos (AudioProtoPNet-20 · ConvNeXT-Base · BirdMAE-XCL)"),
        code(
            """import torchaudio
from transformers import AutoFeatureExtractor, AutoModelForSequenceClassification, ConvNextForImageClassification

def crop_batch(wav: np.ndarray, offsets: np.ndarray, width: int) -> list[np.ndarray]:
    clips = []
    n = len(wav)
    for start in offsets:
        buf = np.zeros(width, dtype=np.float32)
        a, b = max(0, int(start)), min(n, int(start) + width)
        if a < b:
            buf[a - int(start) : b - int(start)] = wav[a:b]
        clips.append(buf)
    return clips

def build_col_mapping(id2label: dict, cols: list[int]) -> np.ndarray:
    label_to_idx = {str(v).strip().lower(): int(k) for k, v in id2label.items()}
    src_idx = np.full(len(cols), -1, dtype=np.int64)
    for loc, cid in enumerate(cols):
        row = pack_catalog[cid]
        eb = str(row.get("ebird_code") or "").strip().lower()
        sci = str(row.get("scientific") or "").strip().lower()
        if eb in label_to_idx:
            src_idx[loc] = label_to_idx[eb]
        elif sci in label_to_idx:
            src_idx[loc] = label_to_idx[sci]
    return src_idx

def summarize_ext(per_site: dict, key: str) -> dict:
    rows = [per_site[s][key] for s in TEST_SITES]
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

# Preprocesador oficial de BirdSet para ConvNeXT-Base-BirdSet-XCL (128 mels, 32 kHz, top_db=80)
class BirdSetConvNeXTPreprocessor:
    def __init__(self, device: str):
        self.device = device
        self.spec = torchaudio.transforms.Spectrogram(n_fft=1024, hop_length=320, power=2.0).to(device)
        self.mel = torchaudio.transforms.MelScale(n_mels=128, sample_rate=32000, n_stft=513).to(device)
    def __call__(self, clips: list[np.ndarray]) -> torch.Tensor:
        x = torch.as_tensor(np.stack(clips, axis=0), dtype=torch.float32, device=self.device)
        mel = self.mel(self.spec(x))
        db = 10.0 * torch.log10(torch.clamp(mel, min=1e-10))
        # top_db=80 per clip
        mx = db.amax(dim=(-2, -1), keepdim=True)
        db = torch.maximum(db, mx - 80.0)
        return ((db - (-4.268)) / 4.569).unsqueeze(1)  # [B, 1, 128, T]

def load_external_runner(kind: str, model_id: str):
    if kind == "convnext":
        model = ConvNextForImageClassification.from_pretrained(model_id).to(DEVICE).eval()
        prep = BirdSetConvNeXTPreprocessor(DEVICE)
        def run_batch(clips):
            return model(pixel_values=prep(clips)).logits.float().cpu().numpy()
        return model, model.config.id2label, run_batch

    # AudioProtoPNet-20 & BirdMAE-XCL: custom HF feature_extractor (sin kwarg sampling_rate)
    fe = AutoFeatureExtractor.from_pretrained(model_id, trust_remote_code=True)
    model = AutoModelForSequenceClassification.from_pretrained(model_id, trust_remote_code=True).to(DEVICE).eval()
    def run_batch(clips):
        feat = fe(clips)
        if isinstance(feat, torch.Tensor):
            iv = feat.to(DEVICE)
            out = model(input_values=iv)
        elif hasattr(feat, "get") or isinstance(feat, dict):
            iv = torch.as_tensor(feat["input_values"], dtype=torch.float32, device=DEVICE)
            out = model(input_values=iv)
        else:
            out = model(feat.to(DEVICE))
        logits = out.logits if hasattr(out, "logits") else out[0]
        return logits.float().cpu().numpy()
    return model, model.config.id2label, run_batch

EXT_SPECS = []
if RUN_AUDIOPROTOPNET:
    EXT_SPECS.append(("AudioProtoPNet-20 (XCL)", "hf_custom", "DBD-research-group/AudioProtoPNet-20-BirdSet-XCL"))
if RUN_CONVNEXT_XCL:
    EXT_SPECS.append(("ConvNeXT-Base (XCL)",     "convnext",  "DBD-research-group/ConvNeXT-Base-BirdSet-XCL"))
if RUN_BIRDMAE_XCL:
    EXT_SPECS.append(("BirdMAE (XCL)",           "hf_custom", "DBD-research-group/BirdMAE-XCL"))

ext_results = {}
width_5s = 5 * SR
tta_step = int(0.75 * SR)

for label_name, kind, model_id in EXT_SPECS:
    print(f"\\n================ {label_name} ({model_id}) ================", flush=True)
    try:
        t0 = time.perf_counter()
        model, id2label, run_batch = load_external_runner(kind, model_id)
        per_site = {}
        for site in TEST_SITES:
            cols = site_cols[site]
            src_idx = build_col_mapping(id2label, cols)
            valid = src_idx >= 0
            safe_idx = np.maximum(src_idx, 0)
            geo_occ = site_geo_occ[site]

            probs_raw_list, probs_geo_list, y_list = [], [], []
            for rec in site_audio_data[site]:
                centers = rec["centers"]
                offsets = (centers[:, None] + np.array([0, -tta_step, tta_step]) - width_5s // 2).ravel()
                chunks = []
                with torch.inference_mode():
                    for i in range(0, len(offsets), BATCH_EXT):
                        clips = crop_batch(rec["wav"], offsets[i : i + BATCH_EXT], width_5s)
                        chunks.append(run_batch(clips))
                native_logits = np.vstack(chunks).reshape(len(centers), 3, -1).mean(axis=1)
                site_logits = native_logits[:, safe_idx]
                site_logits[:, ~valid] = -20.0
                probs_raw_list.append(np.where(valid[None, :], sigmoid_np(site_logits), 0.0))
                z_geo = apply_bayesian_geo_logodds(site_logits, geo_occ)
                probs_geo_list.append(np.where(valid[None, :], sigmoid_np(z_geo), 0.0))
                y_list.append(rec["y"])

            per_site[site] = {
                "mapped_species": f"{int(valid.sum())}/{len(cols)}",
                "raw": eval_from_y_matrices(probs_raw_list, y_list),
                "with_geo": eval_from_y_matrices(probs_geo_list, y_list),
            }
            rg = per_site[site]["with_geo"]
            print(f"  {site:5s} ({per_site[site]['mapped_species']}): AP={rg['macro_ap_ge3']:.4f} | WinF1={rg['win_f1']:.4f} | R@P80={rg['r_at_p80']:.4f} | Ghost={rg['absent_species_false']}", flush=True)

        ext_results[label_name] = {
            "status": "ok",
            "model_id": model_id,
            "elapsed_min": round((time.perf_counter() - t0) / 60.0, 2),
            "summary_raw": summarize_ext(per_site, "raw"),
            "summary_with_geo": summarize_ext(per_site, "with_geo"),
            "per_site": per_site,
        }
        del model
        gc.collect()
        if has_gpu:
            torch.cuda.empty_cache()
    except Exception as exc:
        import traceback
        traceback.print_exc()
        ext_results[label_name] = {"status": "error", "model_id": model_id, "error": f"{type(exc).__name__}: {exc}"}

# Tabla unificada final
print("\\n=== TABLA FINAL UNIFICADA · 5 CONTINENTES (WABAD v4 · 5.48 h · EQUAL 3-VIEW TTA) ===")
print(f"{'Modelo':34s} | {'Macro AP':>8s} | {'WinF1':>7s} | {'R@P80':>7s} | {'Brier':>8s} | {'Ghost':>5s}")
print("-" * 84)
for k, disp in [
    ("Perch 2.0 (3-view TTA)",     "Perch 2.0 + GeoV3"),
    ("BirdNET+ V3.0 (3-view TTA)", "BirdNET+ V3.0 + GeoV3"),
    ("v9 Dual Lineal (3-view TTA)","v9 Dual Lineal"),
    ("Mori v12 (inductive)",       "mori. v1 PC (~760 MB)"),
]:
    r = pc_ref_all["summary"][k]
    print(f"{disp:34s} | {r['mean_ap_ge3']:8.4f} | {r['mean_winf1']:7.4f} | {r['mean_r80']:7.4f} | {r['mean_brier']:8.5f} | {r['total_aus']:5d}")

if pocket_summary is not None:
    r = pocket_summary
    print(f"{'mori. v1 Pocket (182 MB INT8)':34s} | {r['macro_ap_ge3']:8.4f} | {r['win_f1']:7.4f} | {r['r_at_p80']:7.4f} | {r['brier']:8.5f} | {r['absent_false_total']:5d}")

for name, res in ext_results.items():
    if res.get("status") != "ok":
        print(f"{name:34s} | ERROR: {res.get('error')}")
        continue
    for tag, sr in [(f"{name} (raw)", res["summary_raw"]), (f"{name} + GeoV3", res["summary_with_geo"])]:
        print(f"{tag:34s} | {sr['macro_ap_ge3']:8.4f} | {sr['win_f1']:7.4f} | {sr['r_at_p80']:7.4f} | {sr['brier']:8.5f} | {sr['absent_false_total']:5d}")

out_json = BENCH_DIR / "report_mori_v1_overnight_suite.json"
out_json.write_text(json.dumps({
    "mori_v1_pc_and_baselines": pc_ref_all["summary"],
    "mori_v1_pocket_inductive": pocket_summary,
    "pocket_error": pocket_error,
    "pocket_hf_url": pocket_hf_url,
    "external_competitors": ext_results,
}, ensure_ascii=False, indent=2) + "\\n", encoding="utf-8")
print(f"\\nReporte maestro guardado en Drive: {out_json}")

compact_ext = {
    k: ({"raw": v["summary_raw"], "geo": v["summary_with_geo"], "min": v["elapsed_min"]} if v.get("status") == "ok" else v)
    for k, v in ext_results.items()
}
send_notify("Suite nocturna mori. v1 COMPLETA", {
    "phase": "done",
    "pocket_inductive": pocket_summary,
    "pocket_error": pocket_error,
    "external_competitors": compact_ext,
})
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
                "name": "Mori_v1_Overnight_Suite.ipynb",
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
