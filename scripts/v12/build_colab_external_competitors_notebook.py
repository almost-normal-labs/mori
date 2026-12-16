"""Genera el notebook de Google Colab para comparar mori. v1 (mori-v12-p1.1) contra
competidores externos académicos de BirdSet XCL sobre los mismos 5 sitios reservados
de WABAD v4 (5.48 h, igual protocolo 3-view TTA):
  - DBD-research-group/AudioProtoPNet-20-BirdSet-XCL
  - DBD-research-group/ConvNeXT-Base-BirdSet-XCL
  - (Opcional) DBD-research-group/BirdMAE-XCL (si expone cabeza clasificadora XCL)

    notebooks/Mori_v1_External_Competitors_Benchmark.ipynb
"""
import ast
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT_NB = ROOT / "notebooks" / "Mori_v1_External_Competitors_Benchmark.ipynb"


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
            """# mori. v1 vs Competidores Externos (AudioProtoPNet-20 · ConvNeXT-Base · BirdMAE)

Evalúa competidores académicos públicos de **BirdSet XCL** (`9,736` especies) sobre los **mismos 5 sitios reservados** de WABAD v4 (`DEVA`, `BMT`, `DONG`, `BOLIN`, `BUR`, `5.48 h`) y con el **mismo protocolo de evaluación** (`3-view TTA`, `hop = 1.5 s`, `eval_from_y_matrices`) usado en el reporte oficial de **`mori. v1`** (`mori-v12-p1.1`).

Evalúa cada modelo externo en dos modalidades para que la comparación sea 100% justa:
- **Crudo (sin geografía)**
- **+ Geomodel V3.0.5** (misma ventaja geográfica bayesiana que Perch 2.0 + GeoV3 y BirdNET+ V3.0 + GeoV3)

### Recomendación
- Activa **GPU** (*Entorno de ejecución → Cambiar tipo de entorno de ejecución → T4 / L4*).
- Dale **Entorno de ejecución → Ejecutar todo**.
"""
        ),
        md("## Paso 1 · Configuración"),
        code(
            """#@title Modelos externos a evaluar { display-mode: "form" }
DRIVE_FOLDER = "Mori_v12_Colab"  #@param {type:"string"}
RUN_AUDIOPROTOPNET = True  #@param {type:"boolean"}
RUN_CONVNEXT_XCL = True  #@param {type:"boolean"}
TRY_BIRDMAE_XCL = True  #@param {type:"boolean"}
BATCH_SIZE = 32  #@param {type:"integer"}
NOTIFY_URL = "https://ntfy.sh/mori-v1-extbench-4d8a1c6f2b9e3075fa18"  #@param {type:"string"}

TEST_SITES = {
    "DEVA":  "OC",  # Nueva Caledonia (0.50 h)
    "BMT":   "SA",  # Pantanal, Brasil (1.00 h)
    "DONG":  "AS",  # Vietnam (1.00 h)
    "BOLIN": "EU",  # Doñana, España (1.48 h)
    "BUR":   "AF",  # Burkina Faso (1.50 h)
}
MODELS_TO_RUN = []
if RUN_AUDIOPROTOPNET:
    MODELS_TO_RUN.append(("AudioProtoPNet-20 (XCL)", "DBD-research-group/AudioProtoPNet-20-BirdSet-XCL"))
if RUN_CONVNEXT_XCL:
    MODELS_TO_RUN.append(("ConvNeXT-Base (XCL)", "DBD-research-group/ConvNeXT-Base-BirdSet-XCL"))
if TRY_BIRDMAE_XCL:
    MODELS_TO_RUN.append(("BirdMAE (XCL)", "DBD-research-group/BirdMAE-XCL"))

print("Modelos a evaluar:", [m[0] for m in MODELS_TO_RUN])
"""
        ),
        md("## Paso 2 · GPU, dependencias, Drive y repositorio `mori.`"),
        code(
            """import os, pathlib, shutil, subprocess, sys, torch

subprocess.run(["nvidia-smi"], check=False)
subprocess.run(
    [sys.executable, "-m", "pip", "-q", "install", "--upgrade",
     "transformers>=4.44,<5.0", "accelerate", "torchaudio", "timm", "onnxruntime",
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
WORK_DIR = pathlib.Path("/content/mori_ext_bench")
WABAD_DIR = WORK_DIR / "wabad"
WABAD_META_DRIVE = SAVE_ROOT / "wabad_meta"
OUT_DIR = SAVE_ROOT / "benchmarks"
for d in (WORK_DIR, WABAD_DIR, OUT_DIR):
    d.mkdir(parents=True, exist_ok=True)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Device: {DEVICE} ({torch.cuda.get_device_name(0) if DEVICE == 'cuda' else 'CPU'})")
"""
        ),
        md("## Paso 3 · Descargar los 5 sitios reservados de WABAD v4 (reutiliza Drive si ya existen)"),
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
        md("## Paso 4 · Preparar catálogo global, etiquetas WABAD y Geomodel V3.0.5"),
        code(
            """import collections, csv, json
from math import gcd
import numpy as np
import onnxruntime as ort
import soundfile as sf
from scipy.signal import resample_poly

from avescopio.p0_core import geo_annual_occurrence, logit_np, sigmoid_np
from avescopio.v12_model import taxon_key
from scripts.v9.eval_utils_v9 import apply_bayesian_geo_logodds, label_windows_from_boxes
from scripts.v11.exp1_2_moe_hierarchical_v11 import clean_boxes
from scripts.v12.birdcode_adapter import SR

catalog = json.loads((REPO_DIR / "models/sota-v11/avescopio_global_catalog.json").read_text(encoding="utf-8"))
recon = json.loads((REPO_DIR / "models/sota-v11/taxonomic_reconciliation.json").read_text(encoding="utf-8"))
synonyms = dict(recon.get("synonyms_table", recon.get("synonyms", {}))) if isinstance(recon, dict) else {}
syn_low = {taxon_key(k): taxon_key(v) for k, v in synonyms.items() if isinstance(v, str)}
cat_by_key = {taxon_key(r["scientific"]): r["id"] for r in catalog}

meta_rows = list(csv.DictReader((WABAD_DIR / "Metadata.csv").read_text(encoding="latin-1").splitlines()))
site_coords = {r["Site ID"].strip().rstrip("*"): (float(r["Latitude"]), float(r["Longitude"])) for r in meta_rows}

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

# Buscar Geomodel V3.0.5 en Drive (del paquete Pocket FP16 o del FP32 original)
geo_fp16 = SAVE_ROOT / "mobile-packs/mori-v12-global-dual-int8/avescopio-v11-geomodel-global-fp16.onnx"
geo_fp32_hits = list((SAVE_ROOT / "models/birdnet-v3/geomodel").rglob("*_FP32.onnx")) if (SAVE_ROOT / "models/birdnet-v3/geomodel").exists() else []
if geo_fp16.exists():
    geo_sess = ort.InferenceSession(str(geo_fp16), providers=["CPUExecutionProvider"])
    geo_is_pruned = True
    print(f"Geomodel cargado (Pocket FP16): {geo_fp16}")
elif geo_fp32_hits:
    geo_sess = ort.InferenceSession(str(geo_fp32_hits[0]), providers=["CPUExecutionProvider"])
    geo_is_pruned = False
    print(f"Geomodel cargado (FP32): {geo_fp32_hits[0]}")
else:
    geo_sess = None
    geo_is_pruned = False
    print("[AVISO] No se encontró Geomodel en Drive; solo se evaluarán modelos externos crudos.")

# Pre-cargar audios (32 kHz mono) y matrices de etiquetas Y por sitio
site_cols = {}
site_geo_occ = {}
site_audio_data = collections.defaultdict(list)
g_idx_all = np.array([r["geo3_idx"] for r in catalog], dtype=np.int64)
has_g_all = g_idx_all >= 0

for site in TEST_SITES:
    lat, lon = site_coords[site]
    if geo_sess is not None:
        g_in, g_out = geo_sess.get_inputs()[0].name, geo_sess.get_outputs()[0].name
        occ_raw = geo_annual_occurrence(geo_sess, g_in, g_out, lat, lon, agg="max")
        occ_all = np.where(has_g_all, occ_raw, 0.0) if geo_is_pruned else np.where(has_g_all, occ_raw[np.maximum(g_idx_all, 0)], 0.0)
        geo_ids = set(np.flatnonzero(occ_all >= 0.01).tolist())
    else:
        occ_all = np.full(len(catalog), 0.5, dtype=np.float32)
        geo_ids = set()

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
        site_audio_data[site].append({"stem": stem, "wav": wav, "centers": centers, "y": y_mat})
    print(f"  {site:5s}: {len(stems):3d} audios | {len(cols):4d} especies candidatas (anotadas={len(ann_ids)})")
"""
        ),
        md("## Paso 5 · Evaluar competidores externos (3-view TTA, crudo y + Geomodel)"),
        code(
            """import gc, urllib.request
from transformers import AutoFeatureExtractor, AutoModelForSequenceClassification, AutoModelForAudioClassification
from scripts.v12.eval_v12_cached_sites import eval_from_y_matrices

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

def load_hf_classifier(model_id: str):
    fe = AutoFeatureExtractor.from_pretrained(model_id, trust_remote_code=True)
    last_exc = None
    for cls in (AutoModelForSequenceClassification, AutoModelForAudioClassification):
        try:
            m = cls.from_pretrained(model_id, trust_remote_code=True)
            if getattr(m.config, "id2label", None) and len(m.config.id2label) >= 100:
                return fe, m.to(DEVICE).eval()
        except Exception as exc:
            last_exc = exc
    raise RuntimeError(f"No se pudo cargar cabeza clasificadora para {model_id}: {last_exc}")

def build_col_mapping(id2label: dict, cols: list[int]):
    label_to_idx = {}
    for k, v in id2label.items():
        label_to_idx[str(v).strip().lower()] = int(k)
    src_idx = np.full(len(cols), -1, dtype=np.int64)
    for loc, cid in enumerate(cols):
        row = catalog[cid]
        eb = str(row.get("ebird_code") or "").strip().lower()
        sci = str(row.get("scientific") or "").strip().lower()
        if eb in label_to_idx:
            src_idx[loc] = label_to_idx[eb]
        elif sci in label_to_idx:
            src_idx[loc] = label_to_idx[sci]
    return src_idx

def summarize_5sites(per_site: dict, key: str) -> dict:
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

ext_results = {}
width_5s = 5 * SR
tta_step = int(0.75 * SR)

for label_name, model_id in MODELS_TO_RUN:
    print(f"\\n================ {label_name} ({model_id}) ================", flush=True)
    try:
        fe, model = load_hf_classifier(model_id)
    except Exception as exc:
        print(f"  [OMITIDO] {exc}")
        ext_results[label_name] = {"status": "skipped", "error": str(exc)}
        continue

    id2label = model.config.id2label
    per_site = {}
    t0 = time.perf_counter()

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
                for i in range(0, len(offsets), BATCH_SIZE):
                    clips = crop_batch(rec["wav"], offsets[i : i + BATCH_SIZE], width_5s)
                    inp = fe(clips, sampling_rate=SR, return_tensors="pt")
                    inp = {k: v.to(DEVICE) for k, v in inp.items()}
                    out = model(**inp)
                    logits = out.logits if hasattr(out, "logits") else out[0]
                    chunks.append(logits.float().cpu().numpy())
            native_logits = np.vstack(chunks).reshape(len(centers), 3, -1).mean(axis=1)
            site_logits = native_logits[:, safe_idx]
            site_logits[:, ~valid] = -20.0
            p_raw = np.where(valid[None, :], sigmoid_np(site_logits), 0.0)
            probs_raw_list.append(p_raw)
            if geo_sess is not None:
                z_geo = apply_bayesian_geo_logodds(site_logits, geo_occ)
                p_geo = np.where(valid[None, :], sigmoid_np(z_geo), 0.0)
                probs_geo_list.append(p_geo)
            y_list.append(rec["y"])

        per_site[site] = {
            "mapped_species": f"{int(valid.sum())}/{len(cols)}",
            "raw": eval_from_y_matrices(probs_raw_list, y_list),
            "with_geo": eval_from_y_matrices(probs_geo_list, y_list) if probs_geo_list else None,
        }
        r_show = per_site[site]["with_geo"] or per_site[site]["raw"]
        print(f"  {site:5s} (mapeadas {per_site[site]['mapped_species']}): AP={r_show['macro_ap_ge3']:.4f} | WinF1={r_show['win_f1']:.4f} | R@P80={r_show['r_at_p80']:.4f} | Ghost={r_show['absent_species_false']}", flush=True)

    summary_raw = summarize_5sites(per_site, "raw")
    summary_geo = summarize_5sites(per_site, "with_geo") if geo_sess is not None else None
    ext_results[label_name] = {
        "status": "ok",
        "model_id": model_id,
        "elapsed_min": round((time.perf_counter() - t0) / 60.0, 2),
        "summary_raw": summary_raw,
        "summary_with_geo": summary_geo,
        "per_site": per_site,
    }
    del model, fe
    gc.collect()
    if DEVICE == "cuda":
        torch.cuda.empty_cache()

# Comparativa final contra mori. v1 y modelos base
pc_ref = json.loads((REPO_DIR / "models/mori-v12/report_v12_vs_baselines_completo.json").read_text(encoding="utf-8"))["summary"]
print("\\n=== TABLA FINAL · 5 CONTINENTES (WABAD v4 · 5.48 h · EQUAL 3-VIEW TTA) ===")
print(f"{'Modelo':32s} | {'Macro AP':>8s} | {'WinF1':>7s} | {'R@P80':>7s} | {'Brier':>8s} | {'Ghost':>5s}")
print("-" * 82)
for k, disp in [
    ("Perch 2.0 (3-view TTA)",     "Perch 2.0 + GeoV3"),
    ("BirdNET+ V3.0 (3-view TTA)", "BirdNET+ V3.0 + GeoV3"),
    ("v9 Dual Lineal (3-view TTA)","v9 Dual Lineal"),
    ("Mori v12 (inductive)",       "mori. v1 (inductive)"),
]:
    r = pc_ref[k]
    print(f"{disp:32s} | {r['mean_ap_ge3']:8.4f} | {r['mean_winf1']:7.4f} | {r['mean_r80']:7.4f} | {r['mean_brier']:8.5f} | {r['total_aus']:5d}")

for name, res in ext_results.items():
    if res.get("status") != "ok":
        continue
    for tag, sr in [(f"{name} (raw)", res["summary_raw"]), (f"{name} + GeoV3", res["summary_with_geo"])]:
        if sr is None:
            continue
        print(f"{tag:32s} | {sr['macro_ap_ge3']:8.4f} | {sr['win_f1']:7.4f} | {sr['r_at_p80']:7.4f} | {sr['brier']:8.5f} | {sr['absent_false_total']:5d}")

out_json = OUT_DIR / "report_mori_v1_vs_external_competitors.json"
out_json.write_text(json.dumps({"mori_and_baselines": pc_ref, "external_competitors": ext_results}, ensure_ascii=False, indent=2) + "\\n", encoding="utf-8")
print(f"\\nReporte guardado en Drive: {out_json}")

if NOTIFY_URL.strip():
    compact = {
        k: ({"raw": v["summary_raw"], "geo": v["summary_with_geo"]} if v.get("status") == "ok" else v)
        for k, v in ext_results.items()
    }
    req = urllib.request.Request(
        NOTIFY_URL.strip(),
        data=json.dumps(compact).encode("utf-8"),
        headers={"Title": "Benchmark competidores externos listo"},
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
                "name": "Mori_v1_External_Competitors_Benchmark.ipynb",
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
