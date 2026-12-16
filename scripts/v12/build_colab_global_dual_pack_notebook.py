"""Genera un notebook de Google Colab limpio y listo para correr:
    notebooks/Mori_v12_Global_Dual_Pack.ipynb

Compila el paquete offline **Global Dual INT8 con Mori v12** (11,377 taxones):
  - Perch 2.0 (INT8) + BirdNET+ V3.0 (INT8) + Geomodel V3.0.5 (FP16)
  - Cabeza Mori v12 standalone ONNX (~1.08 MB FP16 + 4 KB presence)
  - Reutiliza automáticamente los modelos base en Google Drive (`MyDrive/Mori_v12_Colab/models/`)
  - Verifica los 5 ONNX con inferencia real en ONNX Runtime
  - Guarda el paquete y un .zip listo para descargar en Google Drive.
"""
import ast
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT_NB = ROOT / "notebooks" / "Mori_v12_Global_Dual_Pack.ipynb"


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
            """# mori. v12 — Paquete Offline Global Dual INT8 (11,377 especies)

Genera en Google Colab el paquete offline **Global Dual INT8 con cabeza Mori v12 ONNX**:
- **Perch 2.0** (INT8 por canal)
- **BirdNET+ V3.0 Global 12K** (INT8 por canal)
- **Geomodel V3.0.5 Global 14K** (FP16 seguro)
- **Mori v12** (`mori-v12-temporal-fp16.onnx` + `mori-v12-presence.onnx`, ~1.09 MB)

### Cómo usarlo
1. **No necesitas GPU** (con CPU estándar de Colab corre en ~1–2 minutos; si ya tienes GPU activa también funciona).
2. Si ya corriste `Mori_v12_Completo.ipynb`, este notebook **reutiliza automáticamente** los modelos base guardados en `MyDrive/Mori_v12_Colab/models/` sin volver a descargarlos.
3. Dale **Entorno de ejecución → Ejecutar todo**.
"""
        ),
        md("## Paso 1 · Configuración"),
        code(
            """#@title Parámetros del paquete offline { display-mode: "form" }
REGION = "global"  #@param ["global", "mexico", "north_america", "south_america", "europe", "africa", "asia", "oceania"]
QUANT = "int8"  #@param ["int8", "fp16"]
INCLUDE_PERCH = True  #@param {type:"boolean"}
HEAD = "v12"  #@param ["v12", "v11"]
USE_DRIVE = True  #@param {type:"boolean"}
DRIVE_FOLDER = "Mori_v12_Colab"  #@param {type:"string"}
CREATE_ZIP = True  #@param {type:"boolean"}
DOWNLOAD_ZIP = False  #@param {type:"boolean"}

PACK_TAG = f"mori-{HEAD}-{REGION}-{'dual' if INCLUDE_PERCH else 'bn3'}-{QUANT}"
print(f"Paquete a construir: {PACK_TAG}")
print(f"Región={REGION} | Quant={QUANT} | Dual(Perch+BN3)={INCLUDE_PERCH} | Head={HEAD} | Drive={USE_DRIVE}")
"""
        ),
        md("## Paso 2 · Dependencias, Google Drive y repositorio `mori.`"),
        code(
            """import os, pathlib, shutil, subprocess, sys

subprocess.run(
    [sys.executable, "-m", "pip", "-q", "install", "--upgrade",
     "onnx", "onnxruntime", "soundfile", "scipy", "numpy"],
    check=True,
)

REPO_DIR = pathlib.Path("/content/mori")
if not REPO_DIR.exists():
    subprocess.run(
        ["git", "clone", "--depth", "1", "https://github.com/almost-normal-labs/mori.git", str(REPO_DIR)],
        check=True,
    )
else:
    subprocess.run(["git", "-C", str(REPO_DIR), "pull", "--ff-only"], check=True)

if USE_DRIVE:
    from google.colab import drive
    drive.mount("/content/drive")
    SAVE_ROOT = pathlib.Path("/content/drive/MyDrive") / DRIVE_FOLDER
    MODELS_CACHE = SAVE_ROOT / "models"
    OUT_ARCHIVE_DIR = SAVE_ROOT / "mobile-packs"
else:
    SAVE_ROOT = pathlib.Path("/content/mori_output")
    MODELS_CACHE = SAVE_ROOT / "models"
    OUT_ARCHIVE_DIR = SAVE_ROOT / "mobile-packs"

for d in (SAVE_ROOT, MODELS_CACHE, OUT_ARCHIVE_DIR):
    d.mkdir(parents=True, exist_ok=True)

print(f"Repo: {REPO_DIR}")
print(f"Caché de modelos base: {MODELS_CACHE}")
print(f"Destino final del paquete: {OUT_ARCHIVE_DIR / PACK_TAG}")
"""
        ),
        md("## Paso 3 · Reutilizar o descargar modelos base verificados (Perch 2.0 + BirdNET+ V3.0 + Geomodel)"),
        code(
            """import hashlib, time, zipfile

def verify_hash(path: pathlib.Path, alg: str, expected: str):
    h = hashlib.new(alg)
    with open(path, "rb") as f:
        for ch in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(ch)
    got = h.hexdigest()
    assert got == expected, f"{alg} mismatch en {path.name}: {got} != {expected}"

def download_verified(url: str, dst: pathlib.Path, alg: str, expected: str, retries: int = 5):
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() and dst.stat().st_size > 0:
        try:
            verify_hash(dst, alg, expected)
            print(f"  OK (caché verificado) {dst.name} ({dst.stat().st_size/1e6:.1f} MB)")
            return dst
        except AssertionError:
            print(f"  Hash inválido en {dst.name}, re-descargando...")
            dst.unlink()
    part = dst.with_suffix(dst.suffix + ".part")
    for attempt in range(1, retries + 1):
        print(f"  Descargando {dst.name} (intento {attempt}/{retries})...", flush=True)
        res = subprocess.run(
            ["curl", "-fL", "--retry", "3", "--retry-delay", "3", "-o", str(part), url],
            check=False,
        )
        if res.returncode == 0 and part.exists() and part.stat().st_size > 0:
            verify_hash(part, alg, expected)
            part.replace(dst)
            print(f"  OK {dst.name} ({dst.stat().st_size/1e6:.1f} MB)")
            return dst
        time.sleep(min(20, 3 * attempt))
    raise RuntimeError(f"No se pudo descargar {url}")

perch_dir = MODELS_CACHE / "perch-v2"
bn3_dir = MODELS_CACHE / "birdnet-v3"

if INCLUDE_PERCH:
    download_verified(
        "https://huggingface.co/tphakala/Perch-v2/resolve/main/perch-v2-fp32-no-dft.onnx",
        perch_dir / "perch-v2-fp32-no-dft.onnx",
        "sha256", "4dcf71c18a147198545944bb5149697e89e3ad2e16637fa8f0edf6d13035a017",
    )

download_verified(
    "https://zenodo.org/api/records/24362980/files/BirdNET+_V3.0_Global_12K_FP32.onnx/content",
    bn3_dir / "BirdNET+_V3.0_Global_12K_FP32.onnx",
    "md5", "07c6b4948d7b7bd1e963dcbd03aa7afa",
)

geo_dir = bn3_dir / "geomodel"
if not list(geo_dir.rglob("*_FP32.onnx")):
    geo_zip = download_verified(
        "https://zenodo.org/api/records/24362980/files/BirdNET+_Geomodel_V3.0.5_Global_14K.zip/content",
        bn3_dir / "BirdNET+_Geomodel_V3.0.5_Global_14K.zip",
        "md5", "d30b7f51ad301889ab193a384c72f1a1",
    )
    geo_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(geo_zip) as zf:
        zf.extractall(geo_dir)
    print("  OK Geomodel extraído")
else:
    print("  OK (caché) Geomodel ya extraído")

# Enlazar los modelos base dentro del repo clonado sin duplicar archivos
for name, src_dir in (("perch-v2", perch_dir), ("birdnet-v3", bn3_dir)):
    if name == "perch-v2" and not INCLUDE_PERCH:
        continue
    dst_link = REPO_DIR / "models" / name
    if dst_link.is_symlink() or dst_link.exists():
        if dst_link.is_symlink():
            dst_link.unlink()
        else:
            shutil.rmtree(dst_link)
    dst_link.symlink_to(src_dir, target_is_directory=True)

print("Modelos base listos y enlazados.")
"""
        ),
        md("## Paso 4 · Compilar el paquete offline (`build_regional_mobile_pack.py`)"),
        code(
            """import json

cmd = [
    sys.executable,
    str(REPO_DIR / "scripts/v11/build_regional_mobile_pack.py"),
    "--region", REGION,
    "--quant", QUANT,
    "--head", HEAD,
]
if not INCLUDE_PERCH:
    cmd.append("--bn3-only")

print("Ejecutando:", " ".join(cmd))
subprocess.run(cmd, cwd=str(REPO_DIR), check=True)

PACK_DIR = REPO_DIR / "models/sota-v11/mobile-packs" / REGION
manifest = json.loads((PACK_DIR / "pack_manifest.json").read_text(encoding="utf-8"))
print(f"\\n=== RESUMEN DEL PAQUETE ({PACK_TAG}) ===")
print(f"Especies: {manifest['species_count']:,} | Cabeza: {manifest.get('head')} | Total: {manifest['total_mb']} MB")
for fname, info in manifest["files"].items():
    print(f"  {fname:45s} {info['mb']:7.2f} MB  sha256={info['sha256'][:12]}...")
"""
        ),
        md("## Paso 5 · Verificación de inferencia real en ONNX Runtime"),
        code(
            """import time
from math import gcd
import numpy as np
import onnxruntime as ort
import soundfile as sf
from scipy.signal import resample_poly

n_sp = manifest["species_count"]
provs = ["CPUExecutionProvider"]

# Cargar audio de prueba del repo (32 kHz mono) o clip sintético si no existe
sample_wav = REPO_DIR / "web/dist/example/bird.wav"
if sample_wav.exists():
    wav, sr = sf.read(str(sample_wav), dtype="float32", always_2d=False)
    if wav.ndim == 2:
        wav = wav.mean(axis=1)
    if sr != 32000:
        g = gcd(32000, sr)
        wav = resample_poly(wav, 32000 // g, sr // g).astype("float32")
else:
    wav = np.zeros(160000, dtype="float32")

def pad_clip(arr: np.ndarray, length: int) -> np.ndarray:
    out = np.zeros((1, length), dtype=np.float32)
    n = min(len(arr), length)
    out[0, :n] = arr[:n]
    return out

# 1. BirdNET+ V3.0 INT8
bn3_path = PACK_DIR / f"avescopio-v11-bn3-{REGION}-{QUANT}.onnx"
t0 = time.time()
s_bn3 = ort.InferenceSession(str(bn3_path), providers=provs)
bn3_in = s_bn3.get_inputs()[0].name
bn3_preds, bn3_logits, bn3_emb = s_bn3.run(["predictions", "logits", "embeddings"], {bn3_in: pad_clip(wav, 96000)})
t_bn3 = (time.time() - t0) * 1000
assert bn3_preds.shape == (1, n_sp) and np.isfinite(bn3_preds).all()
print(f"OK BN3      shape={bn3_preds.shape} emb={bn3_emb.shape} ({t_bn3:.0f} ms load+run)")

# 2. Geomodel FP16
geo_path = PACK_DIR / f"avescopio-v11-geomodel-{REGION}-fp16.onnx"
t0 = time.time()
s_geo = ort.InferenceSession(str(geo_path), providers=provs)
geo_in = s_geo.get_inputs()[0].name
geo_probs = s_geo.run(["probabilities"], {geo_in: np.array([[19.43, -99.13, 20.0]], dtype=np.float32)})[0]
t_geo = (time.time() - t0) * 1000
assert geo_probs.shape == (1, n_sp) and np.isfinite(geo_probs).all()
print(f"OK Geomodel shape={geo_probs.shape} ({t_geo:.0f} ms load+run)")

# 3. Perch 2.0 INT8 (si Dual)
if INCLUDE_PERCH:
    perch_path = PACK_DIR / f"avescopio-v11-perch-{REGION}-{QUANT}.onnx"
    t0 = time.time()
    s_p = ort.InferenceSession(str(perch_path), providers=provs)
    p_in = s_p.get_inputs()[0].name
    p_len = s_p.get_inputs()[0].shape[-1]
    p_len = p_len if isinstance(p_len, int) else 160000
    p_lab, p_emb = s_p.run(["label", "embedding"], {p_in: pad_clip(wav, p_len)})
    t_p = (time.time() - t0) * 1000
    assert p_lab.shape == (1, n_sp) and np.isfinite(p_lab).all()
    print(f"OK Perch    shape={p_lab.shape} emb={p_emb.shape} ({t_p:.0f} ms load+run)")

# 4. Mori v12 ONNX (temporal + presence)
if HEAD == "v12":
    s_t = ort.InferenceSession(str(PACK_DIR / "mori-v12-temporal-fp16.onnx"), providers=provs)
    s_pr = ort.InferenceSession(str(PACK_DIR / "mori-v12-presence.onnx"), providers=provs)
    rng = np.random.default_rng(7)
    x = rng.normal(0.0, 1.0, size=(4, 16, 32)).astype(np.float32)
    x[:, :, 12:15] = [1.0 if INCLUDE_PERCH else 0.0, 1.0, 0.0]
    out_t = s_t.run(["logits"], {"features": x})[0]
    out_p = s_pr.run(["presence_logits"], {"presence_features": rng.normal(0.0, 1.0, size=(4, 11)).astype(np.float32)})[0]
    assert out_t.shape == (4, 16) and np.isfinite(out_t).all()
    assert out_p.shape == (4,) and np.isfinite(out_p).all()
    print(f"OK Mori v12 temporal={out_t.shape} presence={out_p.shape}")

print("\\nVERIFICACIÓN COMPLETA: todos los modelos ONNX del paquete cargan y corren sin errores.")
"""
        ),
        md("## Paso 6 · Guardar en Google Drive y empaquetar `.zip`"),
        code(
            """import zipfile

DEST_DIR = OUT_ARCHIVE_DIR / PACK_TAG
if DEST_DIR.exists():
    shutil.rmtree(DEST_DIR)
shutil.copytree(PACK_DIR, DEST_DIR)
print(f"Paquete copiado a: {DEST_DIR}")

if CREATE_ZIP:
    zip_path = OUT_ARCHIVE_DIR / f"{PACK_TAG}.zip"
    if zip_path.exists():
        zip_path.unlink()
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_STORED) as zf:
        for p in sorted(DEST_DIR.iterdir()):
            if p.is_file():
                zf.write(p, arcname=f"{PACK_TAG}/{p.name}")
    print(f"ZIP listo (sin recompresión lenta): {zip_path} ({zip_path.stat().st_size/1e6:.2f} MB)")
    if DOWNLOAD_ZIP:
        from google.colab import files
        files.download(str(zip_path))
"""
        ),
    ]

    # Validar sintaxis Python de todas las celdas de código antes de escribir el .ipynb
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
                "name": "Mori_v12_Global_Dual_Pack.ipynb",
                "provenance": [],
            },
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
