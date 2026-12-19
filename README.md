<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/charts/banner-mori-nocturno.png">
  <source media="(prefers-color-scheme: light)" srcset="docs/charts/banner-mori-riso.png">
  <img alt="mori. — Almost Normal Labs" src="docs/charts/banner-mori-riso.png" width="100%">
</picture>

# mori. v1 — Almost Normal Labs

**Global, 100% Apache-2.0 bioacoustic species detector (`11,377` taxa / `9,788` birds).**  
*Listen. Identify. Document.*

`mori. v1` *(internal release `mori-v12-p1.1`)* is a `~2 MB` learned expert-gated head (`1.08 MB` standalone ONNX FP16) on top of open `32 kHz` Apache-2.0 foundations (**Google Perch 2.0**, **Cornell BirdNET+ V3.0 Global 12K**, and **Geomodel V3.0.5**).

- **`mori. v1`** — Full PC/server stack (`~760 MB` total including foundation models + `2.02 MB` head).
- **`mori. v1 Pocket`** — Offline ONNX pack (`opset 18`, per-channel INT8 + FP16, zero PyTorch, ready for ONNX Runtime Mobile / Python):
  - **Global Dual (`11,377` taxa, Perch + BN3 + Geomodel + v1 ONNX):** `182.43 MB`
  - **Regional Dual (e.g., Mexico `799` spp.):** `~72.2 MB`
  - **Regional Ultra-Light (e.g., Europe `633` spp., BN3 + Geomodel + v1 ONNX):** `~35.1 MB`

---

## mori. v1 & mori. v1 Pocket · 5-Continent Benchmark (WABAD v4 · Equal 3-View TTA)

Evaluated on **5 unseen held-out sites across 5 continents** (`DEVA` Oceania, `BMT` South America, `DONG` Asia, `BOLIN` Europe, `BUR` Africa — `5.48 h`, **equal 3-view TTA for every model**). Full report: [`docs/REPORT_MORI_V12.md`](docs/REPORT_MORI_V12.md) · weights & JSON: [`models/mori-v12/`](models/mori-v12/).

| Model (5 held-out sites, mean) | Size | Macro AP (≥3) | µAP | WinP | WinR | WinF1 | R@P80 | Ghost spp. |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **mori. v1 (PC · inductive)** | ~760 MB | **0.541** | **0.429** | 66.0% | **33.9%** | **0.422** | **0.244** | 36 |
| **mori. v1 Pocket (INT8 · inductive)**\* | **182.4 MB** | **0.519** | **0.419** | 59.8% | 33.0% | **0.388** | 0.142 | 78 |
| **mori. v1 Pocket (INT8 · adaptive)**\* | **182.4 MB** | 0.519 | 0.419 | 63.7% | 28.0% | 0.352 | 0.142 | 57 |
| v9 Dual Lineal | ~760 MB | 0.538 | 0.309 | **77.8%** | 19.3% | 0.262 | 0.184 | **8** |
| BirdMAE (BirdSet XCL, raw)\* | ~355 MB | 0.428 | 0.343 | 70.7% | 19.2% | 0.287 | 0.144 | 96 |
| ConvNeXT-Base (BirdSet XCL) + GeoV3\* | ~365 MB | 0.374 | 0.309 | 72.6% | 13.6% | 0.220 | 0.120 | 75 |
| Perch 2.0 + GeoV3 | 413 MB | 0.478 | 0.185 | 71.2% | 16.5% | 0.205 | 0.100 | 25 |
| BirdNET+ V3.0 + GeoV3 | 345 MB | 0.499 | 0.203 | 8.2% | 25.9% | 0.111 | 0.157 | 33 |

*\*Protocol note: `mori. v1 Pocket`, `BirdMAE (XCL)` and `ConvNeXT-Base (XCL)` were evaluated over per-site Geomodel candidate pools (~475 spp./site), while the PC reference table uses the fixed 1,500-species candidate catalog. `BirdMAE` is shown raw (uncalibrated `+GeoV3` drops its WinF1 to `0.192` and raises ghosts to `480`). `AudioProtoPNet-20 (XCL)` is pending re-run at smaller batch size (T4 15 GB VRAM OOM at `batch=32`).*

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/charts/03-resumen-5-continentes-nocturno.png">
  <source media="(prefers-color-scheme: light)" srcset="docs/charts/03-resumen-5-continentes-riso.png">
  <img alt="mori. v1 and mori. v1 Pocket vs Perch 2.0, BirdNET+ V3.0, BirdMAE and ConvNeXT across 5 continents" src="docs/charts/03-resumen-5-continentes-riso.png" width="100%">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/charts/02-tamano-vs-precision-nocturno.png">
  <source media="(prefers-color-scheme: light)" srcset="docs/charts/02-tamano-vs-precision-riso.png">
  <img alt="Model size vs Window F1 across 5 continents: mori. v1 Pocket at 182.4 MB" src="docs/charts/02-tamano-vs-precision-riso.png" width="100%">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/charts/04-paquetes-sin-conexion-nocturno.png">
  <source media="(prefers-color-scheme: light)" srcset="docs/charts/04-paquetes-sin-conexion-riso.png">
  <img alt="mori. v1 Pocket offline packs: 35.1 MB Europe, 72.2 MB Mexico, 182.4 MB Global" src="docs/charts/04-paquetes-sin-conexion-riso.png" width="100%">
</picture>

**Honest reading:** `mori. v1` achieves the best Window F1 on `5/5` sites (`0.422`, ~2× Perch 2.0, ~1.5× BirdMAE, ~1.9× ConvNeXT, ~3.8× BirdNET+ V3.0) and beats every evaluated foundation and external competitor on Macro AP (`0.541`). At `182.43 MB` (4.2× smaller, zero PyTorch), **`mori. v1 Pocket`** retains `95.9%` of Macro AP (`0.519`) and `92.0%` of Window F1 (`0.388`), still outperforming full-size Perch 2.0, BirdNET+ V3.0, BirdMAE and ConvNeXT. Main trade-off: `mori. v1` reports more ghost species (`36` PC; `78` Pocket inductive / `57` Pocket adaptive) than `v9 Dual` (`8`) or Perch 2.0 (`25`).

---

## Quickstart

### 1. Build `mori. v1 Pocket` Offline Packs (`INT8`, opset 18, zero custom ops, standalone `1.08 MB` v1 ONNX head)
```bash
# Global Dual INT8 (11,377 taxa -> 182.43 MB total)
python scripts/v11/build_regional_mobile_pack.py --region global --quant int8 --head v12

# Regional Dual INT8 (e.g., Mexico 799 -> ~72.2 MB total)
python scripts/v11/build_regional_mobile_pack.py --region mexico --quant int8 --head v12

# Full Planet BN3-only + v1 ONNX (11,377 taxa -> ~99.0 MB)
python scripts/v11/build_regional_mobile_pack.py --region global --bn3-only --quant int8 --head v12

# Regional Ultra-Light BN3-only + v1 ONNX (e.g., Europe 633 spp. -> ~35.1 MB)
python scripts/v11/build_regional_mobile_pack.py --region europe --bn3-only --quant int8 --head v12
```

### 2. Google Colab Notebooks (One-Click Reproducible)
- **Build `mori. v1 Pocket` (Global Dual INT8, 182.43 MB):** [Open in Colab](https://colab.research.google.com/github/almost-normal-labs/mori/blob/main/notebooks/Mori_v12_Global_Dual_Pack.ipynb)
- **All-in-One Benchmark & Release Suite (`mori. v1 Pocket` + BirdSet XCL competitors):** [Open in Colab](https://colab.research.google.com/github/almost-normal-labs/mori/blob/main/notebooks/Mori_v1_Overnight_Suite.ipynb)

### 3. Local PC Server & Tests
```bash
pip install -r requirements.txt
python -m avescopio.sota_server --preload

# Verify mori. v1 standalone ONNX exports (checksums + dynamic shapes)
python -m unittest tests/test_v12_onnx_export.py

# Legacy web/dist/ pure-JS unit tests (TF.js / v11 frontend)
node --test tests/v11-fusion.test.cjs tests/audio-core.test.cjs tests/batch-queue.test.cjs tests/campaign-records.test.cjs tests/custom-head.test.cjs tests/fft-compatible.test.cjs tests/notebook-store.test.cjs tests/notebook.test.cjs tests/offline.test.cjs tests/app-integration.test.cjs
```

> **Status note on `web/dist/`:** the bundled browser UI in `web/dist/` is the legacy TF.js / v11 web prototype. `mori. v1 Pocket` ONNX packs are built for native **ONNX Runtime Mobile** (Android/iOS) and Python runtimes; an `onnxruntime-web` runner for `mori. v1 Pocket` is not yet wired into `web/dist/`.

---

## Archive · Legacy v11 Reference (Different Protocol)

Previous `v11` Noisy-OR / Hierarchical results (evaluated with dense TTA on v11 only across 5 held-out sites + Mexico 799) are preserved in [`docs/PAPER_MORI_GLOBAL.md`](docs/PAPER_MORI_GLOBAL.md) and [`models/sota-v11/report-global-6continents.json`](models/sota-v11/report-global-6continents.json). They are **not** directly comparable to the equal-TTA `mori. v1` table above.

---

## Documentation & Open Science
- [mori. v1 Official Report (`mori-v12-p1.1`)](docs/REPORT_MORI_V12.md)
- [Technical Paper (v11 Archive)](docs/PAPER_MORI_GLOBAL.md)
- [Model Card](docs/MODEL_CARD.md)
- [Licenses, Attribution & Dataset Provenance](docs/LICENSE_AND_PROVENANCE.md)

*Note: the `mori. v1` head (`models/mori-v12/mori-v12-p1.pt`, 2.02 MB, plus standalone ONNX exports `mori-v12-temporal-fp16.onnx`, 1.08 MB, and `mori-v12-presence.onnx`, 4 KB) is versioned in this repository. Foundation weights (`Perch 2.0`, `BirdNET+ V3.0`, `Geomodel V3.0.5`) and compiled `mori. v1 Pocket` `.onnx` packs are distributed separately (Hugging Face / Zenodo) to keep this Git repository lightweight; internal package paths retain `avescopio` / `mori-v12` for backward compatibility.*

---

**License:** Apache-2.0 · **Organization:** [Almost Normal Labs](https://github.com/almost-normal-labs)
