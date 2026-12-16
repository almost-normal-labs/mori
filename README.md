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

## mori. v1 · Official Held-Out Benchmark (5 Continents · Equal 3-View TTA)

Trained leave-site-out on 6 WABAD v4 sites and evaluated on **5 unseen held-out sites across 5 continents** (`DEVA` Oceania, `BMT` South America, `DONG` Asia, `BOLIN` Europe, `BUR` Africa — `5.48 h`, **equal 3-view TTA for every model**). Full report: [`docs/REPORT_MORI_V12.md`](docs/REPORT_MORI_V12.md) · weights & JSON: [`models/mori-v12/`](models/mori-v12/).

| Model (5 held-out sites, mean) | Macro AP (≥3) | WinP | WinR | WinF1 | R@P80 | Ghost spp. |
|---|---:|---:|---:|---:|---:|---:|
| Perch 2.0 + GeoV3 | 0.478 | 71.2% | 16.5% | 0.205 | 0.100 | 25 |
| BirdNET+ V3.0 + GeoV3 | 0.499 | 8.2% | 25.9% | 0.111 | 0.157 | 33 |
| v9 Dual Lineal | 0.538 | **77.8%** | 19.3% | 0.262 | 0.184 | **8** |
| v11 Noisy-OR | 0.522 | 7.7% | 28.3% | 0.105 | 0.157 | 49 |
| **mori. v1 · inductive (default)** | **0.541** | 66.0% | **33.9%** | **0.422** | **0.244** | 36 |

**Honest reading:** `mori. v1` achieves the best Window F1 on `5/5` sites (~2× Perch 2.0, ~3.8× BirdNET+ V3.0) and beats Perch 2.0, BirdNET+ V3.0 and v11 in Macro AP on `5/5` sites. Its Macro AP is statistically tied with `v9 Dual` (higher on `2/5` sites), and it reports more ghost species (`36`) than `v9` (`8`), Perch 2.0 (`25`) and BirdNET+ V3.0 (`33`).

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
- **Evaluate `mori. v1 Pocket` (5 continents) & package for HF/Zenodo:** [Open in Colab](https://colab.research.google.com/github/almost-normal-labs/mori/blob/main/notebooks/Mori_v12_Global_Dual_Eval_And_Publish.ipynb)
- **External Competitors Benchmark (AudioProtoPNet-20 · ConvNeXT-Base · BirdMAE):** [Open in Colab](https://colab.research.google.com/github/almost-normal-labs/mori/blob/main/notebooks/Mori_v1_External_Competitors_Benchmark.ipynb)

### 3. Local PC Server & Tests
```bash
pip install -r requirements.txt
python -m avescopio.sota_server --preload

# Verify mori. v1 standalone ONNX exports (checksums + dynamic shapes)
pytest tests/test_v12_onnx_export.py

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
