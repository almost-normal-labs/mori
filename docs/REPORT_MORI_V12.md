# mori. v1 — Official Evaluation Report (internal release `mori-v12-p1.1`)

- **Organization:** Almost Normal Labs · **Product:** mori.
- **Naming:** `mori. v1` is the public name of the full PC/server model; its technical release ID is `mori-v12-p1.1`, so file names, scripts and JSON keys keep `v12` (`models/mori-v12/`, `scripts/v12/`, `report_v12_*.json`). `mori. v1 Pocket` is the quantized offline ONNX packaging of the same head (see §6). In this report, “v12” in table keys and paths refers to `mori. v1`.
- **Release:** `mori-v12-p1.1` (2026-12-15) · **License:** `Apache-2.0`
- **Artifacts:** [`models/mori-v12/`](../models/mori-v12/)
  - `mori-v12-p1.pt` — final head weights + embedded manifest (`2,116,791` bytes, ~`2.0 MB`, SHA-256 `4b014a38993440763087221761feeabe2d8acf8a7afde082090d36c40a6bfd89`)
  - `manifest.json` — training config, feature list, per-fold OOF metrics, calibration and preset selection
  - `report_v12_vs_baselines_completo.json` — full per-site, per-model metrics (this report is a summary of it)
- **Reproduce:** `python scripts/v12/run_v12_local_full.py --stage all --folds 3 --protocols site` (local CUDA), or `notebooks/Mori_v12_Completo.ipynb` (Colab).

---

## 1. What mori. v1 is

`mori. v1` is a small learned **expert-gated head** (~2 MB) on top of the same open `32 kHz` foundations used by v11 — **Google Perch 2.0**, **Cornell BirdNET+ V3.0 Global 12K** and **Geomodel V3.0.5** — that replaces v11's hand-fitted Noisy-OR + hierarchical decoder.

- **Inputs (32 species-agnostic features per window × candidate):** per-expert logits, temporal std and margins, pairwise expert disagreement, expert availability flags, local / recording-level context (`block = 128`, `halo = 32` windows), embedding similarity and support, SNR / noise / activity / polyphony, SED peak & sharpness, and the Geomodel log-odds delta.
- **Architecture:** gating MLP over experts + per-window MLP, expert dropout `0.15`, group bias, post-hoc calibration.
- **Experts in this release:** Perch 2.0 + BirdNET+ V3.0 + Geomodel. The **BirdCODE slot is reserved but empty** (`has_birdcode = 0` for every window) — the adapter exists (`scripts/v12/birdcode_adapter.py`) but no BirdCODE features were extracted for this run.
- **Presets:** `inductive` (default, selected by validation NLL `0.00302`), `adaptive_half`, `adaptive` (per-recording adaptation, `0.00312`).

## 2. Training protocol (as actually run)

| Setting | Value |
|---|---|
| Training sites (WABAD v4) | `ARD` (AR), `DUNAS` (BR), `SPMCO` (CO), `CRUZ` (CR), `CB` (CA), `PUUL` (HI) |
| Out-of-fold scheme | leave-site-out, `3` folds × `2` inner folds, protocol `site` only |
| Seeds | `7`, `19`, `42` (ensembled) |
| Optimisation | `8` epochs, batch `512`, BCE, CUDA |
| Candidate columns | `1,500` taxa selected from the reconciled `mori. v1` (v12) catalog |
| Config hash / dataset id | `1bfcfa91d794e98c` / `1297cf5c32006cde` |

> The runner's defaults (`5` folds, `site + continent` protocols) were **not** used for this release; a continent-held-out protocol is still pending.

## 3. Held-out benchmark — 5 sites, 5 continents, never used for training

Sites: `DEVA` New Caledonia (Oceania, 0.50 h) · `BMT` Pantanal, Brazil (South America, 1.00 h) · `DONG` Cát Tiên, Vietnam (Asia, 1.00 h) · `BOLIN` Doñana, Spain (Europe, 1.48 h) · `BUR` Burkina Faso (Africa, 1.50 h). Total `5.48 h`.

**Equal-TTA protocol:** every baseline gets the same 3-view TTA; Macro AP is computed over species with **≥ 3 positive windows** per site (`96` site-species in total), so absolute AP values are **not comparable** to the v11 Table 1 (different species filter and TTA protocol).

### Table A · 5-site macro mean

| Model | Macro AP (≥3) | µAP | WinP | WinR | WinF1 | R@P80 | Event-F1 (IoU 0.3) | Rec-level AP | Brier | Ghost spp. (total) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Perch 2.0 + GeoV3 | 0.4784 | 0.185 | 71.2% | 16.5% | 0.205 | 0.100 | 0.062 | 0.260 | 0.00075 | 25 |
| BirdNET+ V3.0 + GeoV3 | 0.4993 | 0.203 | 8.2% | 25.9% | 0.111 | 0.157 | 0.120 | 0.322 | 0.00266 | 33 |
| v9 Dual Lineal | 0.5377 | 0.309 | **77.8%** | 19.3% | 0.262 | 0.184 | 0.116 | 0.428 | 0.00050 | **8** |
| v11 Noisy-OR | 0.5217 | 0.208 | 7.7% | 28.3% | 0.105 | 0.157 | 0.111 | 0.311 | 0.00653 | 49 |
| **mori. v1 · inductive (default)** | **0.5410** | **0.429** | 66.0% | 33.9% | 0.422 | **0.244** | **0.163** | 0.485 | **0.00047** | 36 |
| mori. v1 · adaptive | 0.5408 | 0.429 | 63.9% | **35.4%** | **0.430** | 0.243 | 0.159 | **0.485** | 0.00048 | 42 |

### Table B · Per site (Macro AP ≥3 / Window F1 / ghost species)

| Site | Spp. ≥3 | Perch 2.0 | BirdNET+ V3.0 | v9 Dual | v11 Noisy-OR | **mori. v1 inductive** |
|---|---:|---|---|---|---|---|
| `DEVA` Oceania | 7 | 0.675 / 0.141 / 2 | 0.757 / 0.034 / 3 | **0.777** / 0.166 / **1** | 0.757 / 0.032 / 4 | 0.766 / **0.522** / 2 |
| `BMT` South America | 41 | 0.381 / 0.291 / 3 | 0.460 / 0.358 / 9 | **0.482** / 0.480 / **1** | 0.468 / 0.362 / 10 | 0.473 / **0.609** / 11 |
| `DONG` Asia | 18 | 0.440 / 0.063 / 1 | 0.466 / 0.053 / 3 | 0.495 / 0.080 / **0** | 0.491 / 0.044 / 8 | **0.531** / **0.141** / 5 |
| `BOLIN` Europe | 19 | 0.357 / 0.432 / 16 | 0.344 / 0.063 / 13 | 0.381 / 0.468 / **5** | 0.373 / 0.044 / 18 | **0.395** / **0.475** / 9 |
| `BUR` Africa | 11 | 0.539 / 0.098 / 3 | 0.471 / 0.048 / 5 | **0.554** / 0.116 / **1** | 0.520 / 0.042 / 9 | 0.540 / **0.361** / 9 |

## 4. Reading the results honestly

**Where mori. v1 wins**
- **Window F1 is best on 5/5 sites** and the mean rises from `0.262` (v9, best previous) to `0.422` (+61%), roughly **2×** the foundation models alone.
- **Macro AP is above both foundation models and above v11 on 5/5 sites**; the mean (`0.541`) is the highest of all systems.
- **R@P80** (`0.244` vs `0.184`), **micro AP** (`0.429` vs `0.309`), **event F1** and **recording-level AP** improve clearly; calibration (Brier) is the best measured.
- Expedition species recovery: `66/104` site-species found (inductive) vs `50/104` for v9.

**Where mori. v1 does not win**
- **Macro AP vs v9 Dual Lineal:** mori. v1 is higher on only **2/5 sites** (`DONG`, `BOLIN`); v9 is higher on `DEVA`, `BMT` and `BUR`. The mean gap (`+0.003`) is far below what these small sites (`0.5–1.5 h`, no confidence intervals) can resolve — treat AP as **tied** with v9.
- **Ghost species:** mori. v1 reports `36` absent species across the 5 sites — **more than v9 (`8`), Perch 2.0 (`25`) and BirdNET+ V3.0 (`33`)**; only v11 (`49`) produces more. Window precision (`66%`) is below v9 (`78%`) and Perch (`71%`).
- The `adaptive` preset trades a little precision for recall (`+0.008` WinF1) and adds `6` ghost species; `inductive` stays the default.
- BirdCODE was not part of this run, and no external competitor (e.g., AudioProtoPNet, ConvNeXT-Base, BirdMAE) has been benchmarked yet: the Colab notebook `notebooks/Mori_v1_External_Competitors_Benchmark.ipynb` exists, but its result (`report_mori_v1_vs_external_competitors.json`) is not in the repository. The Mexico 799 benchmark and the `mori. v1 Pocket` INT8 packs have **not** been re-evaluated (no `report_v12_global_dual_int8.json` yet); v11 remains the reference for those numbers.

## 5. Size

The `mori. v1` head is `~2.0 MB` (vs `6.34 KB` for the v11 fusion parameters). Deployment still requires the foundation models (Perch 2.0 + BirdNET+ V3.0 + Geomodel, distributed separately), so the end-to-end footprint is dominated by them, exactly as in v11.

## 6. mori. v1 Pocket (offline packaging)

`mori. v1 Pocket` bundles the standalone ONNX head (`mori-v12-temporal-fp16.onnx`, `1.08 MB`; `mori-v12-presence.onnx`, `4 KB`; `mori-v12-runtime-meta.json`) with quantized foundations: ONNX opset 18, per-channel INT8 + FP16, no PyTorch and no custom ops. Built with `scripts/v11/build_regional_mobile_pack.py --head v12`.

| Pack | Foundations | Coverage | Size |
|---|---|---:|---:|
| Global Dual | Perch 2.0 + BirdNET+ V3.0 + Geomodel V3.0.5 | `11,377` taxa | `182.43 MB` |
| Mexico Dual | Perch 2.0 + BirdNET+ V3.0 + Geomodel V3.0.5 | `799` spp. | `~72.2 MB` |
| Europe light | BirdNET+ V3.0 + Geomodel V3.0.5 (no Perch) | `633` spp. | `~35.1 MB` |

**Status:** the packs target **ONNX Runtime Mobile (Android/iOS)** and **Python**. The browser UI in `web/dist/` is the legacy TF.js / v11 prototype and does not run `mori. v1 Pocket`. The accuracy figures in §3 were measured with the full-precision PC stack; INT8 parity of the Pocket packs on the 5 held-out sites has not been published yet.
