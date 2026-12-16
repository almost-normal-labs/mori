# mori. — Almost Normal Labs

**Global, 100% Apache-2.0 bioacoustic species detector (`11,377` taxa / `9,788` birds) for PC & Offline Mobile.**  
*Listen. Identify. Document.*

Mori Global v11 combines two complementary `32 kHz` Apache-2.0 foundation models (**Google Perch 2.0** + **Cornell BirdNET+ V3.0 Global 12K**), **Geomodel V3.0.5** Bayesian log-odds priors, an **8-parameter Calibrated Noisy-OR fusion**, and a **two-stage hierarchical presence & activity decoder** (`153` parameters; `v11_fusion_params.json` is `6.34 KB`, pure NumPy & pure JavaScript).

Evaluated across **6 inhabited continents** (`531` real recordings, `10.90 h`, `247` distinct wild species across 5 sites never used for calibration plus `84` wild species in Mexico), Mori Global v11 outperforms the two open foundation models it builds on (Google Perch 2.0 and Cornell BirdNET+ V3.0) in **Macro AP on 6/6 evaluated sites** and in **Window F1 on 5/6 sites** (BirdNET+ V3.0 achieves higher Window F1 on Doñana, Europe: `0.372` vs `0.356` hierarchical / `0.361` Noisy-OR), while producing fewer total absent ghost species across the 5 held-out sites combined (`55` vs `66` and `71`; per-site, Perch 2.0 produces fewer in Pantanal and New Caledonia). Note that in the published v11 table, v11 sacrifices window precision (`62.7%` vs `66–69%`) to gain recall and F1, does not improve Macro AP over linear fusion `v9` (`0.5024` vs `0.5046`), and uses dense 3-view TTA on v11 only; an equal-compute TTA protocol and external competitor benchmarks are being established for v12.

---

## New · Mori v12 (`mori-v12-p1.1`, 2026-12-15)

A `~2 MB` learned expert-gated head over the same open foundations (Perch 2.0 + BirdNET+ V3.0 + Geomodel V3.0.5), trained leave-site-out on 6 WABAD v4 sites and evaluated on 5 held-out sites on 5 continents with **equal 3-view TTA for every model** ([full report](docs/REPORT_MORI_V12.md) · [weights & JSON](models/mori-v12/)).

| Model (5 held-out sites, mean) | Macro AP (≥3) | WinP | WinR | WinF1 | R@P80 | Ghost spp. |
|---|---:|---:|---:|---:|---:|---:|
| Perch 2.0 + GeoV3 | 0.478 | 71.2% | 16.5% | 0.205 | 0.100 | 25 |
| BirdNET+ V3.0 + GeoV3 | 0.499 | 8.2% | 25.9% | 0.111 | 0.157 | 33 |
| v9 Dual Lineal | 0.538 | **77.8%** | 19.3% | 0.262 | 0.184 | **8** |
| v11 Noisy-OR | 0.522 | 7.7% | 28.3% | 0.105 | 0.157 | 49 |
| **Mori v12 · inductive** | **0.541** | 66.0% | **33.9%** | **0.422** | **0.244** | 36 |

v12 has the best Window F1 on 5/5 sites and beats Perch 2.0, BirdNET+ V3.0 and v11 in Macro AP on 5/5 sites. Its Macro AP is statistically tied with v9 (higher on 2/5 sites), and it reports more ghost species than v9, Perch 2.0 and BirdNET+ V3.0. BirdCODE was not used in this run; Mexico 799 and the mobile packs still refer to v11. These numbers use a different protocol from the v11 table below and are not directly comparable to it.

---

## Mori Global v11 · Key Results (5 Sites Never Used for Calibration · 329 Recordings · 247 Distinct Wild Species)

*Note on geographic split: calibration used 4 Americas/Pacific sites (`ARD` Argentina, `CRUZ` Costa Rica, `DUNAS` Brazil, `PUUL` Hawaii) and validation used `SPMCO` (Colombia) and `CB` (Canada). Thus all 5 test sites are held-out sites never used for calibration, while Asia, Europe, and Africa are completely unseen continents (23 of the 247 mapped species also appear in calibration/validation sites).*

| Model (`100% Apache-2.0`) | Macro AP | WinP | WinR | WinF1 | RecSpR | Total Ghost Spp. (5 sites) |
|---|---:|---:|---:|---:|---:|---:|
| Google Perch 2.0 + GeoV3 (`413 MB`) | 0.4257 | 69.4% | 18.5% | 0.226 | 26.3% | 71 |
| Cornell BirdNET+ V3.0 + GeoV3 (`345 MB`) | 0.4677 | 66.2% | 28.2% | 0.336 | 41.0% | 66 |
| **Mori · Científico (`v9 Dual`)** | **0.5046** | **74.6%** | 21.0% | 0.273 | 29.7% | **39** |
| **Mori Global v11 · Noisy-OR (`@0.50`)** | 0.5024 | 66.8% | 28.7% | 0.346 | 39.9% | 61 |
| **Mori Global v11 · Jerárquico (`Investigador`)** | 0.5024 | 62.7% | **32.5%** | **0.370** | 37.6% | **55** |

On the **Mexico 799 development benchmark** (`202` recordings, `5.42 h`, `84` wild species, evaluated iteratively across v9–v11), **Mori Dual Mobile INT8 (`71.1 MB`)** reaches `0.6937` Macro AP (vs `0.7015` for v11 PC, `0.6650` for BirdNET+ V3.0, and `0.5939` for Perch 2.0):
- **Jerárquico preset:** `63.9%` WinR, `0.670` WinF1, `85.7%` expedition species recovery (`72/84`), `21/715` ghost species.
- **Excursionista preset:** `60.7%` WinR, `0.664` WinF1, `90.5%` expedition species recovery (`76/84`), `40/715` ghost species.

---

## Quickstart

### 1. PC Global Server (`11,377` taxa, 3 sensitivities: `cientifico`, `investigador`, `excursionista`)
```bash
pip install -r requirements.txt
python -m avescopio.sota_server --preload
```

### 2. Compile Offline Mobile Packs (`<3 s`, INT8, opset 18, zero custom ops, now with Mori v12 ONNX `~1.08 MB`)
```bash
# Regional Dual INT8 with Mori v12 ONNX (e.g., Mexico 799 -> ~72.2 MB total)
python scripts/v11/build_regional_mobile_pack.py --region mexico --quant int8 --head v12

# Full Planet BN3-only + Mori v12 ONNX (11,377 taxa -> ~99.0 MB)
python scripts/v11/build_regional_mobile_pack.py --region global --bn3-only --quant int8 --head v12

# Regional Ultra-Light BN3-only + Mori v12 ONNX (e.g., Europe 633 spp. -> ~35.1 MB)
python scripts/v11/build_regional_mobile_pack.py --region europe --bn3-only --quant int8 --head v12
```

### 3. Tests (Unit vs Weight-Dependent Integration)
```bash
# Pure-JS unit tests (no external model weights required)
node --test tests/v11-fusion.test.cjs tests/audio-core.test.cjs tests/batch-queue.test.cjs tests/campaign-records.test.cjs tests/custom-head.test.cjs tests/fft-compatible.test.cjs tests/notebook-store.test.cjs tests/notebook.test.cjs tests/offline.test.cjs tests/app-integration.test.cjs

# Weight-dependent CPU inference test (automatically skipped unless web/dist/models/birdnet weights are installed)
node --test tests/inference-cpu.test.cjs
```

---

## Documentation & Open Science
- [Mori v12 Official Report](docs/REPORT_MORI_V12.md)
- [Full Technical Paper](docs/PAPER_MORI_GLOBAL.md)
- [Model Card](docs/MODEL_CARD.md)
- [Licenses, Attribution & Dataset Provenance](docs/LICENSE_AND_PROVENANCE.md)

*Note: the Mori v12 head (`models/mori-v12/mori-v12-p1.pt`, 2.02 MB, plus standalone ONNX exports `mori-v12-temporal-fp16.onnx`, 1.08 MB, and `mori-v12-presence.onnx`, 4 KB) is versioned in this repository. Foundation weights (`Perch 2.0`, `BirdNET+ V3.0`, `Geomodel V3.0.5`) and compiled offline mobile `.onnx` packs are distributed separately (Hugging Face / Zenodo) to keep this Git repository lightweight; internal Python package paths retain codename `avescopio` for backward compatibility.*

---

**License:** Apache-2.0 · **Organization:** [Almost Normal Labs](https://github.com/almost-normal-labs)
