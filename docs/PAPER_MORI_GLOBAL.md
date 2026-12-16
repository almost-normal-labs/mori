# Mori Global v11: An Open-Source, Apache-2.0 Dual-Foundation Bioacoustic Engine for Global Field Expeditions and Offline Mobile Deployment

**Author / Organization:** Erick Sandoval — **Almost Normal Labs** (`mori.`, internal package codename `avescopio`)  
**Date:** December 12, 2026  
**License:** Code, calibrated fusion (`8` fusion parameters + `153` presence-head parameters; `v11_fusion_params.json` = `6.34 KB`), pure-JS decoder, and foundation weights are `Apache-2.0` (see `LICENSE_AND_PROVENANCE.md` for dataset notices).  
**Taxonomic Coverage:** `11,377` global taxa (`9,788` bird species — ~89% of ~11,000 world bird species, nearly 9 in 10 — plus amphibians, insects, and mammals) at `32 kHz` native sample rate.

---

## Abstract

Passive acoustic monitoring (PAM) and citizen-science birding rely heavily on single-backbone classifiers that trade off precision against recall or carry restrictive non-commercial licenses (`CC BY-NC-SA`). We present **Mori Global v11** (by **Almost Normal Labs**), an open-science, **100% Apache-2.0** bioacoustic identification architecture combining two complementary `32 kHz` foundation models (**Google DeepMind Perch 2.0** and **Cornell BirdNET+ V3.0 Global 12K**) with **Geomodel V3.0.5** soft Bayesian log-odds priors, **dense multi-hop temporal TTA** (`0.50 s / 0.75 s`), a **species-agnostic 8-parameter Calibrated Noisy-OR fusion** trained under candidate-set prevalence, and a **two-stage hierarchical recording-presence and conditioned activity decoder** (`153` parameters; `6.34 KB` JSON total). Evaluated across **6 sites spanning 6 inhabited continents** (`531` real recordings, `10.90 h`: 5 held-out sites never used for calibration across Brazil, Spain, Burkina Faso, Vietnam, and New Caledonia totaling `329` recordings and `247` distinct mapped wild species, plus the `202`-recording / `84`-species Mexico development benchmark), Mori Global v11 outperforms the two open foundation models it combines (Google Perch 2.0 and Cornell BirdNET+ V3.0) in **Macro AP on all 6 evaluated sites** (`+0.0767` over Perch 2.0 and `+0.0347` over BirdNET+ V3.0 across the 5 held-out sites) and in **Window F1 on 5 of 6 sites** (`0.3705` vs `0.3364` BirdNET+ V3.0 and `0.2258` Perch 2.0 macro mean; BirdNET+ V3.0 wins Window F1 in Doñana, Europe: `0.3722` vs `0.3557` hierarchical / `0.3608` Noisy-OR), while producing fewer total absent ghost species across the 5 held-out sites combined (`55` vs `66` and `71`; per-site, Perch 2.0 produces fewer in Pantanal and New Caledonia). On the Mexico development benchmark, Mori also outperforms legacy BirdNET 2.4 (`0.5003` AP). Furthermore, via exact head pruning without retraining and per-channel INT8 weight packing, we compile a **`71.1 MB` Dual Offline Mobile** bundle (`0.6937` Macro AP vs `0.7015` v11 PC in Mexico: `63.9%` WinR / `0.670` WinF1 / `72/84` species in the Hierarchical preset, or `60.7%` WinR / `0.664` WinF1 / `76/84` [90.5%] expedition species recovery in the Excursionista preset), **`34 MB` ultra-light regional packs** (e.g., Europe `633` species in `34.0 MB`), and a **`97.9 MB` Full Planet (`11,377` taxa) Offline Mobile pack** with exact (`<10⁻⁴`) pure-JavaScript numerical parity for the fusion and presence head.

*Methodological caveats (addressed in the P0/v12 protocol):* (1) the two baselines compared globally are Mori's own constituent foundation models rather than external systems (e.g., BirdCODE, AudioProtoPNet); (2) in the v11 table below, v11 uses 3-view dense TTA while standalone baselines and `v9` run single-view, and each site evaluates a regional universe (`134–654` classes) rather than all `11,377` taxa; (3) compared to linear fusion `v9`, v11 trades slightly lower Macro AP (`0.5024` vs `0.5046`) and lower window precision (`62.7%` vs `74.6%`) for higher recall and F1; and (4) sites are small (`0.5–1.5 h`) without confidence intervals, so AP gaps `<0.02` should be interpreted cautiously.

---

## 1. Architecture & Methodology

### 1.1 Unified Global Catalog & Taxonomic Reconciliation (`11,377` Taxa)
- Built reproducibly by `avescopio/scripts/v11/build_global_catalog.py` (`avescopio_global_catalog.json`, SHA-256 `aa376b29dbac...`).
- **Dual coverage (`Perch 2.0 ∩ BirdNET+ V3.0`):** `11,063` taxa (`9,474` birds + `1,589` non-bird vocal fauna).
- **Single-model birds (`BirdNET+ V3.0`-only):** `314` bird species explicitly masked (`has_perch = False`) so single-model taxa never incur a Perch negative-logit penalty.
- **Geographic prior coverage (`Geomodel V3.0.5`):** `10,803` exact matches + `1` explicit fallback (`Tyto furcata → Tyto alba`).
- **Versioned taxonomic reconciliation (`taxonomic_reconciliation.json`):** maps legacy/WABAD synonyms (e.g., *Psilorhinus morio → Cyanocorax morio*, *Habia fuscicauda → Driophlox fuscicauda*, *Empidonax occidentalis → Empidonax difficilis*) and documents `32` inverted-timestamp boxes repaired in `SPMCO`.

### 1.2 Species-Agnostic Calibrated Noisy-OR Fusion (`8` Parameters)
Linear logit addition (`0.45·z_P + 0.70·z_B`) severely penalizes single-model detections when one foundation model misses a vocalization (`z_B = +3.0`, `z_P = -8.0` collapses from `95.3%` to `18.2%`). Across 4 fusion ablations trained with unbiased binary cross-entropy on `1,353,880` real soundscape windows (`1.39%` positive rate across 4 disjoint Americas sites: `ARD` Argentina, `CRUZ` Costa Rica, `DUNAS` Brazil, `PUUL` Hawaii) and selected on 2 disjoint validation sites (`SPMCO` Colombia, `CB` Canada) using field utility `J = 0.30·AP + 0.30·R@P75 + 0.20·R@P80 + 0.20·RecSpR@RecSpP80`:

- **Calibrated Noisy-OR (`8` parameters)** won validation (`J = 0.4523`, `RecSpR@P80 = 56.06%`, `24` absent species), outperforming Linear (`J = 0.4488`), LogSumExp (`0.4483`), and an over-parameterized MLP MoE (`0.4412`).
- Formulation in log-space (numerically exact, zero underflow):
  $$u_B = \mathrm{softplus}(a_B) z_B + b_B, \quad u_P = \mathrm{softplus}(a_P) z_P + b_P$$
  $$s = \alpha\,\mathrm{softplus}(u_B) + \beta\,\mathrm{softplus}(u_P), \quad z_{\mathrm{OR}} = s + \log(1 - e^{-s}) + w_g g + b$$
- For single-model species (`has_perch = False`), the engine cleanly evaluates `z_B + w_g g`.

### 1.3 Candidate Union & Two-Stage Hierarchical Decoding
- **Candidate Union:** replacing fused pre-filtering with the union of individual foundation peaks (`max(z_P, z_B) >= -4.2`) raised positive-window coverage on unseen validation from **`89.94% → 99.58%`**.
- **Stage A (Recording Presence `q_rc`):** combines 3 temporally independent peaks (`min_sep >= 4.5 s`), top-5 mean, geographic log-odds `g`, and a recording-length term `log(1 + T)` to control false-species inflation on long continuous recordings.
- **Stage B (Conditioned Activity Rescue):** lowers the window activity cutoff (`l = 0.22`) *only* for species already confirmed by Stage A (`q_rc >= 0.55`) with local acoustic evidence (`max(z_B, z_P) >= -2.0`).
- **One Model, Three User Sensitivities:** `cientifico` (ultra-clean strict), `investigador` (balanced hierarchical — default), and `excursionista` (high expedition recall).

---

## 2. 6-Site Global Benchmark

All 5 held-out sites were downloaded directly from WABAD v4 (Zenodo `20513304`) and evaluated with zero site-specific tuning. Because calibration used `ARD` (Argentina), `CRUZ` (Costa Rica), `DUNAS` (Brazil), and `PUUL` (Hawaii) and validation used `SPMCO` (Colombia) and `CB` (Canada), **all 5 test sites are never-calibrated sites**, while **Asia, Europe, and Africa are completely unseen continents** (South America and Oceania were represented in calibration by different sites; 23 of the 247 distinct mapped species also appear in calibration/validation sites).

### Table 1 · Five Sites Never Used for Calibration (`329` recordings, `5.48 h`, `247` distinct mapped wild species / `250` site-species pairs)

| Continent / Site | Spp. | Perch 2.0 AP / WinF1 | BirdNET+ V3.0 AP / WinF1 | **v9.0 Dual (Strict) AP / Aus** | **v11 Global Noisy-OR AP / WinF1** | **v11 Global Hierarchical WinR / WinF1 / Aus** |
|---|---:|---|---|---|---|---|
| **Oceania** (`DEVA`, New Caledonia, 0.50 h) | 18 | 0.6136 / 0.230 | 0.6929 / 0.381 | **0.7161** / 1 | 0.7088 / 0.400 | **32.1%** / **0.438** / 2 |
| **South America** (`BMT`, Pantanal Brazil, 1.00 h) | 91 | 0.3629 / 0.277 | 0.4702 / 0.559 | **0.4944** / 5 | 0.4831 / 0.559 | **47.6%** / **0.573** / 12 |
| **Asia** (`DONG`, Cát Tiên Vietnam, 1.00 h) | 59 | 0.4066 / 0.110 | 0.4504 / 0.167 | 0.4796 / 4 | **0.4856** / 0.166 | **10.6%** / **0.183** / 8 |
| **Europe** (`BOLIN`, Doñana Spain, 1.48 h) | 41 | 0.2707 / 0.298 | 0.2877 / **0.372** | 0.3256 / 25 | **0.3413** / 0.361 | **53.7%** / 0.356 / **23** |
| **Africa** (`BUR`, Burkina Faso, 1.50 h) | 41 | 0.4746 / 0.214 | 0.4372 / 0.203 | **0.5073** / 4 | 0.4934 / 0.243 | **18.7%** / **0.302** / 10 |
| **5-Site Macro Mean (`247` distinct spp.)** | **250*** | **0.4257 / 0.226** | **0.4677 / 0.336** | **`0.5046`** / **`39`** | **`0.5024`** / **`0.346`** | **`32.5%` / `0.370` / `55`** |

*\*250 is the sum of annotated species per site across the 5 sites (`247` unique species). Total ghost species aggregated across all 5 sites: Perch 2.0 = `71`, BirdNET+ V3.0 = `66`, v11 Hierarchical = **`55`**, v9.0 Strict = **`39`** (per site, Perch 2.0 has fewer ghosts in `DEVA` and `BMT`).*

### Table 2 · Mexico 799 Development Benchmark — Desktop vs Offline Mobile (`202` recordings, `5.42 h`, `84` present / `715` absent)

*Note: Mexico 799 was evaluated iteratively during v9, v10, and v11 development and is therefore reported as a development benchmark rather than a single-use sealed test set. BirdNET 2.4 was evaluated only on Mexico 799.*

| Model (Adaptive v9 Protocol) | Size | Offline Phone? | Adap AP | R@P75 | WinP | WinR | WinF1 | RecSpR | Expedition | Aus. |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| BirdNET 2.4 + GeoV2 | 50.0 MB | Yes | 0.5003 | — | 85.2% | 13.0% | 0.226 | — | — | 17/715 |
| Google Perch 2.0 + GeoV3 | 413 MB | No | 0.5939 | — | 69.8% | 37.2% | 0.485 | — | — | 42/715 |
| Cornell BirdNET+ V3.0 + GeoV3 | 345 MB | No | 0.6650 | — | 75.5% | 55.5% | 0.640 | 79.0%* | 75/84* | 47/715 |
| **v11 Dual Mobile INT8 (Investigador)** | **71.1 MB** | **Yes** | 0.6937 | **58.3%** | **79.2%** | 50.1% | 0.614 | 72.8% | 71/84 (84.5%) | **21/715** |
| **v11 Dual Mobile INT8 (Jerárquico)** | **71.1 MB** | **Yes** | 0.6937 | **58.3%** | 70.4% | **63.9%** | **0.670** | 72.3% | 72/84 (85.7%) | **21/715** |
| **v11 Dual Mobile INT8 (Excursionista)** | **71.1 MB** | **Yes** | 0.6937 | **58.3%** | 73.3% | **60.7%** | 0.664 | **78.7%** | **76/84 (90.5%)** | 40/715 |
| **v10-SUPER PC (Científico Ultra-Limpio)** | 760 MB | PC | **0.7167** | — | **83.5%** | 44.5% | 0.581 | 65.4% | 64/84 (76.2%) | **10/715** |
| **v11 Global PC (Noisy-OR @0.50)** | 760 MB | PC | 0.7015 | **59.7%** | 74.8% | 59.9% | 0.665 | 76.9% | 74/84 (88.1%) | 27/715 |
| **v11 Global PC (Jerárquico)** | 760 MB | PC | 0.7015 | **59.7%** | 68.5% | **66.4%** | **0.675** | 76.4% | 74/84 (88.1%) | 27/715 |
| **v11 Global PC (Excursionista @0.30)** | 760 MB | PC | 0.7015 | **59.7%** | 69.6% | 65.3% | 0.674 | **81.5%** | **76/84 (90.5%)** | 54/715 |

---

## 2b. Mori v12 Update — Learned Expert-Gated Head (`mori-v12-p1.1`)

v12 addresses caveats (1)–(2) above with an **equal 3-view TTA protocol for every system** and a learned `~2 MB` head trained leave-site-out on the 6 calibration/validation sites. On the same 5 held-out sites (species with ≥3 positive windows, `96` site-species; values not comparable to Table 1):

| System (5-site mean) | Macro AP (≥3) | WinP | WinR | WinF1 | R@P80 | Event-F1@0.3 | Ghost spp. |
|---|---:|---:|---:|---:|---:|---:|---:|
| Perch 2.0 + GeoV3 | 0.4784 | 71.2% | 16.5% | 0.205 | 0.100 | 0.062 | 25 |
| BirdNET+ V3.0 + GeoV3 | 0.4993 | 8.2% | 25.9% | 0.111 | 0.157 | 0.120 | 33 |
| v9 Dual Lineal | 0.5377 | 77.8% | 19.3% | 0.262 | 0.184 | 0.116 | 8 |
| v11 Noisy-OR | 0.5217 | 7.7% | 28.3% | 0.105 | 0.157 | 0.111 | 49 |
| **Mori v12 · inductive** | **0.5410** | 66.0% | 33.9% | **0.422** | **0.244** | **0.163** | 36 |

v12 achieves the best Window F1 on 5/5 sites and higher Macro AP than Perch 2.0, BirdNET+ V3.0 and v11 on 5/5 sites, but is tied with v9 in Macro AP (higher on 2/5 sites) and produces more ghost species than v9, Perch 2.0 and BirdNET+ V3.0. Per-site tables, training protocol and limitations: [`REPORT_MORI_V12.md`](REPORT_MORI_V12.md).

## 3. Exact Offline Mobile Pack Architecture (Zero Retraining)

Because `73.4%` (`252.4 MB`) of BirdNET+ V3.0 Global 12K resides in its 11,725-class output heads (`head`, `att_block`, `att_block2`), exact head pruning + per-channel INT8 `DequantizeLinear` (opset 18, zero custom ops) yields verified packs in `<3 s` via `avescopio/scripts/v11/build_regional_mobile_pack.py`:

- **Full Planet Offline Pack (`11,377` taxa, `9,788` birds):** **`97.92 MB`** (`BN3 INT8 86.98 MB + Geo FP16 7.18 MB + labels 3.75 MB + v11 params 0.01 MB`).
- **Europe Regional Pack (`633` species):** **`34.04 MB`** (`BN3 INT8 28.74 MB + Geo FP16 5.10 MB + labels 0.20 MB`).
- **Mexico Dual Offline Pack (`799` species):** **`71.10 MB`** (`Perch Spatial FP16 36.34 MB + BN3 INT8 29.64 MB + Geo FP16 5.13 MB`), or **`34.8 MB`** ultra-light.
- Pure-JS engine (`avescopio/web/dist/js/v11-fusion.js`) verified to **`<10⁻⁴`** numerical parity against PyTorch/NumPy for fusion and presence-head math (`tests/v11-fusion.test.cjs`; full JS unit test suite runs without weights, while `tests/inference-cpu.test.cjs` requires installing the external model weights under `web/dist/models/`).

---

## 4. Reproducibility Commands

```powershell
# 1. Build unified global catalog (11,377 taxa) + taxonomic reconciliation
python avescopio/scripts/v11/build_global_catalog.py

# 2. Train calibrated Noisy-OR (8p) + Hierarchical Presence Head on disjoint Americas
python avescopio/scripts/v11/run_v11_calibrated_winners.py

# 3. Reproduce 5-continent unseen global benchmark
python avescopio/scripts/v11/benchmark_global_6continents.py

# 4. Generate any regional or full-planet offline mobile pack
python avescopio/scripts/v11/build_regional_mobile_pack.py --region global --bn3-only --quant int8
python avescopio/scripts/v11/build_regional_mobile_pack.py --region europe --bn3-only --quant int8

# 5. Launch local PC Global server (RTX GPU / CPU)
python -m avescopio.sota_server --preload
```
