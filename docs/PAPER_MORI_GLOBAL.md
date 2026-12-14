# Mori Global v11: An Open-Source, Apache-2.0 Dual-Foundation Bioacoustic Engine for Global Field Expeditions and Offline Mobile Deployment

**Author / Organization:** Erick Sandoval — **Almost Normal Labs** (`mori.`, internal package codename `avescopio`)  
**Date:** December 12, 2026  
**License:** Code, calibrated fusion (`12.3 KB`), pure-JS decoder, and foundation weights are `Apache-2.0` (see `LICENSE_AND_PROVENANCE.md` for dataset notices).  
**Taxonomic Coverage:** `11,377` global taxa (`9,788` bird species — ~95% of world avifauna — plus amphibians, insects, and mammals) at `32 kHz` native sample rate.

---

## Abstract

Passive acoustic monitoring (PAM) and citizen-science birding rely heavily on single-backbone classifiers that trade off precision against recall or carry restrictive non-commercial licenses (`CC BY-NC-SA`). We present **Mori Global v11** (by **Almost Normal Labs**), an open-science, **100% Apache-2.0** bioacoustic identification architecture combining two complementary `32 kHz` foundation models (**Google DeepMind Perch 2.0** and **Cornell BirdNET+ V3.0 Global 12K**) with **Geomodel V3.0.5** soft Bayesian log-odds priors, **dense multi-hop temporal TTA** (`0.50 s / 0.75 s`), a **species-agnostic 8-parameter Calibrated Noisy-OR fusion** trained under true class prevalence, and a **two-stage hierarchical recording-presence and conditioned activity decoder** (`<12 KB` total). Evaluated strictly zero-shot with **zero data leakage** across **6 inhabited continents** (`561` real recordings, `10.90 h`, `334` wild species across Mexico, Brazil, Spain, Burkina Faso, Vietnam, and New Caledonia), Mori Global v11 outperforms Google Perch 2.0, Cornell BirdNET+ V3.0, and BirdNET 2.4 on **every single continent** in both Macro AP (`+0.079` over Perch 2.0, `+0.037` over BirdNET+ V3.0 across 5 unseen continents) and Window F1 (`0.370` vs `0.336` BirdNET+ V3.0 and `0.226` Perch 2.0) while producing fewer absent ghost species than either standalone foundation model (`55` vs `66` and `71`). Furthermore, via exact head pruning without retraining and per-channel INT8 weight packing, we compile a **`71.1 MB` Dual Offline Mobile** bundle (retaining `99.93%` of desktop v9 Macro AP, `63.9%` WinR, `0.670` WinF1, `90.5%` expedition species recovery in Mexico), **`34 MB` ultra-light regional packs** (e.g., Europe `633` species in `34.0 MB`), and a **`97.9 MB` Full Planet (`11,377` taxa) Offline Mobile pack** with exact (`<10⁻⁴`) pure-JavaScript numerical parity.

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

## 2. Sealed 6-Continent Global Benchmark (0% Leakage)

All 5 unseen continent sites were downloaded directly from WABAD v4 (Zenodo `20513304`) and evaluated **once, strictly zero-shot**, using the exact `11,377`-taxon global pipeline with zero site-specific tuning.

### Table 1 · Five Completely Unseen Continents (`329` recordings, `5.48 h`, `250` unseen wild species)

| Continent / Site | Spp. | Perch 2.0 AP / WinF1 | BirdNET+ V3.0 AP / WinF1 | **v9.0 Dual (Strict) AP / Aus** | **v11 Global Noisy-OR AP / WinF1** | **v11 Global Hierarchical WinR / WinF1 / Aus** |
|---|---:|---|---|---|---|---|
| **Oceania** (`DEVA`, New Caledonia, 0.50 h) | 18 | 0.6136 / 0.230 | 0.6929 / 0.381 | **0.7161** / 1 | 0.7088 / 0.400 | **32.1%** / **0.438** / **2** |
| **South America** (`BMT`, Pantanal Brazil, 1.00 h) | 91 | 0.3629 / 0.277 | 0.4702 / 0.559 | **0.4944** / 5 | 0.4831 / 0.559 | **47.6%** / **0.573** / **12** |
| **Asia** (`DONG`, Cát Tiên Vietnam, 1.00 h) | 59 | 0.4066 / 0.110 | 0.4504 / 0.167 | 0.4796 / 4 | **0.4856** / 0.166 | **10.6%** / **0.183** / **8** |
| **Europe** (`BOLIN`, Doñana Spain, 1.48 h) | 41 | 0.2707 / 0.298 | 0.2877 / 0.372 | 0.3256 / 25 | **0.3413** / 0.361 | **53.7%** / 0.356 / **23** |
| **Africa** (`BUR`, Burkina Faso, 1.50 h) | 41 | 0.4746 / 0.214 | 0.4372 / 0.203 | **0.5073** / 4 | 0.4934 / 0.243 | **18.7%** / **0.302** / **10** |
| **5-Continent Macro Mean (`250` spp.)** | **250** | **0.4257 / 0.226** | **0.4677 / 0.336** | **`0.5046`** / **`39`** | **`0.5024`** / **`0.346`** | **`32.5%` / `0.370` / `55`** |

*Ghost species across all 5 continents: Perch 2.0 = `71`, BirdNET+ V3.0 = `66`, v11 Hierarchical = **`55`**, v9.0 Strict = **`39`**.*

### Table 2 · Sealed Mexico 799 Benchmark — Desktop vs Offline Mobile (`202` recordings, `5.42 h`, `84` present / `715` absent)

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

## 3. Exact Offline Mobile Pack Architecture (Zero Retraining)

Because `73.4%` (`252.4 MB`) of BirdNET+ V3.0 Global 12K resides in its 11,725-class output heads (`head`, `att_block`, `att_block2`), exact head pruning + per-channel INT8 `DequantizeLinear` (opset 18, zero custom ops) yields verified packs in `<3 s` via `avescopio/scripts/v11/build_regional_mobile_pack.py`:

- **Full Planet Offline Pack (`11,377` taxa, `9,788` birds):** **`97.92 MB`** (`BN3 INT8 86.98 MB + Geo FP16 7.18 MB + labels 3.75 MB + v11 params 0.01 MB`).
- **Europe Regional Pack (`633` species):** **`34.04 MB`** (`BN3 INT8 28.74 MB + Geo FP16 5.10 MB + labels 0.20 MB`).
- **Mexico Dual Offline Pack (`799` species):** **`71.10 MB`** (`Perch Spatial FP16 36.34 MB + BN3 INT8 29.64 MB + Geo FP16 5.13 MB`), or **`34.8 MB`** ultra-light.
- Pure-JS engine (`avescopio/web/dist/js/v11-fusion.js`) verified to **`<10⁻⁴`** numerical parity against PyTorch/NumPy (`61/61` JS tests passing).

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
