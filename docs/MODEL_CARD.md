# Mori Global v11 — Model Card (Open Science Release)

- **Organization:** **Almost Normal Labs**
- **Product:** **mori.** *(internal package codename `avescopio`)*
- **Version:** `mori-global-v11` (`avescopio-global-v11`, 2026-12-12)
- **License (Code, Fusion & Foundation Weights):** `Apache-2.0`
- **Sample Rate:** `32,000 Hz` native (mono)
- **Global Taxonomic Coverage:** **`11,377` taxa** (`9,788` bird species — ~89% of ~11,000 world bird species, nearly 9 in 10 — plus amphibians, insects, and mammals; `11,063` dual-covered by both Perch 2.0 and BirdNET+ V3.0, `314` BirdNET+ V3.0-only birds explicitly masked with zero Perch veto, `10,804` with Geomodel V3.0.5 occurrence priors).

---

## 1. Architecture Summary

Mori Global v11 is a **zero-leakage, 100% Apache 2.0** dual-foundation bioacoustic engine with **one unified model** and a **3-level field sensitivity selector**:

1. **Acoustic Foundations (`32 kHz`, Apache 2.0):**
   - **Google DeepMind Perch 2.0** (`14,795` taxa, `5.0 s` window, dense `0.75 s` multi-hop TTA on PC)
   - **Cornell BirdNET+ V3.0 Global 12K** (`11,725` taxa, `3.0 s` window, dense `0.50 s` multi-hop TTA on PC)
2. **Geographic Occurrence Prior (`Apache 2.0`):**
   - **Cornell BirdNET+ Geomodel V3.0.5 Global 14K** applied as soft Bayesian log-odds (`pi_ref = 0.50`, `clip = ±3.0`).
3. **Species-Agnostic Calibrated Noisy-OR Fusion (`8` parameters):**
   - Trained with binary cross-entropy on `1,353,880` candidate soundscape windows across 4 Americas/Pacific sites (`ARD` Argentina, `CRUZ` Costa Rica, `DUNAS` Brazil, `PUUL` Hawaii) and selected on 2 validation sites (`SPMCO` Colombia, `CB` Canada) using the field-utility objective `J = 0.30·AP + 0.30·R@P75 + 0.20·R@P80 + 0.20·RecSpR@RecSpP80`.
   - Eliminates linear logit dilution when one foundation detects a species clearly and the other misses it, and applies an explicit mask for single-model taxa (`has_perch = False`).
4. **Two-Stage Hierarchical Presence & Activity Decoder (`153` parameters; `v11_fusion_params.json` = `6.34 KB`, pure NumPy & pure JS):**
   - **Stage A (Recording Presence `q_rc`):** evaluates 3 temporally independent peaks (`min_sep >= 4.5 s`), top-5 mean, geographic prior, and recording duration penalty `log(1 + T)`.
   - **Stage B (Conditioned Activity Rescue):** rescues weaker vocalizations *only* for already-confirmed species with local acoustic evidence, boosting window recall without introducing new absent ghost species relative to the admitted set.

---

## 2. Deployment Tiers & Sensitivity Modes

### Deployment Tiers
| Tier | Coverage | Total Size | Runtime |
|---|---|---:|---|
| **PC Global (`global_v11`)** | `11,377` taxa (`9,788` birds) | `~760 MB` | RTX GPU / CPU (ONNX Runtime) |
| **Offline Mobile — Full Planet (`global`)** | `11,377` taxa (`9,788` birds) | **`97.92 MB`** (INT8 + Geo FP16) | Phone / Browser Offline (`ort-web` / Mobile) |
| **Offline Mobile — Dual Regional Pack (e.g., Mexico 799)** | `799` species | **`71.10 MB`** (Perch Spatial FP16 + BN3 INT8 + Geo FP16) | Phone / Browser Offline (`0.6937` vs `0.7015` v11 PC AP in Mexico) |
| **Offline Mobile — Ultra-Light Regional Pack (e.g., Europe 633 / Mexico 799)** | `633–799` species | **`34.0–34.8 MB`** (BN3 INT8 + Geo FP16) | Older Phones / Low-RAM Browsers Offline |

### Sensitivity Selector (Same Model, 3 Operating Presets)
- **`cientifico` (Ultra-Clean):** maximum precision and minimum ghost species for strict biodiversity audits.
- **`investigador` (Balanced Hierarchical — Default):** highest window F1 with 2-stage presence-gated recall rescue and zero extra ghost species.
- **`excursionista` (High Expedition Recall):** maximizes recording-level (`~78–82%`) and expedition-level (`~88–91%`) species discovery for hikers and field exploration.

---

## 3. Intended Use, Limitations & Honest Field Guidelines

- **Intended Use:** Passive acoustic monitoring (PAM), biodiversity surveys, ecological research, and offline citizen-science birding across all continents.
- **Limitations (Explicitly Measured):**
  - Dense multi-species choruses (`>=5` simultaneous singing birds) and ultra-brief vocalizations (`<300 ms`) remain physically challenging for 3–5 s global spectrogram backbones (`~42%` and `~30%` window recall respectively).
  - Across the 5 held-out sites, v11 trades window precision (`62.7%` vs `66–69%` standalone) for recall/F1, loses Window F1 to BirdNET+ V3.0 in Doñana, Europe (`0.356` vs `0.372`), and has not yet been benchmarked against external non-component systems (e.g., BirdCODE, AudioProtoPNet) with confidence intervals.
  - **Scientific Verification Rule:** As with every bioacoustic AI system worldwide, novel range records, threatened species, or rare single-clip detections **must always be verified by a human listening to the saved 3-second audio clip and inspecting the spectrogram**.
  - On-device INT8 `DequantizeLinear` reduces storage by 4× with verified numeric parity, while real-world latency/battery on older ARM phones should be benchmarked on target hardware (use the `34 MB` ultra-light tier on low-end devices).

---

## 4. Provenance, Licenses & Attribution

| Component | Upstream Source | License |
|---|---|---|
| Mori (`avescopio`) code, v11 fusion (`8p`), presence head, mobile pack exporter & pure-JS decoder | Almost Normal Labs | **Apache-2.0** |
| Google Perch 2.0 foundation weights | Google DeepMind (Kaggle Models) | **Apache-2.0** |
| BirdNET+ V3.0 Global 12K & Geomodel V3.0.5 | K. Lisa Yang Center for Conservation Bioacoustics, Cornell Lab of Ornithology (Zenodo 24362980) | **Apache-2.0** |
| Evaluation & calibration soundscapes (WABAD v4, Zenodo 20513304) | WABAD Consortium | **Dataset notice:** Zenodo structured metadata lists `CC BY 4.0`, while the textual description notes a non-commercial restriction (`CC BY-NC`). No WABAD audio is redistributed in this release; see `LICENSE_AND_PROVENANCE.md` for full legal clarity. |

---

## Update · Mori v12 (`mori-v12-p1.1`, 2026-12-15)

- **Artifact:** `models/mori-v12/mori-v12-p1.pt` (`~2.0 MB`, Apache-2.0), with `manifest.json` and the official report JSON.
- **What changes:** the v11 Noisy-OR + hierarchical decoder is replaced by a learned expert-gated head (32 species-agnostic features per window, gating MLP + window MLP, expert dropout `0.15`, post-hoc calibration). Same foundations: Perch 2.0 + BirdNET+ V3.0 + Geomodel V3.0.5. The BirdCODE expert slot is reserved but **unused** in this release.
- **Training:** leave-site-out OOF on `ARD`, `DUNAS`, `SPMCO`, `CRUZ`, `CB`, `PUUL` (3 folds × 2 inner folds, seeds 7/19/42, 8 epochs). Default preset `inductive`; `adaptive` available.
- **Held-out evaluation (5 sites, 5 continents, equal 3-view TTA):** Macro AP (≥3) `0.541` (v9 `0.538`, v11 `0.522`, BirdNET+ V3.0 `0.499`, Perch 2.0 `0.478`); Window F1 `0.422` (best previous `0.262`); R@P80 `0.244`; ghost species `36` (v9 `8`, Perch `25`, BirdNET+ `33`, v11 `49`).
- **Limitations:** AP is tied with v9 (v12 higher on 2/5 sites); more ghost species and lower window precision (`66%`) than v9; no continent-held-out protocol, no BirdCODE, no external competitor benchmark yet; Mexico 799 and offline mobile packs not re-evaluated with v12. Full details: [`REPORT_MORI_V12.md`](REPORT_MORI_V12.md).
