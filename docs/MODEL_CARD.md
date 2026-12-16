# mori. v1 — Model Card (Open Science Release)

- **Organization:** **Almost Normal Labs**
- **Product:** **mori.** *(internal package codename `avescopio`)*
- **Public versions:** **`mori. v1`** (full PC/server stack) and **`mori. v1 Pocket`** (quantized offline ONNX packs)
- **Technical release ID:** `mori-v12-p1.1` (2026-12-15). Code paths keep the technical names (`avescopio/`, `models/mori-v12/`, `scripts/v12/`) for backward compatibility.
- **License (code, head & foundation weights):** `Apache-2.0`
- **Sample rate:** `32,000 Hz` native (mono)
- **Taxonomic coverage:** `11,377` taxa (`9,788` birds), same catalog as v11.

---

## 1. Architecture

`mori. v1` is a learned **expert-gated head** (`2.02 MB` PyTorch `mori-v12-p1.pt`; `1.08 MB` standalone ONNX FP16 + `4 KB` presence head) on top of three open, unmodified foundations:

- **Google Perch 2.0** (`5.0 s` window)
- **Cornell BirdNET+ V3.0 Global 12K** (`3.0 s` window)
- **Cornell BirdNET+ Geomodel V3.0.5** (occurrence prior as a log-odds feature)

Per window and candidate species it reads 32 species-agnostic features (per-expert logits and margins, expert disagreement, local and recording context, SNR/activity, Geomodel delta) through a gating MLP + window MLP, with expert dropout `0.15` and post-hoc calibration. The BirdCODE expert slot is reserved but **unused** in this release. It replaces the v11 Noisy-OR + hierarchical decoder.

## 2. Deployment tiers

| Tier | Coverage | Size | Runtime |
|---|---|---:|---|
| **`mori. v1`** (PC/server) | `11,377` taxa | `~760 MB` (foundations + `2.02 MB` head) | CPU/GPU, PyTorch or ONNX Runtime |
| **`mori. v1 Pocket` · Global Dual** (Perch + BN3 + Geomodel + v1 ONNX) | `11,377` taxa | `182.43 MB` | ONNX Runtime Mobile (Android/iOS), Python |
| **`mori. v1 Pocket` · Mexico Dual** | `799` spp. | `~72.2 MB` | ONNX Runtime Mobile, Python |
| **`mori. v1 Pocket` · Europe light** (BN3 + Geomodel + v1 ONNX, no Perch) | `633` spp. | `~35.1 MB` | ONNX Runtime Mobile, Python |

Pocket packs: ONNX opset 18, per-channel INT8 + FP16, zero PyTorch, zero custom ops.

## 3. Scope of testing (what was and was not measured)

- **Training:** leave-site-out out-of-fold on 6 WABAD v4 sites (`ARD`, `DUNAS`, `SPMCO`, `CRUZ`, `CB`, `PUUL`), 3 folds × 2 inner folds, seeds 7/19/42, 8 epochs. Default preset `inductive`; `adaptive` available.
- **Held-out evaluation:** **5 sites on 5 continents**, never used for training: `DEVA` New Caledonia (Oceania), `BMT` Pantanal (South America), `DONG` Cát Tiên (Asia), `BOLIN` Doñana (Europe), `BUR` Burkina Faso (Africa). `5.48 h` of audio, `96` site-species with ≥3 positive windows. This is **site**-held-out, not continent-held-out (training sites are mostly in the Americas/Pacific; a continent-held-out protocol is pending).
- **Equal 3-view TTA:** every model in the comparison (Perch 2.0, BirdNET+ V3.0, v9 Dual, v11 Noisy-OR, `mori. v1`) gets the same 3-view TTA. These numbers are **not** comparable with the v11 archive tables below, which used dense TTA on v11 only and a different species filter.
- **Results (5-site mean, inductive):** Macro AP (≥3) `0.541` (v9 `0.538`, v11 `0.522`, BirdNET+ V3.0 `0.499`, Perch 2.0 `0.478`); Window F1 `0.422` (best on 5/5 sites; previous best `0.262`); R@P80 `0.244`; window precision `66.0%`.
- **Ghost species (reported but absent):** `36` in total over the 5 sites — more than v9 (`8`), Perch 2.0 (`25`) and BirdNET+ V3.0 (`33`); fewer only than v11 (`49`). Macro AP is statistically **tied** with v9 (higher on only 2/5 sites). No confidence intervals: sites are small (`0.5–1.5 h`).
- **Not yet measured:** INT8 accuracy of the `mori. v1 Pocket` packs on the 5 sites (`report_v12_global_dual_int8.json` not in the repository); Mexico 799 with the v1 head; external competitors such as AudioProtoPNet, ConvNeXT-Base or BirdMAE (notebook ready, `report_mori_v1_vs_external_competitors.json` not in the repository); latency and battery on real phones.
- **Web UI status:** `web/dist/` is the **legacy TF.js / v11** browser prototype. It does **not** run `mori. v1` or `mori. v1 Pocket`; there is no `onnxruntime-web` runner yet. `mori. v1 Pocket` is ready for **ONNX Runtime Mobile (Android/iOS)** and **Python**.

Full report: [`REPORT_MORI_V12.md`](REPORT_MORI_V12.md).

## 4. Intended use & verification rule

Passive acoustic monitoring, biodiversity surveys, ecological research and offline citizen science. Novel range records, threatened species and rare single-clip detections **must be verified by a human** listening to the saved clip and inspecting the spectrogram. Dense choruses (`>=5` simultaneous species) and very short calls (`<300 ms`) remain hard for 3–5 s spectrogram backbones.

## 5. Provenance & licenses

| Component | Upstream source | License |
|---|---|---|
| mori. (`avescopio`) code, `mori. v1` head, Pocket pack builder | Almost Normal Labs | **Apache-2.0** |
| Google Perch 2.0 | Google DeepMind (Kaggle Models) | **Apache-2.0** |
| BirdNET+ V3.0 Global 12K & Geomodel V3.0.5 | K. Lisa Yang Center for Conservation Bioacoustics, Cornell Lab of Ornithology (Zenodo 24362980) | **Apache-2.0** |
| Evaluation soundscapes (WABAD v4, Zenodo 20513304) | WABAD Consortium | Metadata lists `CC BY 4.0`; description notes a non-commercial restriction. No WABAD audio is redistributed; see [`LICENSE_AND_PROVENANCE.md`](LICENSE_AND_PROVENANCE.md). |

---

## Archive · v11 (`mori-global-v11`, 2026-12-12)

*Historical reference. Figures below belong to v11 (Noisy-OR + hierarchical decoder, dense TTA on v11 only) and to the v11 mobile packs; they do not describe `mori. v1` or `mori. v1 Pocket`.*

- **Organization:** **Almost Normal Labs**
- **Product:** **mori.** *(internal package codename `avescopio`)*
- **Version:** `mori-global-v11` (`avescopio-global-v11`, 2026-12-12)
- **License (Code, Fusion & Foundation Weights):** `Apache-2.0`
- **Sample Rate:** `32,000 Hz` native (mono)
- **Global Taxonomic Coverage:** **`11,377` taxa** (`9,788` bird species — ~89% of ~11,000 world bird species, nearly 9 in 10 — plus amphibians, insects, and mammals; `11,063` dual-covered by both Perch 2.0 and BirdNET+ V3.0, `314` BirdNET+ V3.0-only birds explicitly masked with zero Perch veto, `10,804` with Geomodel V3.0.5 occurrence priors).

---

### 1. Architecture Summary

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

### 2. Deployment Tiers & Sensitivity Modes

#### Deployment Tiers
| Tier | Coverage | Total Size | Runtime |
|---|---|---:|---|
| **PC Global (`global_v11`)** | `11,377` taxa (`9,788` birds) | `~760 MB` | RTX GPU / CPU (ONNX Runtime) |
| **Offline Mobile — Full Planet (`global`)** | `11,377` taxa (`9,788` birds) | **`97.92 MB`** (INT8 + Geo FP16) | Phone / Browser Offline (`ort-web` / Mobile) |
| **Offline Mobile — Dual Regional Pack (e.g., Mexico 799)** | `799` species | **`71.10 MB`** (Perch Spatial FP16 + BN3 INT8 + Geo FP16) | Phone / Browser Offline (`0.6937` vs `0.7015` v11 PC AP in Mexico) |
| **Offline Mobile — Ultra-Light Regional Pack (e.g., Europe 633 / Mexico 799)** | `633–799` species | **`34.0–34.8 MB`** (BN3 INT8 + Geo FP16) | Older Phones / Low-RAM Browsers Offline |

#### Sensitivity Selector (Same Model, 3 Operating Presets)
- **`cientifico` (Ultra-Clean):** maximum precision and minimum ghost species for strict biodiversity audits.
- **`investigador` (Balanced Hierarchical — Default):** highest window F1 with 2-stage presence-gated recall rescue and zero extra ghost species.
- **`excursionista` (High Expedition Recall):** maximizes recording-level (`~78–82%`) and expedition-level (`~88–91%`) species discovery for hikers and field exploration.

---

### 3. Intended Use, Limitations & Honest Field Guidelines

- **Intended Use:** Passive acoustic monitoring (PAM), biodiversity surveys, ecological research, and offline citizen-science birding across all continents.
- **Limitations (Explicitly Measured):**
  - Dense multi-species choruses (`>=5` simultaneous singing birds) and ultra-brief vocalizations (`<300 ms`) remain physically challenging for 3–5 s global spectrogram backbones (`~42%` and `~30%` window recall respectively).
  - Across the 5 held-out sites, v11 trades window precision (`62.7%` vs `66–69%` standalone) for recall/F1, loses Window F1 to BirdNET+ V3.0 in Doñana, Europe (`0.356` vs `0.372`), and has not yet been benchmarked against external non-component systems (e.g., BirdCODE, AudioProtoPNet) with confidence intervals.
  - **Scientific Verification Rule:** As with every bioacoustic AI system worldwide, novel range records, threatened species, or rare single-clip detections **must always be verified by a human listening to the saved 3-second audio clip and inspecting the spectrogram**.
  - On-device INT8 `DequantizeLinear` reduces storage by 4× with verified numeric parity, while real-world latency/battery on older ARM phones should be benchmarked on target hardware (use the `34 MB` ultra-light tier on low-end devices).

---

### 4. Provenance, Licenses & Attribution

| Component | Upstream Source | License |
|---|---|---|
| Mori (`avescopio`) code, v11 fusion (`8p`), presence head, mobile pack exporter & pure-JS decoder | Almost Normal Labs | **Apache-2.0** |
| Google Perch 2.0 foundation weights | Google DeepMind (Kaggle Models) | **Apache-2.0** |
| BirdNET+ V3.0 Global 12K & Geomodel V3.0.5 | K. Lisa Yang Center for Conservation Bioacoustics, Cornell Lab of Ornithology (Zenodo 24362980) | **Apache-2.0** |
| Evaluation & calibration soundscapes (WABAD v4, Zenodo 20513304) | WABAD Consortium | **Dataset notice:** Zenodo structured metadata lists `CC BY 4.0`, while the textual description notes a non-commercial restriction (`CC BY-NC`). No WABAD audio is redistributed in this release; see `LICENSE_AND_PROVENANCE.md` for full legal clarity. |
