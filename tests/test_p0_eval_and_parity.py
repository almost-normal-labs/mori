"""P0 invariant & parity unit test suite (zero external weights required)."""
import json
import subprocess
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from avescopio.p0_core import (
    PERCH_TTA_EXCL_RADIUS,
    calibration_metrics,
    compute_lbo_prototype_sim,
    compute_silent_mask,
    eval_presence_head_np,
    experimental_config_hash,
    fuse_noisy_or_np,
    geo_annual_occurrence,
    geo_logodds_delta,
    match_events_bipartite,
    nonoverlapping_support_mask,
    operational_metrics_at_threshold,
    presence_features_masked,
    recall_at_precision_tiesafe,
    top_k_independent_peaks_masked,
)
from scripts.v9.eval_utils_v9 import eval_mexico_799_v9

PARAMS = json.loads((ROOT / "models/sota-v11/v11_fusion_params.json").read_text(encoding="utf-8"))


class TestP0EvaluatorInvariants(unittest.TestCase):
    def test_recall_at_precision_tiesafe_never_splits_tied_block(self):
        # Classic counterexample: [0.80, 0.80, 0.80] with labels [1, 0, 0] -> real precision is 1/3
        y = np.array([1, 0, 0], dtype=np.float32)
        p = np.array([0.80, 0.80, 0.80], dtype=np.float32)
        rec, th, prec = recall_at_precision_tiesafe(y, p, min_prec=0.75)
        self.assertEqual(rec, 0.0)
        self.assertEqual(prec, 0.0)

        # Multi-block tied scores: realized precision using returned th MUST be >= min_prec
        y2 = np.array([1, 1, 1, 0, 1, 0, 0, 0], dtype=np.float32)
        p2 = np.array([0.9, 0.9, 0.7, 0.7, 0.5, 0.5, 0.5, 0.1], dtype=np.float32)
        rec2, th2, prec2 = recall_at_precision_tiesafe(y2, p2, min_prec=0.75)
        op = operational_metrics_at_threshold(y2, p2, th2)
        self.assertGreaterEqual(op["precision"], 0.75)
        self.assertAlmostEqual(op["recall"], rec2, places=4)
        self.assertAlmostEqual(op["precision"], prec2, places=4)

    def test_bipartite_event_matching_beats_greedy_and_enforces_iou_and_collar(self):
        # Segment 0 overlaps both GT0 and GT1; Segment 1 overlaps only GT0.
        # Greedy (matching seg0->GT0) gets TP=1; exact bipartite gets TP=2!
        segs = [(0.0, 2.0, 0.9), (0.0, 0.8, 0.8)]
        gts = [(0.0, 0.7), (1.2, 1.9)]
        tp, fp, fn = match_events_bipartite(segs, gts, iou_min=0.0)
        self.assertEqual((tp, fp, fn), (2, 0, 0))

        # Tiny 50ms overlap on a 3.0s window fails IoU >= 0.30
        tp_i, fp_i, fn_i = match_events_bipartite([(0.0, 3.0, 0.9)], [(2.95, 3.02)], iou_min=0.30)
        self.assertEqual((tp_i, fp_i, fn_i), (0, 1, 1))

        # Onset tolerance rejects shifted event
        tp_t, fp_t, fn_t = match_events_bipartite([(0.5, 1.5, 0.9)], [(0.0, 1.0)], iou_min=0.2, onset_tol=0.20)
        self.assertEqual((tp_t, fp_t, fn_t), (0, 1, 1))

    def test_biological_presence_separated_from_window_label_cutoff(self):
        # Species 0 has a valid 0.10s GT box that fails historical 0.30s window overlap.
        # Under biological presence, species 0 is PRESENT (not an absent ghost species!).
        starts = np.array([0.0, 1.5, 3.0], dtype=np.float32)
        ends = np.array([3.0, 4.5, 6.0], dtype=np.float32)
        boxes = {0: [(1.0, 1.10)], 1: [(0.0, 1.0), (1.5, 2.5), (3.0, 4.0)]}
        probs = np.zeros((3, 4), dtype=np.float32)
        probs[0, 0] = 0.90  # Fires on biologically present species 0
        probs[:, 1] = 0.90  # Fires on species 1
        probs[2, 3] = 0.80  # True ghost on absent species 3
        m = eval_mexico_799_v9([probs], [starts], [ends], [boxes], n_sp=4, th=0.50, adaptive=False)
        self.assertEqual(m["n_species_bio_present"], 2)
        self.assertEqual(m["absent_species_total"], 2)  # species 2 and 3 only
        self.assertEqual(m["absent_species_false"], 1)  # only species 3

    def test_custom_mask_changes_false_species_per_rec_and_event_metrics(self):
        starts = np.array([0.0, 1.5, 3.0], dtype=np.float32)
        ends = np.array([3.0, 4.5, 6.0], dtype=np.float32)
        boxes = {0: [(0.0, 1.0), (1.5, 2.5), (3.0, 4.0)]}
        probs = np.zeros((3, 3), dtype=np.float32)
        probs[:, 0] = 0.8
        probs[1, 2] = 0.6  # Would be false species at th=0.5
        mask_clean = np.zeros((3, 3), dtype=bool)
        mask_clean[:, 0] = True  # Decoder suppresses species 2
        m_raw = eval_mexico_799_v9([probs], [starts], [ends], [boxes], n_sp=3, th=0.50, adaptive=True)
        m_dec = eval_mexico_799_v9([probs], [starts], [ends], [boxes], n_sp=3, th=0.50, adaptive=True, pred_mask_per_file=[mask_clean])
        self.assertEqual(m_raw["false_species_per_rec"], 1.0)
        self.assertEqual(m_dec["false_species_per_rec"], 0.0)
        self.assertEqual(m_dec["absent_species_false"], 0)

    def test_nonoverlapping_support_mask_and_lbo_prototype_sim(self):
        # 5s Perch windows with ±0.75s TTA have support [c-3.25, c+3.25] (width 6.5s).
        # At hop=1.5s, dist=3 (4.5s) STILL overlaps by 2.0s; dist=5 (7.5s) is disjoint!
        centers = np.arange(0, 12, dtype=np.float32) * 1.5 + 1.5
        starts_s = centers - 3.25
        ends_s = centers + 3.25
        valid = np.ones(len(centers), dtype=bool)
        allow = nonoverlapping_support_mask(starts_s, ends_s, starts_s, ends_s, valid)
        self.assertFalse(bool(allow[0, 3]))  # 4.5s apart overlaps!
        self.assertTrue(bool(allow[0, 5]))   # 7.5s apart disjoint!

        # Leave-block-out prototype sim must produce positive non-zero sim for matching distant calls
        rng = np.random.default_rng(123)
        T, K = 16, 2
        p_emb = rng.normal(size=(T, 32)).astype(np.float32)
        b_emb = rng.normal(size=(T, 24)).astype(np.float32)
        # Same bird signature at t=1 and t=10 (dist=9 > PERCH_TTA_EXCL_RADIUS)
        sig_p = np.ones(32, dtype=np.float32)
        sig_b = np.ones(24, dtype=np.float32)
        p_emb[1] = sig_p; p_emb[10] = sig_p
        b_emb[1] = sig_b; b_emb[10] = sig_b
        p_uni = np.full((T, K), 0.01, dtype=np.float32)
        p_uni[1, 0] = 0.95; p_uni[10, 0] = 0.95
        silent = np.zeros(T, dtype=bool)
        sim = compute_lbo_prototype_sim(p_emb, b_emb, p_uni, silent, excl_radius=PERCH_TTA_EXCL_RADIUS)
        self.assertGreater(float(sim[1, 0]), 0.5)
        self.assertGreater(float(sim[10, 0]), 0.5)

    def test_geo_annual_occurrence_aggregates_all_48_weeks(self):
        class MockGeoSess:
            def run(self, outputs, feed):
                pts = next(iter(feed.values()))
                # Return 0.0 for week=-1, but 0.85 for species 0 in week 24 (migratory peak)
                out = np.zeros((len(pts), 4), dtype=np.float32)
                for i, (_, _, wk) in enumerate(pts):
                    if int(round(float(wk))) == 24:
                        out[i, 0] = 0.85
                    elif int(round(float(wk))) == 4:
                        out[i, 1] = 0.60
                return [out]

        ann = geo_annual_occurrence(MockGeoSess(), "in", "out", 37.0, -6.4, agg="max")
        self.assertAlmostEqual(float(ann[0]), 0.85, places=5)
        self.assertAlmostEqual(float(ann[1]), 0.60, places=5)

    def test_silent_mask_and_peaks_never_leak_silent_frames(self):
        wav = np.zeros(32000 * 6, dtype=np.float32)
        wav[32000 * 3 :] = 0.05  # Second half active
        starts = np.array([0.0, 1.5, 3.0], dtype=np.float32)
        ends = np.array([3.0, 4.5, 6.0], dtype=np.float32)
        sil = compute_silent_mask(wav, starts, ends, sr=32000)
        self.assertTrue(bool(sil[0]))
        self.assertFalse(bool(sil[2]))

        # All-silent recording returns empty_fill (-10.0), NEVER -15.0
        peaks = top_k_independent_peaks_masked(np.array([5.0, 5.0, 5.0]), np.array([True, True, True]))
        self.assertEqual(peaks, [-10.0, -10.0, -10.0])

    def test_python_vs_js_exact_numerical_parity(self):
        rng = np.random.default_rng(7)
        T, C = 12, 5
        zb = rng.uniform(-6.0, 5.0, size=(T, C)).astype(np.float32)
        zp = rng.uniform(-7.0, 5.0, size=(T, C)).astype(np.float32)
        hp = np.array([True, True, False, True, False], dtype=bool)
        occ = np.array([0.92, 0.02, 0.50, 0.30, 0.001], dtype=np.float32)
        gd = geo_logodds_delta(occ, pi_ref=0.50, clip_val=3.0)
        z_py = fuse_noisy_or_np(zb, zp, hp, gd, PARAMS)

        sil = np.array([True, False, False, True, False, False, False, False, False, True, False, False], dtype=bool)
        sim_c = rng.uniform(-0.5, 1.5, size=(T, C)).astype(np.float32)
        x_pr_4 = presence_features_masked(z_py, sim_c, gd, sil, min_sep=4)
        q_py_4 = eval_presence_head_np(x_pr_4, PARAMS)

        payload = {
            "T": T,
            "C": C,
            "zb": zb.ravel().tolist(),
            "zp": zp.ravel().tolist(),
            "hp": [int(v) for v in hp],
            "occ": occ.tolist(),
            "sil": [int(v) for v in sil],
            "sim": sim_c.tolist(),
            "params": PARAMS,
        }
        js_code = """
        const f = require('./web/dist/js/v11-fusion.js');
        let raw = '';
        process.stdin.on('data', d => raw += d);
        process.stdin.on('end', () => {
          const inp = JSON.parse(raw);
          const gd = f.geoLogOddsDelta(new Float32Array(inp.occ));
          const z = f.fuseNoisyOR(new Float32Array(inp.zb), new Float32Array(inp.zp), new Uint8Array(inp.hp), gd, inp.T, inp.C, inp.params);
          const q = [];
          for (let c = 0; c < inp.C; c++) {
            const col = new Float32Array(inp.T);
            const simCol = new Float32Array(inp.T);
            for (let t = 0; t < inp.T; t++) {
              col[t] = z[t * inp.C + c];
              simCol[t] = inp.sim[t][c];
            }
            q.push(f.recordingPresenceProb(col, new Uint8Array(inp.sil), gd[c], inp.params, { minSep: 4, simComb: simCol }));
          }
          process.stdout.write(JSON.stringify({ z: Array.from(z), q }));
        });
        """
        proc = subprocess.run(
            ["node", "-e", js_code],
            cwd=str(ROOT),
            input=json.dumps(payload),
            text=True,
            capture_output=True,
            check=True,
        )
        js_out = json.loads(proc.stdout)
        z_js = np.array(js_out["z"], dtype=np.float32).reshape(T, C)
        q_js = np.array(js_out["q"], dtype=np.float32)

        self.assertLess(float(np.max(np.abs(z_py - z_js))), 1e-5)
        self.assertLess(float(np.max(np.abs(q_py_4 - q_js))), 1e-5)

    def test_calibration_and_config_hash_invariants(self):
        cal = calibration_metrics(np.array([0, 1, 0, 1]), np.array([0.05, 0.95, 0.10, 0.90]))
        self.assertLess(cal["brier"], 0.01)
        h1 = experimental_config_hash({"a": 1, "b": 2})
        h2 = experimental_config_hash({"b": 2, "a": 1})
        h3 = experimental_config_hash({"a": 1, "b": 3})
        self.assertEqual(h1, h2)
        self.assertNotEqual(h1, h3)


if __name__ == "__main__":
    unittest.main()
