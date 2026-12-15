"""Mori P1 local contracts, numerical invariants and optional GPU smoke test. Apache-2.0."""
import importlib.util
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from avescopio.p0_core import calibration_metrics, sigmoid_np
from avescopio.v12_model import (
    FEATURES, UnsupervisedSiteAdapter, apply_expert_calibration_np, apply_hierarchical_v12_np,
    build_torch_v12_modules, build_v12_features_np, compute_disjoint_prototypes_np,
    fit_expert_calibration_oof, temporal_blocks,
)
from scripts.v12.benchmark_v12_ablation import (
    MATRIX, benchmark, holm_correction, paired_bootstrap, write_summary,
)
from scripts.v12.birdcode_adapter import BirdCodeAdapter, SR, align_frames_np
from scripts.v12.build_v12_catalog import reconcile_v12_catalog
from scripts.v12.extract_v12_features import extract_recording, load_cache
from scripts.v12.train_v12_oof import grouped_folds, masked_loss, oof_calibrators, predict_site, train_v12


def synthetic(i, n=12):
    rng = np.random.default_rng(20+i)
    y = rng.integers(0, 2, (n, 2))
    z = rng.normal(size=(n, 2, 3)) + y[..., None] - .5
    return dict(site=f"s{i}", continent=f"c{i//2}", a=np.arange(n), b=np.arange(n)+2,
                silent=np.arange(n) == 0, y=y, logits=z, coverage=np.array([[1, 1, 1], [1, 0, 0]], bool),
                p_emb=rng.normal(size=(n, 4)), b_emb=rng.normal(size=(n, 3)))


class TestTaxonomy(unittest.TestCase):
    def test_union_and_relations(self):
        rows = reconcile_v12_catalog(
            ["Only Perch", "Old name", "Parent", "Taxon A", "Taxon B", "Unknown"],
            [{"scientific_name": "New name"}, {"scientific_name": "BN only"}],
            ["Child A", "Child B", "Code only"], {"New name": 0, "Geo only": 1},
            {"old name": "New name", "Parent": ["Child A", "Child B"],
             "Taxon A": {"relation": "lump", "target": "Combined"},
             "Taxon B": {"relation": "lump", "target": "Combined"},
             "Unknown": {"relation": "ambiguous", "targets": ["Child A", "Child B"]}})
        by_name = {r["scientific"]: r for r in rows}
        self.assertIn("Code only", by_name)
        self.assertIn("BN only", by_name)
        self.assertNotIn("Geo only", by_name)
        self.assertTrue(by_name["Only Perch"]["has_perch"])
        self.assertFalse(by_name["Only Perch"]["has_bn3"])
        self.assertEqual(by_name["Only Perch"]["relation"]["bn3"], "missing")
        self.assertEqual(by_name["Unknown"]["relation"]["perch"], "ambiguous")
        self.assertFalse(by_name["Unknown"]["has_perch"])
        self.assertEqual(by_name["Combined"]["indices"]["perch"], [3, 4])
        self.assertEqual(by_name["Combined"]["relation"]["perch"], "lump")
        self.assertEqual(by_name["New name"]["relation"]["perch"], "synonym")
        self.assertEqual(by_name["New name"]["relation"]["bn3"], "exact")
        self.assertTrue(by_name["New name"]["has_geo3"])
        for child in ("Child A", "Child B"):
            self.assertEqual(by_name[child]["relation"]["perch"], "split")
            self.assertEqual(by_name[child]["mapping_confidence"]["perch"], .5)
        self.assertEqual(len(rows), len({r["canonical_taxon_id"] for r in rows}))

    def test_invalid_mapping(self):
        with self.assertRaises(ValueError):
            reconcile_v12_catalog(["A"], [], [], {}, {"A": {"relation": "typo"}})


class TestBirdCode(unittest.TestCase):
    def test_raw_contract_and_native_grid(self):
        wav = np.linspace(-.75, .5, 3*SR, dtype=np.float32)
        calls = []
        p = np.linspace(.1, .9, 23, dtype=np.float32)[:, None]
        adapter = BirdCodeAdapter("mock", lambda x: calls.append(x) or p, frame_rate=7.6)
        for audio, sr in ((wav, 16000), (wav[:, None], SR), (wav.astype(int), SR)):
            with self.assertRaises(ValueError):
                adapter.frames(audio, sr)
        self.assertEqual(calls, [])
        for hop in (.5, 1.5):
            starts = np.arange(0., 3., hop)
            got = adapter.predict(wav, SR, starts, starts+hop)
            np.testing.assert_array_equal(calls[-1], wav)
            for t, start in enumerate(starts):
                weights = np.maximum(0, np.minimum(np.arange(1, 24)/7.6, start+hop) -
                                     np.maximum(np.arange(23)/7.6, start))
                mean = np.average(p[:, 0], weights=weights)
                peak = max(p[weights > 0, 0])
                np.testing.assert_allclose(got[t, 0], [peak, mean, peak-mean], atol=1e-6)

    def test_partial_support_and_boundaries(self):
        actual = align_frames_np([[.1], [.9]], [0, .25], [.25, 1], [0, .2, 1], [.25, .4, 2])
        np.testing.assert_allclose(actual[:, 0], [[.1, .1, 0], [.9, .7, .2], [0]*3], atol=1e-6)

    def test_onnx_injected(self):
        model = SimpleNamespace(get_inputs=lambda: [SimpleNamespace(name="audio")],
                                run=lambda names, feeds: [np.zeros((1, 2, 3))])
        adapter = BirdCodeAdapter("onnx", model, frame_rate=2, logits=True)
        p, a, b = adapter.frames(np.ones(SR, np.float32), SR)
        np.testing.assert_equal(p, .5)
        np.testing.assert_equal(a, [0., .5])
        np.testing.assert_equal(b, [.5, 1.])

    def test_static_export_crops_tail(self):
        def run(names, feeds):
            self.assertEqual(feeds["audio"].shape, (1, 2*SR))
            np.testing.assert_equal(feeds["audio"][0, SR:], 0.)
            return [np.ones((1, 4, 1))]
        model = SimpleNamespace(get_inputs=lambda: [SimpleNamespace(name="audio", shape=[1, 2*SR])],
                                run=run)
        adapter = BirdCodeAdapter("onnx", model, frame_rate=2)
        p, a, b = adapter.frames(np.ones(SR, np.float32), SR)
        self.assertEqual(len(p), 2)
        np.testing.assert_equal(b, [.5, 1.])


class TestFeatures(unittest.TestCase):
    def test_disjoint_and_single_call(self):
        a = np.array([0, 9, 10, 19, 20, 30, 40]) + 200_000_000
        b = a+10
        emb = np.array([[1, 0]]*5 + [[0, 1]]*2)
        sil = np.zeros(len(a), bool)
        p = np.array([.99, .99, .9, .7, .1, .1, .1])[:, None]
        def compute():
            return compute_disjoint_prototypes_np(emb, emb, p, a, b, sil)
        # [9,19) overlaps the query by one sample. [10,20) overlaps [19,29).
        np.testing.assert_equal(compute()[0], 0)
        p[4] = .8
        np.testing.assert_equal(compute()[0, 0, 2:], 2)
        sil[4] = True
        np.testing.assert_equal(compute()[0], 0)
        sil[:] = False
        p[:] = .01
        p[0] = .99
        np.testing.assert_equal(compute(), 0)
        z = np.full((len(a), 1, 3), -8.)
        z[0, 0, 0] = 7.
        f = build_v12_features_np(z, [[True, False, False]], a, b, sil, p_emb=emb)
        self.assertEqual(f[0, 0, 0], 7.)
        np.testing.assert_equal(f[..., 19:23], 0)

    def test_dual_centering_and_cap(self):
        a = np.arange(12)
        emb = np.eye(2)[[0]*5+[1]*7]
        p = np.array([.9]*5 + [.1]*7)[:, None]
        result = compute_disjoint_prototypes_np(emb, emb, p, a, a+1, np.zeros(12, bool))
        np.testing.assert_equal(result[0, 0], [1., 1., 3., 3.])
        np.testing.assert_equal(result[..., 2:].max(), 3.)
        one = compute_disjoint_prototypes_np(emb, None, p, a, a+1, np.zeros(12, bool), max_prototypes=1)
        np.testing.assert_equal(one[0, 0], [1, 0, 2, 0])

    def test_32_features_masks_and_context(self):
        z = np.ones((5, 3, 3), np.float32)
        z[1] = 100.
        z[:, 1, 0] = 3.
        z[:, 2] = np.nan
        m = np.array([[1, 0, 1], [1, 1, 0], [0, 0, 0]], bool)
        a = np.arange(5)
        f = build_v12_features_np(z, m, a, a+2, a == 4, view_std=np.ones_like(z),
                                  sed=np.ones_like(z), occurrence=[1., 0., .5], has_geo3=[1, 0, 0])
        self.assertEqual(f.shape, (5, 3, 32))
        self.assertEqual(len(set(FEATURES)), 32)
        self.assertTrue(np.isfinite(f).all())
        np.testing.assert_equal(f[4], 0)
        np.testing.assert_equal(f[:, 2], 0)
        np.testing.assert_equal(f[0, 0, [1, 4, 7, 9, 11]], 0)
        self.assertEqual(f[0, 0, 6], -2.)
        np.testing.assert_allclose(f[0, 0, 15:19], sigmoid_np(1.))
        np.testing.assert_equal(f[0, 1, 27:32], 0)
        np.testing.assert_equal(f[0, 0, 27:32], [1, 1, 1, 3, 1])


class TestCalibration(unittest.TestCase):
    def test_held_out_improvement(self):
        rng = np.random.default_rng(14)
        latent = rng.normal(size=(3000, 4))
        y = rng.binomial(1, sigmoid_np(latent))
        z = latent[..., None]*[2., 3., 4.] + [2., 1., -3.]
        z[:, 2:] += 1.5
        params = fit_expert_calibration_oof(z[:2000], y[:2000], [0, 0, 1, 1])
        self.assertTrue(np.all(np.array(params["temperature"]) > 0))
        u = apply_expert_calibration_np(z[2000:], json.loads(json.dumps(params)))
        for m in range(3):
            before = calibration_metrics(y[2000:], sigmoid_np(z[2000:, :, m]))
            after = calibration_metrics(y[2000:], sigmoid_np(u[..., m]))
            for metric in ("brier", "nll"):
                self.assertLess(after[metric], before[metric])

    def test_grouped_no_leakage(self):
        rows = [synthetic(i) for i in range(6)]
        rows.append(synthetic(0))
        for mode in ("site", "continent"):
            counts = np.zeros(len(rows))
            for fit, held in grouped_folds(rows, 3, mode):
                counts[held] += 1
                self.assertFalse({rows[i][mode] for i in fit} & {rows[i][mode] for i in held})
            np.testing.assert_equal(counts, 1)
        before = oof_calibrators(rows, 3)[0]
        rows[0]["y"][:] = 1
        rows[-1]["logits"][:] = 99
        self.assertEqual(oof_calibrators(rows, 3)[0], before)

    def test_adaptation(self):
        cold = UnsupervisedSiteAdapter()
        self.assertEqual(cold.update("A", [100.]*500), 0.)
        adapt = UnsupervisedSiteAdapter("adaptive")
        first = adapt.update("A", [-10.])
        many = adapt.update("A", [-10.]*500)
        self.assertLess(abs(first), abs(many))
        self.assertLessEqual(abs(many), .75)
        old_scale = adapt.rescue_scale
        adapt.update("B", np.zeros(500), disagreement=10, snr=-10, density=1)
        self.assertLess(adapt.rescue_scale, old_scale)
        self.assertLessEqual(abs(adapt.delta), .75)
        self.assertEqual(adapt.update("C", [-10.]), first)
        self.assertEqual(adapt.count, 1)

    def test_rescue(self):
        z = np.array([[-.1, -.1, -.1], [1., -.2, -.2], [-2., 10., -2.]])
        q = np.array([.99, .99, .99])
        sil = [False, False, True]
        regular = apply_hierarchical_v12_np(z, q, .5, gamma=1., silent=sil)
        np.testing.assert_allclose(regular[:2], z[:2]+1.)
        for h in (.4, .5, .6, .9):
            strict = apply_hierarchical_v12_np(z, q, 1., gamma=4., h_th=h,
                                               strict_no_new_species=True, silent=sil)
            new = (sigmoid_np(strict) >= h).any(0)
            original = (sigmoid_np(z[:2]) >= h).any(0)
            self.assertFalse((new & ~original).any())
            self.assertTrue(np.isneginf(strict[2]).all())



class TestExtractor(unittest.TestCase):
    def test_sequential_sessions_cache_and_geo(self):
        events = []
        bn3_width = 3

        class Session:
            def __init__(self, source):
                self.source = source
                events.append("+"+source)

            def __del__(self):
                events.append("-"+self.source)

            def get_inputs(self):
                return [SimpleNamespace(name="x", shape=[None, None])]

            def get_outputs(self):
                return [SimpleNamespace(name="label", shape=[None, 2]),
                        SimpleNamespace(name="embedding", shape=[None, 1])]

            def run(self, names, feeds):
                x = feeds["x"]
                if self.source == "geo3":
                    np.testing.assert_equal(x[:, 2], np.arange(1, 49))
                    return [np.column_stack([x[:, 2]/48, x[:, 2]/96])]
                width = int((5 if self.source == "perch" else bn3_width)*SR)
                if x.shape[1] != width:
                    raise AssertionError(x.shape)
                return [np.full((len(x), 2), .7), np.ones((len(x), 1))]

        catalog = reconcile_v12_catalog(["A", "B"], ["B"], ["A"], {"B": 0}, {})
        factories = {m: lambda m=m: Session(m) for m in ("perch", "bn3", "geo3")}
        factories["birdcode"] = lambda: BirdCodeAdapter(
            "mock", lambda x: np.full((int(np.ceil(len(x)/SR*7.6)), 1), .75), frame_rate=7.6)
        wav = np.ones(14*SR, np.float32)*.2
        wav[:3*SR] = 0.
        with TemporaryDirectory() as temp:
            def extract(hop):
                return extract_recording(wav, catalog, temp, factories, {m: m for m in factories},
                                         2., 1., block=3, batch_size=2, hop=hop)
            root = extract(1.5)
            self.assertEqual(len(root.name), 64)
            expected = ["+perch", "-perch", "+bn3", "-bn3", "+geo3", "-geo3"]
            self.assertEqual(events, expected)
            self.assertEqual(extract(1.5), root)
            self.assertEqual(events, expected)
            self.assertNotEqual(extract(.5), root)
            data = load_cache(root)
            self.assertTrue(data["silent"][0])
            self.assertFalse(data["silent"][-1])
            np.testing.assert_equal(data["coverage"], [[1, 0, 1], [1, 1, 0]])
            np.testing.assert_equal(data["occurrence"], [0, 1])
            np.testing.assert_equal(data["sed"][:, 0, 0], .75)
            np.testing.assert_equal(data["logits"][:, 1, 2], 0)
            self.assertEqual(data["p_emb"].dtype, np.float16)
            self.assertEqual(load_cache(root, [1])["logits"].shape[1], 1)
            with self.assertRaises(ValueError):
                load_cache(root, [-1])
            bn3_width = 5
            del factories["birdcode"]
            root5 = extract_recording(wav, catalog, temp, factories, {m: m for m in factories},
                                      2., 1., bn3_window_sec=5.)
            self.assertNotEqual(root5, root)
            data5 = load_cache(root5)
            self.assertNotIn("sed", data5)
            self.assertFalse(data5["coverage"][:, 2].any())


class TestBenchmark(unittest.TestCase):
    def test_holm_and_exact_paired_ap(self):
        np.testing.assert_allclose(holm_correction([.03, .01, .04, .2]), [.09, .04, .09, .2])
        y = [np.array([[1], [0]]), np.array([[0], [1]])]
        tied = [np.full_like(r, .5, dtype=float) for r in y]
        for unit in ([1, 2], ["A", "A"]):
            result = paired_bootstrap(y, y, tied, unit, n_boot=30)
            self.assertEqual(result["delta"], .5)
            self.assertEqual(result["ci95"], [.5, .5])
            self.assertEqual(paired_bootstrap(y, y, y, unit, 30)["p"], 1.)

    def test_matrix_output_and_hash(self):
        records = []
        for i in range(4):
            y = np.array([[0], [1], [0]])
            preds = {k: y*.8+.1 if k != "E08" else 1-y for k in MATRIX}
            records.append(dict(site=str(i//2), y=y, starts=[0, 1, 2], ends=[1, 2, 3],
                                boxes=[[0, 1, 2]], **preds))
        result = benchmark(records, n_boot=30)
        self.assertEqual(list(result["rows"]), [f"E{i:02d}" for i in range(14)])
        self.assertEqual(result["rows"]["E13"]["event_f1"], 1.)
        self.assertAlmostEqual(result["rows"]["E13"]["site"]["delta"], 2/3)
        self.assertNotEqual(result["config_hash"], benchmark(records, n_boot=31)["config_hash"])
        with TemporaryDirectory() as tmp:
            write_summary(result, tmp)
            self.assertEqual(json.loads((Path(tmp)/"ablation.json").read_text()), result)
            self.assertIn("E13", (Path(tmp)/"ablation.md").read_text(encoding="utf-8"))
        records[0]["E07"] = np.zeros((2, 1))
        with self.assertRaises(ValueError):
            benchmark(records, n_boot=2)


@unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch optional")
class TestTorch(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        cls.device = "cuda" if torch.cuda.is_available() else "cpu"
        cls.m = build_torch_v12_modules()

    def test_avex_raw_audio(self):
        import torch

        class DenseModel(torch.nn.Module):
            def forward(self, audio):
                return audio[:, ::4000, None]

        adapter = BirdCodeAdapter("avex", DenseModel(), frame_rate=8)
        wav = np.arange(SR, dtype=np.float32)/SR
        p, a, b = adapter.frames(wav, SR)
        np.testing.assert_equal(p[:, 0], wav[::4000])
        self.assertEqual(b[-1], 1.)

    def test_calibrator_parity(self):
        import torch
        r = synthetic(0)
        params = fit_expert_calibration_oof(r["logits"], r["y"], [0, 1], r["coverage"])
        model = self.m.ExpertCalibrator(params)
        z = model(torch.tensor(r["logits"], dtype=torch.float32), torch.tensor(r["coverage"]))
        np.testing.assert_allclose(z.detach().numpy(),
                                   apply_expert_calibration_np(r["logits"], params, r["coverage"]), atol=2e-5)

    def test_blocks_masks_parameters_and_gradient(self):
        import torch
        torch.manual_seed(9)
        gate = self.m.ContextualGateFusion().to(self.device).eval()
        temporal = self.m.MoriV12TemporalNet().to(self.device).eval()
        head = self.m.MoriV12PresenceHead().to(self.device)
        x = torch.randn(3, 263, 32, device=self.device)
        x[0, :, 12:15] = torch.tensor([1, 0, 0], device=self.device)
        x[1, :, 12:15] = 1.
        x[2, :, 12:15] = 0.
        base, w = gate(x, return_weights=True)
        torch.testing.assert_close(base[0], x[0, :, 0])
        self.assertFalse(w[2].any())
        self.assertFalse(w[0, :, 1:].any())
        z = temporal.forward_blocks(x, base)
        self.assertEqual(z.shape, (3, 263))
        self.assertTrue((abs(z-base) <= 1.50001).all())
        with torch.no_grad():
            for src, core, dst in temporal_blocks(263):
                torch.testing.assert_close(z[:, dst], temporal(x[:, src], base[:, src])[:, core])
        aux = torch.randn(3, 11, device=self.device)
        q = head(aux[:, :6], *aux[:, 6:].unbind(-1))
        # cuDNN retains the GRU backward reserve space only during training.
        temporal.train()
        train_logits = temporal(x[:, :32], base[:, :32])
        (q.mean()+train_logits.mean()).backward()
        total = 0
        for net in (gate, temporal, head):
            total += sum(p.numel() for p in net.parameters())
            self.assertGreater(sum(float(p.grad.abs().sum()) for p in net.parameters()), 0)
        self.assertLess(total, 1_000_000)

    def test_masked_loss(self):
        import torch
        for kind in ("bce", "asl"):
            z = torch.tensor([1., 5.], requires_grad=True)
            masked_loss(z, torch.tensor([1., float("nan")]), torch.tensor([True, False]), kind).backward()
            self.assertLess(float(z.grad[0]), 0.)
            self.assertEqual(float(z.grad[1]), 0.)

    def test_nested_training_and_checkpoint(self):
        import torch
        rows = [synthetic(i) for i in range(4)]
        with TemporaryDirectory() as tmp:
            report = train_v12(rows, tmp, folds=2, epochs=1, seeds=(7, 19), device=self.device)
            self.assertEqual(len(report["metrics"]), 8)
            for fold in report["metrics"]:
                self.assertNotIn(fold["site"], fold["training_sites"])
            ckpt = torch.load(Path(tmp)/"mori-v12-p1.pt", weights_only=True, map_location="cpu")
            self.assertEqual(len(ckpt["temporal"]), 2)
            self.assertEqual(ckpt["manifest"]["config_hash"], report["config_hash"])
            self.assertTrue(np.isfinite(np.load(Path(tmp)/"site-0-adaptive.npy")).all())
            unlabeled = synthetic(6)
            del unlabeled["y"]
            scores, = predict_site([unlabeled], Path(tmp)/"mori-v12-p1.pt", device=self.device)
            self.assertEqual(scores.shape, (12, 2))
            self.assertTrue(np.isfinite(scores).all())
            np.testing.assert_equal(scores[0], 0)


if __name__ == "__main__":
    unittest.main()

