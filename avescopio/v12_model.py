"""Mori v12 P1 (Apache-2.0). NumPy uses [time, taxon, expert], in EXPERTS order.
All supports are half-open intervals in the same units (prefer integer sample offsets).
No inference runtimes or weights are loaded on import.
"""
from __future__ import annotations

from functools import lru_cache
from types import SimpleNamespace

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from avescopio.p0_core import (
    geo_logodds_delta, logit_np, nonoverlapping_support_mask, sigmoid_np, softplus_np,
)

EXPERTS = ("perch", "bn3", "birdcode")
RELATIONS = ("exact", "synonym", "split", "lump", "ambiguous", "missing")
TAXONOMY = "mori-v12.1/perch-2.0+bn3-3.0.1+birdcode"
FEATURES = (
    *(f"{kind}_{m}" for kind in ("logit", "std", "margin") for m in EXPERTS),
    "diff_pb", "diff_pc", "diff_bc", *(f"has_{m}" for m in EXPERTS),
    "local_max", "local_mean", "recording_max", "recording_mean",
    "sim_p", "sim_b", "support_p", "support_b",
    "snr", "noise", "activity", "polyphony", "sed_max", "sed_mean", "sharpness",
    "geo_delta", "has_geo3",
)


def taxon_key(name):
    key = " ".join(name.strip().casefold().split())
    if not key:
        raise ValueError("Empty taxon")
    return key


def catalog_indices(catalog, source):
    """All contributing native columns (e.g. many-to-one lump), never a -1 gather."""
    return [row["indices"][source] if row[f"has_{source}"] else [] for row in catalog]


def _intervals(starts, ends, n):
    a, b = (np.asarray(x, dtype=np.float64) for x in (starts, ends))
    if (a.shape != (n,) or b.shape != (n,) or not np.isfinite([a, b]).all()
            or np.any(b <= a) or np.any(np.diff(a) < 0) or np.any(np.diff(b) < 0)):
        raise ValueError("Expected sorted nonempty support intervals")
    return a, b


def independent_indices(scores, a, b, valid, k=3):
    """Greedy NMS on real sample supports. Reject even a one-sample overlap."""
    keep = np.array(valid, dtype=bool, copy=True)
    chosen = []
    for _ in range(k):
        if not keep.any():
            break
        j = int(np.argmax(np.where(keep, scores, -np.inf)))
        chosen.append(j)
        keep &= (a >= b[j]) | (b <= a[j])
    return chosen


def compute_disjoint_prototypes_np(p_emb, b_emb, probs, starts, ends, silent,
                                   threshold=0.5, max_prototypes=3):
    """Return [T,C,4] cosine contrasts and support counts. Memory holds up to three
    independent exemplar prototypes per species, with a two-vote admission rule.
    Re-run NMS only where the query invalidates a winner. No query contributes
    to its background median (up to 128 evenly spaced recording landmarks).
    """
    if not 1 <= max_prototypes <= 3:
        raise ValueError("Expected 1..3 prototypes")
    p = np.asarray(probs, np.float32)
    n, c = p.shape
    a, b = _intervals(starts, ends, n)
    valid = ~np.asarray(silent, bool)
    out = np.zeros((n, c, 4), np.float32)
    if not valid.any() or (p_emb is None and b_emb is None):
        return out
    bg = np.flatnonzero(valid)
    bg = bg[np.linspace(0, len(bg)-1, min(len(bg), 128), dtype=int)]
    # P0 uses float32 internally. Recheck exact sample bounds for long recordings.
    allow = nonoverlapping_support_mask(a, b, a[bg], b[bg], valid[bg])
    allow &= (a[bg] >= b[:, None]) | (b[bg] <= a[:, None])
    spaces = {}
    for m, emb in enumerate((p_emb, b_emb)):
        if emb is None:
            continue
        x = np.asarray(emb, np.float32)
        x = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)
        sim = x @ x[bg].T
        median = np.zeros(n, np.float32)
        ok = allow.any(axis=1)
        median[ok] = np.nanmedian(np.where(allow[ok], sim[ok], np.nan), axis=1)
        spaces[m] = x, median

    active_cols = np.flatnonzero((valid[:, None] & (p >= threshold)).sum(axis=0) >= 2)
    for j in active_cols:
        eligible = valid & (p[:, j] >= threshold)
        def select(mask):
            # Admission always requires two disjoint votes even if the
            # configuration retains only the best exemplar.
            return independent_indices(p[:, j], a, b, mask, max(2, max_prototypes))

        winners = select(eligible)
        overlap = ((a[:, None] < b[winners]) & (b[:, None] > a[winners])).any(axis=1)

        def score(rows, ids):
            if len(ids) < 2 or not len(rows):
                return
            for m, (x, median) in spaces.items():
                out[rows, j, m] = (x[rows] @ x[ids[:max_prototypes]].T).max(axis=1) - median[rows]
                out[rows, j, m+2] = len(ids)

        score(np.flatnonzero(valid & ~overlap), winners)
        for t in np.flatnonzero(valid & overlap):
            score([t], select(eligible & ((a >= b[t]) | (b <= a[t]))))
    return out


def _context(p, a, b, valid, radius=20):
    """Local and full-recording statistics in linear memory, without a T x T mask."""
    n, c = p.shape
    p = np.where(valid[:, None], p, 0)
    left, right = np.searchsorted(b, a, "right"), np.searchsorted(a, b)
    sums = np.vstack([np.zeros(c), np.cumsum(p, axis=0, dtype=np.float64)])
    cnt = np.r_[0, valid.cumsum()]
    def mean(i, j, k, l):
        return (sums[j]-sums[i]+sums[l]-sums[k]) / np.maximum(
            1, cnt[j]-cnt[i]+cnt[l]-cnt[k])[:, None]
    out = np.zeros((n, c, 4), np.float32)
    pre = np.vstack([np.zeros(c), np.maximum.accumulate(p, axis=0)])
    post = np.vstack([np.maximum.accumulate(p[::-1], axis=0)[::-1], np.zeros(c)])
    out[..., 2] = np.maximum(pre[left], post[right])
    out[..., 3] = mean(0, left, right, n)
    lo = np.clip(np.arange(n)-radius, 0, left)
    hi = np.clip(np.arange(n)+radius+1, right, n)
    out[..., 1] = mean(lo, left, right, hi)
    for t in range(n):
        out[t, :, 0] = np.maximum(p[lo[t]:left[t]].max(0, initial=0),
                                  p[right[t]:hi[t]].max(0, initial=0))
    return out


def competitive_margins(z, mask):
    """Compare with the strongest other available taxon, respecting ties."""
    scores = np.where(mask, z, -np.inf)
    if scores.shape[1] < 2:
        return np.zeros_like(z)
    second, first = np.partition(scores, -2, axis=1)[:, -2:].transpose(1, 0, 2)
    rival = np.where(scores == first[:, None], second[:, None], first[:, None])
    return np.where(mask & np.isfinite(rival), z-rival, 0)


def build_v12_features_np(logits, coverage, starts, ends, silent, *, view_std=None,
                          margins=None, p_emb=None, b_emb=None, acoustics=None,
                          sed=None, occurrence=None, has_geo3=None):
    """Calibrated logits [T,C,3], coverage [C,3], optional acoustics [T,4],
    SED [T,C,3], annual occurrence [C]. Missing evidence is neutral."""
    z = np.asarray(logits, np.float32)
    n, c, m = z.shape
    if m != 3 or not n or not c:
        raise ValueError("Expected nonempty time, taxon and three expert axes")
    mask = np.broadcast_to(np.asarray(coverage, bool), z.shape)
    valid = ~np.asarray(silent, bool)
    a, b = _intervals(starts, ends, n)
    f = np.zeros((n, c, len(FEATURES)), np.float32)
    f[..., :3] = np.where(mask, z, 0)
    if view_std is not None:
        f[..., 3:6] = np.where(mask, view_std, 0)
    f[..., 6:9] = competitive_margins(z, mask) if margins is None else np.where(mask, margins, 0)
    for col, (i, j) in enumerate(((0, 1), (0, 2), (1, 2)), 9):
        f[..., col] = np.where(mask[..., i] & mask[..., j], abs(z[..., i]-z[..., j]), 0)
    f[..., 12:15] = mask
    p = np.where(mask, sigmoid_np(f[..., :3]), 0).max(-1)
    f[..., 15:19] = _context(p, a, b, valid)
    f[..., 19:23] = compute_disjoint_prototypes_np(p_emb, b_emb, p, a, b, silent)
    if acoustics is not None:
        f[..., 23:27] = np.asarray(acoustics)[:, None, :]
    else:
        f[..., 25] = p.max(1, keepdims=True)
        f[..., 26] = (p > 0.5).sum(1, keepdims=True)
    if sed is not None:
        f[..., 27:30] = np.where(mask[..., 2:3], sed, 0)
    if occurrence is not None:
        geo = np.isfinite(occurrence) if has_geo3 is None else np.asarray(has_geo3, bool)
        f[..., 30] = np.where(geo, geo_logodds_delta(occurrence), 0)
        f[..., 31] = geo
    f[~valid] = 0
    f[~mask.any(-1)] = 0
    if not np.isfinite(f).all():
        raise ValueError("Nonfinite feature")
    return f


def fit_expert_calibration_oof(logits, labels, groups, coverage=None, valid=None, l2=1e-4):
    """Fit on the training partition of one fold. train_v12_oof handles cross-fitting.
    Group indices must come from the training partition or a frozen taxonomy.
    """
    z, y = np.asarray(logits), np.asarray(labels)
    g = np.asarray(groups, int)
    if y.ndim != 2 or z.shape != (*y.shape, 3) or g.shape != (y.shape[1],) or g.min() < 0:
        raise ValueError("Expected [T,C,3], [T,C], [C]")
    if not np.isin(y[~np.isnan(y)], [0, 1]).all():
        raise ValueError("Expected binary labels or NaN")
    mask = np.isfinite(z) & np.isfinite(y[..., None])
    if coverage is not None:
        mask &= np.asarray(coverage, bool)
    if valid is not None:
        v = np.asarray(valid, bool)
        mask &= (v[:, None] if v.ndim == 1 else v)[..., None]
    params = []
    for m in range(3):
        t, j = np.nonzero(mask[..., m])
        x, target, group = z[t, j, m].astype(float), y[t, j].astype(float), g[j]
        init = np.zeros(3 + g.max())
        init[0] = np.log(np.expm1(1.0))

        def objective(w):
            temp = softplus_np(w[0])
            u = (x-w[1]-w[2+group])/temp
            loss = np.mean(np.logaddexp(0, u) - target*u)
            grad = (expit(u)-target)/(len(u)*temp)
            dw = np.r_[-np.sum(grad*u)*expit(w[0]), -grad.sum(),
                       -np.bincount(group, weights=grad, minlength=len(w)-2)]
            return loss + l2*np.sum((w-init)**2), dw + 2*l2*(w-init)

        w = init
        if len(x) and target.min() != target.max():
            result = minimize(objective, init, method="L-BFGS-B", jac=True,
                              bounds=[(-5, 50)] + [(-40, 40)]*(len(init)-1))
            if not result.success:
                raise RuntimeError(result.message)
            w = result.x
        params.append(w)
    raw = np.array(params)
    return {"groups": g.tolist(), "raw_temperature": raw[:, 0].tolist(),
            "temperature": softplus_np(raw[:, 0]).tolist(), "bias": raw[:, 1].tolist(),
            "group_bias": raw[:, 2:].T.tolist()}


def apply_expert_calibration_np(logits, params, coverage=None):
    shift = np.asarray(params["bias"]) + np.asarray(params["group_bias"])[params["groups"]]
    u = (np.asarray(logits)-shift)/softplus_np(np.asarray(params["raw_temperature"]))
    return np.where(True if coverage is None else coverage, u, 0).astype(np.float32)


class UnsupervisedSiteAdapter:
    """Streaming site-level statistics. Only unlabeled observations enter update."""
    def __init__(self, track="inductive", reference=-3.0, strength=1.0):
        if track not in ("inductive", "adaptive") or not 0 <= strength <= 1:
            raise ValueError("Invalid adaptation preset")
        self.track, self.reference, self.strength = track, reference, strength
        self.reset()

    def reset(self, site=None):
        self.site, self.count, self.delta, self.rescue_scale = site, 0, 0., 1.
        self.stats = np.zeros(5)

    def update(self, site, logits, disagreement=0., snr=0., density=0.):
        if site != self.site:
            self.reset(site)
        z = np.asarray(logits, float)
        if self.track == "inductive" or not z.size:
            return self.delta
        p = np.clip(expit(z), 1e-9, 1-1e-9)
        entropy = -(p*np.log2(p)+(1-p)*np.log2(1-p))
        obs = np.array([np.percentile(z, [10, 25]).mean(), np.median(entropy),
                        np.median(np.abs(disagreement)), np.median(snr), np.median(density)])
        if not np.isfinite(obs).all():
            raise ValueError("Nonfinite site observations")
        n = len(np.atleast_1d(z))
        self.count += n
        self.stats += (obs-self.stats) * (n/self.count)
        bg, ent, diff, snr_db, dens = self.stats
        uncertainty = np.clip(.45*ent + .25*np.tanh(diff/3) +
                              .15*expit(-snr_db/5) + .15*np.clip(dens, 0, 1), 0, 1)
        shrink = self.strength*self.count/(self.count+32)
        self.delta = float(shrink*np.clip(self.reference-bg, -.75, .75)*(1-.5*uncertainty))
        self.rescue_scale = float(1-shrink*uncertainty)
        return self.delta


def apply_hierarchical_v12_np(z, q_rc, g_local, gamma=.5, h_th=.5,
                              strict_no_new_species=False, silent=None):
    """Return logits. Strict admission uses the original non-silent high set."""
    if not 0 < h_th < 1:
        raise ValueError("Expected probability threshold in (0,1)")
    base = np.asarray(z)
    active = np.ones(len(base), bool) if silent is None else ~np.asarray(silent, bool)
    correction = gamma*np.clip(g_local, 0, 1)*np.clip(logit_np(np.asarray(q_rc)), -2, 2)
    if strict_no_new_species:
        admitted = (sigmoid_np(base[active]) >= h_th).any(0)
        correction = np.where(admitted, correction, np.minimum(correction, 0))
    updated = base + correction
    # Keep the reference sigmoid and the result in the same precision even
    # when the site prior was estimated with higher precision.
    if base.dtype.kind == "f":
        updated = updated.astype(base.dtype)
    return np.where(active[:, None], updated, -np.inf)


def temporal_blocks(length, block=128, halo=32):
    """Yield input, local core, and destination slices for training and inference."""
    if block < 1 or halo < 0:
        raise ValueError("Invalid block or halo")
    for i in range(0, length, block):
        a, b = max(0, i-halo), min(length, i+block)
        yield slice(a, min(length, b+halo)), slice(i-a, b-a), slice(i, b)


@lru_cache(maxsize=1)
def build_torch_v12_modules():
    """Lazy module factory. Checkpoints contain state_dicts and JSON metadata only."""
    import torch
    from torch import nn
    from torch.nn import functional as F

    class ExpertCalibrator(nn.Module):
        def __init__(self, params):
            super().__init__()
            for name in ("raw_temperature", "bias", "group_bias"):
                setattr(self, name, nn.Parameter(torch.tensor(params[name], dtype=torch.float32)))
            self.register_buffer("groups", torch.tensor(params["groups"], dtype=torch.long))

        def forward(self, z, coverage=None):
            u = (z-self.bias-self.group_bias[self.groups])/F.softplus(self.raw_temperature)
            return u if coverage is None else u.masked_fill(~coverage.bool(), 0)

    class ContextualGateFusion(nn.Module):
        def __init__(self, expert_dropout=.15):
            super().__init__()
            self.expert_dropout = expert_dropout
            self.gate = nn.Sequential(nn.Linear(32, 64), nn.SiLU(), nn.Dropout(.15),
                                      nn.Linear(64, 32), nn.SiLU(), nn.Dropout(.15),
                                      nn.Linear(32, 3))

        def forward(self, x, coverage=None, return_weights=False, return_features=False):
            mask = (x[..., 12:15] if coverage is None else coverage).bool().expand_as(x[..., :3])
            if self.training and self.expert_dropout:
                kept = mask & (torch.rand_like(x[..., :3]) >= self.expert_dropout)
                mask = torch.where(kept.any(-1, keepdim=True), kept, mask)
            # The temporal residual must not read a dropped expert's raw
            # logits, margins, frame evidence, or pairwise differences.
            pair = mask[..., [0, 0, 1]] & mask[..., [1, 2, 2]]
            features = torch.cat([
                x[..., :9].masked_fill(~torch.cat([mask]*3, dim=-1), 0),
                x[..., 9:12].masked_fill(~pair, 0), mask.to(x.dtype), x[..., 15:27],
                x[..., 27:30].masked_fill(~mask[..., 2:3], 0), x[..., 30:],
            ], dim=-1)
            raw = self.gate(features)
            score = raw.masked_fill(~mask, torch.finfo(raw.dtype).min)
            w = score.softmax(-1)*mask
            z = (w*features[..., :3]).sum(-1).masked_fill(~mask.any(-1), -80.)
            if return_features:
                return z, features
            return (z, w) if return_weights else z

    class MoriV12TemporalNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.project = nn.Linear(32, 64)
            self.tcn = nn.ModuleList(nn.Conv1d(64, 64, 3, padding=d, dilation=d)
                                     for d in (1, 3, 9))
            self.gru = nn.GRU(64, 64, num_layers=2, batch_first=True,
                              bidirectional=True, dropout=.15)
            self.head = nn.Sequential(nn.LayerNorm(128), nn.Linear(128, 32),
                                      nn.SiLU(), nn.Linear(32, 1))

        def forward(self, x, base):
            h = self.project(x).transpose(1, 2)
            for conv in self.tcn:
                h = h + F.silu(conv(h))
            h, _ = self.gru(h.transpose(1, 2))
            return base + 1.5*torch.tanh(self.head(h).squeeze(-1))

        def forward_blocks(self, x, base, block=128, halo=32):
            return torch.cat([self(x[:, src], base[:, src])[:, core]
                              for src, core, _ in temporal_blocks(x.size(1), block, halo)], 1)

    class MoriV12PresenceHead(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(nn.Linear(11, 32), nn.GELU(approximate="tanh"),
                                     nn.Linear(32, 1))

        def forward(self, peaks, sim_comb, disagreement, sed, noise, has_embeddings):
            # peaks = three independent maxima, top-5 mean, log duration and geo
            aux = torch.stack([sim_comb, disagreement, sed, noise, has_embeddings], -1)
            return self.net(torch.cat([peaks, aux], -1)).squeeze(-1)

    return SimpleNamespace(ExpertCalibrator=ExpertCalibrator, ContextualGateFusion=ContextualGateFusion,
                           MoriV12TemporalNet=MoriV12TemporalNet, MoriV12PresenceHead=MoriV12PresenceHead)

