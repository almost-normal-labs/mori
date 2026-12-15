/* Avescopio Global v11 — Pure-JS Calibrated Noisy-OR (8p) + Hierarchical 2-Stage Presence Decoder
 * License: Apache-2.0 | Zero dependencies | Exact numerical parity with Python engine & ONNX mobile packs.
 */
(function (root, factory) {
  if (typeof module === 'object' && module.exports) module.exports = factory();
  else root.AvescopioV11Fusion = factory();
}(typeof self !== 'undefined' ? self : this, function () {
  'use strict';

  function sigmoid(x) {
    const c = x > 80 ? 80 : (x < -80 ? -80 : x);
    return 1.0 / (1.0 + Math.exp(-c));
  }

  function logit(p, eps = 1e-6) {
    const c = p < eps ? eps : (p > 1 - eps ? 1 - eps : p);
    return Math.log(c / (1 - c));
  }

  function softplus(x) {
    return Math.log1p(Math.exp(-Math.abs(x))) + (x > 0 ? x : 0);
  }

  function gelu(x) {
    return 0.5 * x * (1.0 + Math.tanh(Math.sqrt(2.0 / Math.PI) * (x + 0.044715 * x * x * x)));
  }

  function geoLogOddsDelta(occ, piRef = 0.50, clipVal = 3.0) {
    const ref = logit(piRef, 1e-3);
    const out = new Float32Array(occ.length);
    for (let i = 0; i < occ.length; i++) {
      const d = logit(occ[i], 1e-3) - ref;
      out[i] = d > clipVal ? clipVal : (d < -clipVal ? -clipVal : d);
    }
    return out;
  }

  /**
   * Calibrated Noisy-OR Fusion (8 params) with explicit single-model mask (`hasPerch`).
   * zBn3, zPerch: flat Float32Array of shape [T * C] (zPerch already centered: perch_logit - 9.6, or spatial / 0.70).
   */
  function fuseNoisyOR(zBn3, zPerch, hasPerch, geoDelta, T, C, params) {
    const p = params.noisy_or;
    const ab = softplus(p.ab), bb = p.bb;
    const ap = softplus(p.ap), bp = p.bp;
    const a = Math.min(2.5, Math.max(0.1, softplus(p.alpha)));
    const b = Math.min(2.5, Math.max(0.1, softplus(p.beta)));
    const wg = p.wg, bias = p.bias;

    const out = new Float32Array(T * C);
    for (let t = 0; t < T; t++) {
      const row = t * C;
      for (let c = 0; c < C; c++) {
        const zb = zBn3[row + c];
        const gd = geoDelta ? geoDelta[c] : 0.0;
        if (hasPerch && !hasPerch[c]) {
          out[row + c] = zb + wg * gd;
          continue;
        }
        const zp = zPerch[row + c];
        const ub = ab * zb + bb;
        const up = ap * zp + bp;
        const s = Math.min(40.0, Math.max(1e-6, a * softplus(ub) + b * softplus(up)));
        const zOr = s + Math.log(Math.max(1e-7, 1.0 - Math.exp(-s)));
        out[row + c] = zOr + wg * gd + bias;
      }
    }
    return out;
  }

  /**
   * Recording-level presence probability q_rc using 3 temporally independent peaks over strictly
   * non-silent frames + top-5 valid mean + optional prototype similarity (simComb) + log(1+T).
   * P0 fix: never treats silent frames as -15.0 valid peaks; supports opts={minSep, simComb}.
   */
  function recordingPresenceProb(zCol, silent, geoD, params, opts) {
    const T = zCol.length;
    const minSep = (opts && typeof opts.minSep === 'number') ? opts.minSep : 3;
    const simComb = (opts && opts.simComb) ? opts.simComb : null;
    const used = new Uint8Array(T);
    const validIdx = [];
    for (let t = 0; t < T; t++) {
      if (silent && silent[t]) used[t] = 1;
      else validIdx.push(t);
    }
    const tEff = validIdx.length;
    const peaks = [-10.0, -10.0, -10.0];
    for (let k = 0; k < 3; k++) {
      let bestI = -1, bestV = -Infinity;
      for (let t = 0; t < T; t++) {
        if (!used[t] && zCol[t] > bestV) { bestV = zCol[t]; bestI = t; }
      }
      if (bestI >= 0) {
        peaks[k] = bestV;
        const a = Math.max(0, bestI - minSep), b = Math.min(T, bestI + minSep + 1);
        for (let j = a; j < b; j++) used[j] = 1;
      }
    }
    let top5 = -10.0;
    let simTop = 0.0;
    if (tEff > 0) {
      validIdx.sort((i, j) => zCol[j] - zCol[i]);
      const kk = Math.min(5, tEff);
      let sZ = 0.0, sSim = 0.0;
      for (let i = 0; i < kk; i++) {
        const idx = validIdx[i];
        sZ += zCol[idx];
        if (simComb) sSim += simComb[idx];
      }
      top5 = sZ / kk;
      simTop = simComb ? (sSim / kk) : 0.0;
    }

    const logT = Math.log1p(Math.max(1, tEff));
    const x = [peaks[0] / 4.0, peaks[1] / 4.0, peaks[2] / 4.0, top5 / 4.0, simTop, geoD / 3.0, logT / 6.0];
    const pr = params.presence_head;
    const Wlin = pr['lin.weight'][0], blin = pr['lin.bias'][0];
    let zLin = blin;
    for (let i = 0; i < 7; i++) zLin += x[i] * Wlin[i];

    const W0 = pr['net.0.weight'], b0 = pr['net.0.bias'];
    const W2 = pr['net.2.weight'][0], b2 = pr['net.2.bias'][0];
    let zMlp = b2;
    for (let h = 0; h < W0.length; h++) {
      let s = b0[h];
      for (let i = 0; i < 7; i++) s += x[i] * W0[h][i];
      zMlp += gelu(s) * W2[h];
    }
    return sigmoid(zLin + 0.3 * zMlp);
  }

  return { sigmoid, logit, softplus, gelu, geoLogOddsDelta, fuseNoisyOR, recordingPresenceProb };
}));
