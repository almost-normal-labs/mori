const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const f = require('../web/dist/js/v11-fusion.js');

const PARAMS = JSON.parse(fs.readFileSync(path.join(__dirname, '../models/sota-v11/v11_fusion_params.json'), 'utf8'));

test('v11 Noisy-OR fusion matches Python reference and masks BN3-only species', () => {
  const zb = new Float32Array([2.5, -3.0, 1.0, -5.0, 0.5, -1.0]);
  const zp = new Float32Array([-1.0, -4.0, 2.0, -6.0, -7.0, 1.5]);
  const hp = new Uint8Array([1, 1, 0]);
  const gd = f.geoLogOddsDelta(new Float32Array([0.85, 0.02, 0.50]));
  const z = f.fuseNoisyOR(zb, zp, hp, gd, 2, 3, PARAMS);
  assert.ok(Math.abs(z[0] - 2.837518) < 1e-4);
  assert.ok(Math.abs(z[1] - (-3.668442)) < 1e-4);
  // Species index 2 has hasPerch=0 and geo=0.50 -> exact BN3 passthrough (no Perch penalty!)
  assert.ok(Math.abs(z[2] - 1.0) < 1e-5);
  assert.ok(Math.abs(z[5] - (-1.0)) < 1e-5);
});

test('v11 recording presence head matches Python reference and rewards independent peaks', () => {
  const ref = new Float32Array([1.5, 0.2, -1.0, 2.1, -0.5, 1.8]);
  const gd = f.geoLogOddsDelta(new Float32Array([0.85]))[0];
  const qRef = f.recordingPresenceProb(ref, new Uint8Array(6), gd, PARAMS);
  assert.ok(Math.abs(qRef - 0.275279) < 1e-4, `Expected parity with Python (0.275279), got ${qRef}`);

  const multiPeak = new Float32Array(20).fill(-5.0);
  multiPeak[2] = 2.2; multiPeak[8] = 2.0; multiPeak[15] = 1.9;
  const singlePeak = new Float32Array(20).fill(-5.0);
  singlePeak[2] = 2.2;
  const qMulti = f.recordingPresenceProb(multiPeak, new Uint8Array(20), 1.5, PARAMS);
  const qSingle = f.recordingPresenceProb(singlePeak, new Uint8Array(20), 1.5, PARAMS);
  assert.ok(qMulti > qSingle, `Expected multi-peak (${qMulti}) > single-peak (${qSingle})`);
});

test('v11 recording presence masks silent frames and responds to non-zero simComb and minSep=4', () => {
  // All-silent frames must ignore zCol values completely (never leaking -15 or bogus peaks)
  const loudSilent = new Float32Array([9.0, 9.0, 9.0, 9.0, 9.0, 9.0]);
  const allSilent = new Uint8Array([1, 1, 1, 1, 1, 1]);
  const qSil = f.recordingPresenceProb(loudSilent, allSilent, 0.0, PARAMS, { minSep: 4 });
  assert.ok(qSil < 0.05, `All-silent recording should yield near-zero presence, got ${qSil}`);

  // Non-zero positive prototype similarity (simComb) increases presence probability
  const z = new Float32Array(12).fill(-2.0);
  z[2] = 1.2; z[8] = 1.0;
  const zeroSim = new Float32Array(12).fill(0.0);
  const posSim = new Float32Array(12).fill(1.2);
  const qNoSim = f.recordingPresenceProb(z, new Uint8Array(12), 0.5, PARAMS, { minSep: 4, simComb: zeroSim });
  const qWithSim = f.recordingPresenceProb(z, new Uint8Array(12), 0.5, PARAMS, { minSep: 4, simComb: posSim });
  assert.ok(qWithSim > qNoSim, `Expected positive simComb (${qWithSim}) > zero simComb (${qNoSim})`);
});
