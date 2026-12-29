import assert from 'node:assert/strict';
import { test } from 'node:test';
import { brightnessSet, INITIAL_ADJUSTMENTS, normalizeLoadedAdjustments, withReadings } from '../src/utils/adjustments';
import { transferableAdjustments, withOwnReading } from '../src/utils/photoOwnedAdjustments';
import { mixAdjustments } from '../src/utils/presetMix';

test('Brightness raised from 0 bends the tones as shown; a saved one keeps its look until it is back at 0', () => {
  const fresh = { ...INITIAL_ADJUSTMENTS, ...brightnessSet(1, INITIAL_ADJUSTMENTS) };
  assert.equal(fresh.brightnessShown, true);
  assert.equal(brightnessSet(0.5, fresh).brightnessShown, true);

  const saved = normalizeLoadedAdjustments({ ...INITIAL_ADJUSTMENTS, brightness: 1 });
  assert.ok(!saved.brightnessShown);
  const moved = { ...saved, ...brightnessSet(1.5, saved) };
  assert.equal(moved.brightnessShown, false);
  const back = { ...moved, ...brightnessSet(0, moved) };
  assert.equal(brightnessSet(1, back).brightnessShown, true);
  assert.equal(normalizeLoadedAdjustments(JSON.parse(JSON.stringify(fresh))).brightnessShown, true);
});

test('Brightness is never copied without its reading, nor its reading without it', () => {
  const now = { brightness: 1, brightnessShown: true };
  assert.deepEqual(withReadings({ brightness: 1 }, now), now);
  assert.deepEqual(withReadings({ brightness: 1 }, { brightness: 1 }), { brightness: 1, brightnessShown: false });
  assert.deepEqual(withReadings({ exposure: 1 }, now), { exposure: 1 });
});

test('a preset from before keeps its look at any strength, on any photo', () => {
  const photo = { brightness: 2, brightnessShown: true };
  const old = { brightness: 1, contrast: 10 };
  assert.equal({ ...photo, ...transferableAdjustments(old) }.brightnessShown, false);
  assert.equal({ ...photo, ...mixAdjustments(withOwnReading(old), 50) }.brightnessShown, false);
  assert.equal({ ...photo, ...transferableAdjustments({ contrast: 10 }) }.brightnessShown, true);
  assert.equal(mixAdjustments(withOwnReading({ ...old, brightnessShown: true }), 50).brightnessShown, true);
});
