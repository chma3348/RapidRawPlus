import assert from 'node:assert/strict';
import { test } from 'node:test';
import { neutralise, warmthAndTintFor, whiteBalanceGains } from '../src/utils/whiteBalance';

test('Warmth and Tint are the colour engine’s', () => {
  // The same numbers are pinned in src-tauri/src/color_engine/plan.rs.
  for (const [warmth, tint, long, short] of [
    [50, 0, 1.31188, 0.43073],
    [-50, 0, 0.70486, 2.87096],
    [100, -40, 1.3669, 0.19564],
    [0, 60, 1.32788, 1.78824],
    [-100, 100, 0.97378, 27.40964],
  ]) {
    const g = whiteBalanceGains(warmth, tint);
    assert.ok(Math.abs(g[0] / long - 1) < 1e-4 && Math.abs(g[2] / short - 1) < 1e-4, `${warmth} ${tint}: ${g}`);
  }
});

test('the sliders found are the sliders that were set', () => {
  for (const temperature of [-90, -20, 0, 35, 90])
    for (const tint of [-80, -10, 0, 25, 80]) {
      const back = warmthAndTintFor(whiteBalanceGains(temperature, tint));
      assert.ok(Math.abs(back.temperature - temperature) < 0.01, `${temperature} ${tint}: ${back.temperature}`);
      assert.ok(Math.abs(back.tint - tint) < 0.01, `${temperature} ${tint}: ${back.tint}`);
    }
});

test('the eyedropper cools a warm grey, warms a blue one, and leaves grey alone', () => {
  assert.ok(neutralise([0.3, 0.2, 0.12], {}).temperature < -10);
  assert.ok(neutralise([0.12, 0.2, 0.3], {}).temperature > 10);
  assert.ok(neutralise([0.2, 0.26, 0.2], {}).tint > 5);
  const same = neutralise([0.2, 0.2, 0.2], { temperature: 20, tint: -5 });
  assert.ok(Math.abs(same.temperature - 20) < 0.01 && Math.abs(same.tint + 5) < 0.01);
  // Colours no light could make still give sliders in range.
  for (const rgb of [
    [1, 0, 0],
    [0, 0, 1],
    [0, 1, 0],
    [0, 0, 0],
  ]) {
    const s = neutralise(rgb, { temperature: 60, tint: 60 });
    assert.ok(Math.abs(s.temperature) <= 100 && Math.abs(s.tint) <= 100, `${rgb}: ${JSON.stringify(s)}`);
  }
});
