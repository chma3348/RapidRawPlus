import { INITIAL_ADJUSTMENTS, INITIAL_MASK_ADJUSTMENTS, type MaskContainer } from './adjustments';
import { defaultV3Controls } from './colorV3';

// Which sections are open, and which curve editor shows, change no pixels.
const NOT_EDITS = new Set(['sectionVisibility', 'curveMode']);

/** Whether the mixer, grading, detail or their neighbours are off neutral. */
function v3HasEdits(v3: Record<string, any>): boolean {
  const neutral = defaultV3Controls() as Record<string, any>;
  return Object.entries(v3).some(([key, value]) => {
    if (key === 'revision' || !(key in neutral) || value === null || value === undefined) return false;
    const usual = neutral[key];
    if (typeof usual !== 'object' || Array.isArray(usual)) return JSON.stringify(value) !== JSON.stringify(usual);
    return Object.entries(value).some(([k, v]) => k in usual && v !== usual[k]);
  });
}

/** Whether a mask changes the picture yet. */
export function maskHasEdits(mask: Pick<MaskContainer, 'adjustments'>): boolean {
  const defaults: Record<string, unknown> = { ...INITIAL_ADJUSTMENTS, ...INITIAL_MASK_ADJUSTMENTS };
  return Object.entries(mask.adjustments ?? {}).some(([key, value]) => {
    if (NOT_EDITS.has(key) || value === null || value === undefined) return false;
    if (key === 'v3') return v3HasEdits(value as Record<string, any>);
    const usual = key in defaults ? defaults[key] : typeof value === 'number' ? 0 : undefined;
    return usual !== undefined && usual !== null && JSON.stringify(value) !== JSON.stringify(usual);
  });
}

/**
 * Whether the red highlight is over the photo, as in Lightroom. It shows the
 * area of a mask that does nothing yet and goes with the first adjustment, so
 * the edit itself is what you see. Pointing at the mask in the list, or
 * dragging one of its shape sliders, brings it back for as long as that
 * lasts. O shows or hides it by choice until the next adjustment.
 */
export function showsMaskHighlight(state: {
  mask: Pick<MaskContainer, 'adjustments'> | null | undefined;
  chosen: boolean | null;
  hovered: boolean;
  shaping: boolean;
  matte: boolean;
}): boolean {
  if (state.hovered || state.shaping || state.matte) return true;
  return state.chosen ?? (!!state.mask && !maskHasEdits(state.mask));
}
