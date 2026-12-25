import type { SubMask } from '../components/panel/right/Masks';
import type { AiPatch } from './adjustments';

/**
 * A cheap fingerprint of what a patch's sub-masks select. Mask bitmaps are
 * megabytes of base64, so those are sampled rather than copied whole.
 */
export const selectionSignature = (subMasks: SubMask[] = []) =>
  JSON.stringify(
    subMasks.map((sm: SubMask) => {
      // The request id changes when a run starts, not when the selection does.
      const { maskDataBase64, lines, subjectRequestId: _request, ...rest } = sm.parameters || {};
      const data = typeof maskDataBase64 === 'string' ? maskDataBase64 : '';
      let hash = 2166136261;
      const step = Math.max(1, Math.floor(data.length / 512));
      for (let i = 0; i < data.length; i += step) hash = Math.imul(hash ^ data.charCodeAt(i), 16777619);
      return [
        sm.id,
        sm.type,
        sm.mode,
        sm.visible,
        sm.invert,
        sm.opacity,
        rest,
        data.length,
        hash,
        Array.isArray(lines)
          ? lines.map((l: { tool?: string; brushSize?: number; points?: unknown }) => [
              l.tool,
              l.brushSize,
              JSON.stringify(l.points),
            ])
          : null,
      ];
    }),
  );

/**
 * The selection each fill was last run on, by patch id: when it differs from
 * the patch's selection now, the fill is out of date and the panel says so.
 * Kept for this session only; a reopened photo starts with nothing to compare.
 */
export const fillSelections = new Map<string, string>();
export const fillSelectionOf = (patchId: string) => fillSelections.get(patchId);

/** Fills whose selections were moved with the photo (turned, flipped) are as
 *  up to date as they were. */
export function carryFillSelections(prev: AiPatch[] = [], next: AiPatch[] = []) {
  if (prev === next || fillSelections.size === 0) return;
  for (const patch of next) {
    const before = prev.find((p) => p.id === patch.id);
    if (before && fillSelections.get(patch.id) === selectionSignature(before.subMasks)) {
      fillSelections.set(patch.id, selectionSignature(patch.subMasks));
    }
  }
}
