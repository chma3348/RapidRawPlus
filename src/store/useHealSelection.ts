import { create } from 'zustand';

/**
 * The heal or clone spot selected on the photo, shared by the canvas (which
 * draws it and its source) and the Retouch panel (Refresh source, Delete).
 * A spot is one brush stroke: line `lineIndex` of sub-mask `subMaskId` in
 * patch `patchId`.
 */
export interface HealSpotRef {
  key: string;
  patchId: string;
  subMaskId: string;
  lineIndex: number;
}

export type HealAction = 'refresh' | 'delete';

export interface Offset {
  x: number;
  y: number;
}

/** A heal or clone stroke as stored on its brush sub-mask. */
export interface HealLine {
  points?: Offset[];
  brushSize?: number;
  /** Where the user dragged the source to, relative to the stroke. */
  cloneOffset?: Offset;
  /**
   * Where the heal chose to borrow from, reported back after each run.
   * `painted`: it borrowed from nowhere, and was painted to fit instead.
   */
  autoOffset?: Offset & { painted?: boolean };
  /** Asked with Refresh source to be copied from the photo, not painted. */
  copied?: boolean;
  /** Sources turned down with Refresh source, kept clear of next time. */
  rejectedSources?: Offset[];
  /** 'eraser' for a stroke that takes away from the others, not a spot. */
  tool?: string;
}

/** The lines of a brush sub-mask's parameters, if it has any. */
export const healLines = (parameters: unknown): HealLine[] | undefined => {
  const lines = (parameters as { lines?: unknown } | null | undefined)?.lines;
  return Array.isArray(lines) ? (lines as HealLine[]) : undefined;
};

/**
 * Lightroom's Tool Overlay: when the spots' pins show. Auto shows them while
 * the pointer is over the photo, Always keeps them up, Never hides them.
 */
export type HealOverlayMode = 'auto' | 'always' | 'never';

const OVERLAY_MODE_KEY = 'darkroom.healOverlayMode';

const loadOverlayMode = (): HealOverlayMode => {
  try {
    const stored = localStorage.getItem(OVERLAY_MODE_KEY);
    if (stored === 'auto' || stored === 'always' || stored === 'never') return stored;
  } catch {
    // Storage unavailable: fall back to the default.
  }
  return 'auto';
};

interface HealSelectionState {
  selected: HealSpotRef | null;
  select: (spot: HealSpotRef | null) => void;
  /** Asked for by the panel or a key; the canvas, which owns the spots, acts. */
  action: { kind: HealAction; id: number } | null;
  request: (kind: HealAction) => void;
  overlayMode: HealOverlayMode;
  setOverlayMode: (mode: HealOverlayMode) => void;
  /** Toggled with O to see the result: pins, outlines and red mask hidden. */
  overlaysHidden: boolean;
  setOverlaysHidden: (hidden: boolean) => void;
}

export const useHealSelection = create<HealSelectionState>((set) => ({
  selected: null,
  select: (selected) => set({ selected }),
  action: null,
  request: (kind) => set((s) => ({ action: { kind, id: (s.action?.id ?? 0) + 1 } })),
  overlayMode: loadOverlayMode(),
  setOverlayMode: (overlayMode) => {
    try {
      localStorage.setItem(OVERLAY_MODE_KEY, overlayMode);
    } catch {
      // Not remembered this time; the choice still applies.
    }
    set({ overlayMode });
  },
  overlaysHidden: false,
  setOverlaysHidden: (overlaysHidden) => set({ overlaysHidden }),
}));
