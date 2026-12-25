import { create } from 'zustand';
import { currentColorEngine } from '../utils/currentColorEngine';
import { Adjustments, INITIAL_ADJUSTMENTS, MaskContainer, AiPatch, settleAiPatches } from '../utils/adjustments';
import { SelectedImage, WaveformData, BrushSettings } from '../components/ui/AppProperties';
import { ChannelConfig } from '../components/adjustments/Curves';
import { ImageDimensions } from '../hooks/useImageRenderSize';
import { ToolType } from '../components/panel/right/Masks';
import { OverlayMode } from '../components/panel/right/CropPanel';
import { SentPatches, sameJson } from '../utils/backendPayload';

/** Sky Replace's brush, as the canvas needs it. */
export interface SkyBrush {
  erase: boolean;
  /** Diameter, as a share of the photo's long edge. */
  size: number;
  /** 0..1: the share of the radius, from the edge in, that fades. */
  feather: number;
  /** A finished stroke, as fractions of the photo as shown (turned, flipped
   *  and straightened, before the crop). */
  onStroke(points: Array<{ x: number; y: number }>, erase: boolean): void;
}

export interface InteractivePatch {
  url: string;
  normX: number;
  normY: number;
  normW: number;
  normH: number;
}

interface EditorState {
  colorV3Error: string | null;
  maskMatteView: boolean;
  setMaskMatteView: (v: boolean) => void;
  // The mask highlight (utils/maskHighlight.ts): what O chose, null while it
  // comes and goes by itself; the mask or part pointed at in the list; and
  // whether a shape slider is held.
  maskHighlightChosen: boolean | null;
  hoveredMaskId: string | null;
  isMaskShaping: boolean;
  // Core Image & Adjustments
  selectedImage: SelectedImage | null;
  adjustments: Adjustments;
  previewOverride: Adjustments | null;

  // History State
  history: Adjustments[];
  historyIndex: number;

  // Previews & Overlays
  finalPreviewUrl: string | null;
  uncroppedAdjustedPreviewUrl: string | null;
  transformedOriginalUrl: string | null;
  interactivePatch: InteractivePatch | null;
  /** Zoomed in: the visible region rendered at the size it is shown at,
   * drawn over the whole-picture preview (placed like a patch). */
  zoomTile: InteractivePatch | null;
  /** When panning or zooming last came to rest (the zoom tile follows it). */
  viewSettledAt: number;
  showOriginal: boolean;

  // Analytics
  histogram: ChannelConfig | null;
  waveform: WaveformData | null;
  isWaveformVisible: boolean;
  activeWaveformChannel: string;
  waveformHeight: number;

  // Interaction State
  isSliderDragging: boolean;
  zoom: number;
  displaySize: ImageDimensions;
  previewSize: ImageDimensions;
  baseRenderSize: ImageDimensions;
  originalSize: ImageDimensions;

  // Tools State
  isRotationActive: boolean;
  overlayMode: OverlayMode;
  overlayRotation: number;
  isStraightenActive: boolean;
  isWbPickerActive: boolean;
  // Color Mixer eyedropper: click the photo to pick which HSL band to edit.
  isMixerPickerActive: boolean;
  mixerPickedColor: { hue: number; sat: number; val: number } | null;
  liveRotation: number | null;
  brushSettings: BrushSettings | null;

  // Masks & AI
  activeMaskContainerId: string | null;
  activeMaskId: string | null;
  activeAiPatchContainerId: string | null;
  activeAiSubMaskId: string | null;
  // Patch row under the cursor — the red overlay shows on hover instead
  // of permanently covering the finished edit.
  hoveredAiPatchId: string | null;
  // Sky Replace's detected sky (a mask data URL), shown in red on the
  // canvas while a sky is being chosen.
  skyMaskOverlay: string | null;
  // Set by Sky Replace while a sky is on the photo: dragging on the canvas
  // moves it. Deltas are fractions of the whole photo's width and height.
  skyDrag: ((dx: number, dy: number, done: boolean) => void) | null;
  // Set by Sky Replace while its brush is on: dragging on the canvas paints
  // the sky mask instead (and wins over moving the sky).
  skyBrush: SkyBrush | null;
  isMaskControlHovered: boolean;
  isGeneratingAiMask: boolean;
  isGeneratingAi: boolean;
  isAIConnectorConnected: boolean;
  hasRenderedFirstFrame: boolean;
  patchesSentToBackend: SentPatches;
  /** The photo the backend has finished opening (its load_image resolved).
   * Renders wait for it: the editor shows a remembered photo at once, while
   * the backend may still be decoding it. */
  loadedPath: string | null;

  // Clipboard
  copiedSectionAdjustments: any | null;
  copiedMask: MaskContainer | null;
  copiedAdjustments: Adjustments | null;

  // Actions
  setEditor: (updater: Partial<EditorState> | ((state: EditorState) => Partial<EditorState>)) => void;
  pushHistory: (newAdjustments: Adjustments) => void;
  undo: () => void;
  redo: () => void;
  resetHistory: (initialState: Adjustments) => void;
  goToHistoryIndex: (index: number) => void;
}

// The adjustments each photo's sidecar is known to hold: as loaded, or as
// last handed to the save. A render settling saves only when the editor's
// differ, so looking at a photo never rewrites its sidecar (and thumbnail).
// Kept for the most recent photos only; one forgotten is saved once more.
const savedAdjustments = new Map<string, Adjustments>();
const SAVED_ADJUSTMENTS_KEPT = 50;

export function rememberSavedAdjustments(path: string, adjustments: Adjustments) {
  savedAdjustments.delete(path);
  savedAdjustments.set(path, adjustments);
  if (savedAdjustments.size > SAVED_ADJUSTMENTS_KEPT) {
    const oldest = savedAdjustments.keys().next().value;
    if (oldest !== undefined) savedAdjustments.delete(oldest);
  }
}

/** Whether `adjustments` differ from what `path`'s sidecar is known to hold
 * (unknown counts as different). Same object first: edits replace what they
 * change, so an untouched photo's adjustments are usually the very object
 * loaded. Otherwise compared as JSON, part by part: parts an edit left alone
 * are the same objects and skipped, so fills' megabytes are not written out
 * twice after every slider move. */
export function adjustmentsUnsaved(path: string, adjustments: Adjustments): boolean {
  const saved = savedAdjustments.get(path);
  if (saved === undefined) return true;
  return !sameJson(saved, adjustments);
}

/**
 * The editor's debounced history push (useEditorActions), registered by the
 * editor: undo, redo and history jumps first record an edit still waiting
 * (else an undo then skips it, and its late push wipes the redo steps), and
 * a history reset (another photo) drops it, so it never lands there.
 */
let pendingHistory: { flush: () => void; cancel: () => void } | null = null;
export function setPendingHistory(debounced: { flush: () => void; cancel: () => void }) {
  pendingHistory = debounced;
}

export const useEditorStore = create<EditorState>((set) => ({
  selectedImage: null,
  adjustments: INITIAL_ADJUSTMENTS,
  previewOverride: null,
  history: [INITIAL_ADJUSTMENTS],
  historyIndex: 0,

  finalPreviewUrl: null,
  colorV3Error: null,
  uncroppedAdjustedPreviewUrl: null,
  showOriginal: false,
  histogram: null,
  waveform: null,
  isWaveformVisible: false,
  activeWaveformChannel: 'luma',
  waveformHeight: 220,

  isSliderDragging: false,
  interactivePatch: null,
  zoomTile: null,
  viewSettledAt: 0,
  activeMaskContainerId: null,
  activeMaskId: null,
  activeAiPatchContainerId: null,
  activeAiSubMaskId: null,
  hoveredAiPatchId: null,
  skyMaskOverlay: null,
  skyDrag: null,
  skyBrush: null,

  zoom: 1,
  maskMatteView: false,
  maskHighlightChosen: null,
  hoveredMaskId: null,
  isMaskShaping: false,
  setMaskMatteView: (v: boolean) => set({ maskMatteView: v }),
  displaySize: { width: 0, height: 0 },
  previewSize: { width: 0, height: 0 },
  baseRenderSize: { width: 0, height: 0 },
  originalSize: { width: 0, height: 0 },

  isRotationActive: false,
  overlayMode: 'thirds',
  overlayRotation: 0,
  transformedOriginalUrl: null,
  isStraightenActive: false,
  isWbPickerActive: false,
  isMixerPickerActive: false,
  mixerPickedColor: null,
  liveRotation: null,

  copiedSectionAdjustments: null,
  copiedMask: null,
  brushSettings: { size: 50, feather: 50, tool: ToolType.Brush },
  copiedAdjustments: null,

  isGeneratingAiMask: false,
  isAIConnectorConnected: false,
  isGeneratingAi: false,
  isMaskControlHovered: false,
  hasRenderedFirstFrame: false,
  patchesSentToBackend: new SentPatches(),
  loadedPath: null,

  setEditor: (updater) =>
    set((state) => {
      const update = typeof updater === 'function' ? updater(state) : updater;
      return {
        ...update,
        ...(update.adjustments ? { adjustments: currentColorEngine(update.adjustments) } : {}),
        ...(update.previewOverride ? { previewOverride: currentColorEngine(update.previewOverride) } : {}),
      };
    }),

  pushHistory: (newAdj) =>
    set((state) => {
      const newHistory = state.history.slice(0, state.historyIndex + 1);
      newHistory.push(currentColorEngine(newAdj));
      if (newHistory.length > 50) newHistory.shift();
      return { history: newHistory, historyIndex: newHistory.length - 1 };
    }),

  undo: () => {
    pendingHistory?.flush();
    set((state) => {
      if (state.historyIndex > 0) {
        const newIndex = state.historyIndex - 1;
        // A step recorded mid-run must not bring back a spinner once it ended.
        const restored = currentColorEngine(state.history[newIndex]);
        return { historyIndex: newIndex, adjustments: state.isGeneratingAi ? restored : settleAiPatches(restored) };
      }
      return state;
    });
  },

  redo: () => {
    pendingHistory?.flush();
    set((state) => {
      if (state.historyIndex < state.history.length - 1) {
        const newIndex = state.historyIndex + 1;
        // A step recorded mid-run must not bring back a spinner once it ended.
        const restored = currentColorEngine(state.history[newIndex]);
        return { historyIndex: newIndex, adjustments: state.isGeneratingAi ? restored : settleAiPatches(restored) };
      }
      return state;
    });
  },

  resetHistory: (initialState) => {
    pendingHistory?.cancel();
    set({
      history: [currentColorEngine(initialState)],
      historyIndex: 0,
      adjustments: currentColorEngine(initialState),
    });
  },

  goToHistoryIndex: (index) => {
    pendingHistory?.flush();
    set((state) => {
      if (index >= 0 && index < state.history.length) {
        // A step recorded mid-run must not bring back a spinner once it ended.
        const restored = currentColorEngine(state.history[index]);
        return { historyIndex: index, adjustments: state.isGeneratingAi ? restored : settleAiPatches(restored) };
      }
      return state;
    });
  },
}));
