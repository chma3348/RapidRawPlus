import { useCallback } from 'react';
import { invoke } from '@tauri-apps/api/core';
import debounce from 'lodash.debounce';
import { toast } from 'react-toastify';
import { useEditorStore } from '../store/useEditorStore';
import { useLibraryStore } from '../store/useLibraryStore';
import { useSettingsStore } from '../store/useSettingsStore';
import { useProcessStore } from '../store/useProcessStore';
import {
  Adjustments,
  INITIAL_ADJUSTMENTS,
  COPYABLE_ADJUSTMENT_KEYS,
  PasteMode,
  LensAdjustment,
  normalizeLoadedAdjustments,
  settleAiPatches,
  v3ForPaste,
  mergePastedV3,
  lutReadingFor,
  withLutReading,
} from '../utils/adjustments';
import { Invokes } from '../components/ui/AppProperties';
import { globalImageCache } from '../utils/ImageLRUCache';
import { syncFillAdjustmentMasks } from '../utils/fillAdjustmentMasks';
import { applyToPhotos, layOnOpenPhoto } from '../utils/applyToPhotos';
import { carryCrop, carryShapes, carryThroughWarp, isTurned, turnPhoto, warpOf } from '../utils/orientation';

/** Records an undo step once changes settle. A slider held still is not settled: one drag is one step, recorded when it is let go. */
export const debouncedSetHistory = debounce((newAdj: Adjustments) => {
  if (useEditorStore.getState().isSliderDragging) debouncedSetHistory(newAdj);
  else useEditorStore.getState().pushHistory(newAdj);
}, 500);
useEditorStore.subscribe((state, before) => {
  if (before.isSliderDragging && !state.isSliderDragging) debouncedSetHistory.flush();
});

export const debouncedSave = debounce((path: string, adjustmentsToSave: Adjustments) => {
  invoke(Invokes.SaveMetadataAndUpdateThumbnail, { path, adjustments: settleAiPatches(adjustmentsToSave) }).catch(
    (err) => {
      console.error('Auto-save failed:', err);
      toast.error(`Failed to save changes: ${err}`);
    },
  );
}, 300);

// The photo the copied settings came from: a pasted crop and masks are
// fitted from its frame to each photo's (see apply_adjustments_to_paths).
let copiedFromPath: string | null = null;

export function useEditorActions() {
  const setEditor = useEditorStore((s) => s.setEditor);

  const setAdjustments = useCallback(
    (value: Partial<Adjustments> | ((prev: Adjustments) => Adjustments)) => {
      setEditor((state) => {
        const prev = state.adjustments;
        const changed = typeof value === 'function' ? value(prev) : { ...prev, ...value };
        const newAdjustments = syncFillAdjustmentMasks(carryShapes(prev, changed, state.selectedImage));
        debouncedSetHistory(newAdjustments);
        return { adjustments: newAdjustments };
      });
    },
    [setEditor],
  );

  const handleRotate = useCallback(
    (degrees: number) => {
      const { selectedImage } = useEditorStore.getState();
      setAdjustments((prev) => turnPhoto(prev, degrees > 0, selectedImage));
    },
    [setAdjustments],
  );

  /** Applies Transform or lens correction settings. */
  const applyWarp = useCallback(
    async (change: Partial<Adjustments>) => {
      const { selectedImage, adjustments } = useEditorStore.getState();
      try {
        const carried = await carryThroughWarp(adjustments, change, selectedImage);
        // Another photo was opened, or this one edited, while masks moved.
        const now = useEditorStore.getState();
        if (now.selectedImage?.path !== selectedImage?.path) return;
        const { masks, aiPatches } = carried;
        const untouched =
          now.adjustments.masks === adjustments.masks && now.adjustments.aiPatches === adjustments.aiPatches;
        setAdjustments((prev) => ({ ...prev, ...change, ...(untouched ? { masks, aiPatches } : {}) }));
      } catch (err) {
        console.error('Masks could not follow the photo:', err);
        setAdjustments((prev) => ({ ...prev, ...change }));
      }
    },
    [setAdjustments],
  );

  const handleAutoAdjustments = useCallback(async () => {
    const selectedImage = useEditorStore.getState().selectedImage;
    if (!selectedImage?.isReady) return;
    try {
      const current = useEditorStore.getState().adjustments;
      const { v3: own, ...shared }: any = await invoke('auto_color_v3', {
        path: selectedImage.path,
        edits: current,
      });
      setAdjustments((prev: Adjustments) => ({
        ...prev,
        ...shared,
        v3: { ...(prev.v3 || {}), ...own } as any,
      }));
    } catch (err) {
      toast.error(`Failed to apply auto adjustments: ${err}`);
    }
  }, [setAdjustments]);

  const handleLutSelect = useCallback(
    async (path: string, inputSpace?: Adjustments['lutInputSpace']) => {
      const isAndroid = useSettingsStore.getState().osPlatform === 'android';
      try {
        const result: { size: number } = await invoke('load_and_parse_lut', { path });
        let name = isAndroid
          ? await invoke<string>('resolve_android_content_uri_name', { uriStr: path })
          : path.split(/[\\/]/).pop() || 'LUT';
        setAdjustments((prev: Adjustments) => ({
          ...prev,
          lutPath: path,
          lutName: name,
          lutSize: result.size,
          lutIntensity: 100,
          lutInputSpace: inputSpace ?? lutReadingFor(path, prev),
          sectionVisibility: { ...(prev.sectionVisibility || INITIAL_ADJUSTMENTS.sectionVisibility), effects: true },
        }));
      } catch (err) {
        toast.error(`Failed to load LUT: ${err}`);
      }
    },
    [setAdjustments],
  );

  const setLutPreviewOverride = useCallback(
    (path: string | null) => {
      setEditor((state) => {
        if (!path) return { previewOverride: null };
        const name = path.split(/[\\/]/).pop() || 'LUT';
        return {
          previewOverride: {
            ...state.adjustments,
            lutPath: path,
            lutName: name,
            lutIntensity: state.adjustments.lutIntensity,
            lutInputSpace: lutReadingFor(path, state.adjustments),
          },
        };
      });
    },
    [setEditor],
  );

  const handleResetAdjustments = useCallback(
    (paths?: string[]) => {
      const { multiSelectedPaths, libraryActivePath, setLibrary } = useLibraryStore.getState();
      const { selectedImage, resetHistory } = useEditorStore.getState();
      const pathsToReset = paths || multiSelectedPaths;
      if (pathsToReset.length === 0) return;

      pathsToReset.forEach((p) => globalImageCache.delete(p));
      debouncedSetHistory.cancel();

      invoke(Invokes.ResetAdjustmentsForPaths, { paths: pathsToReset })
        .then(() => {
          if (libraryActivePath && pathsToReset.includes(libraryActivePath))
            setLibrary({ libraryActiveAdjustments: { ...INITIAL_ADJUSTMENTS } });
          if (selectedImage && pathsToReset.includes(selectedImage.path)) {
            const aspect =
              selectedImage.width && selectedImage.height ? selectedImage.width / selectedImage.height : null;
            const resetData = { ...INITIAL_ADJUSTMENTS, aspectRatio: aspect, aiPatches: [] };
            resetHistory(resetData);
            setEditor({ adjustments: resetData });
          }
        })
        .catch((err) => toast.error(`Failed to reset adjustments: ${err}`));
    },
    [setEditor],
  );

  const handleCopyAdjustments = useCallback(async (pathOrEvent?: string | any) => {
    const pathOverride = typeof pathOrEvent === 'string' ? pathOrEvent : undefined;
    const { selectedImage, adjustments } = useEditorStore.getState();
    const { libraryActivePath, multiSelectedPaths } = useLibraryStore.getState();
    let sourceAdjustments: any = null;

    if (selectedImage) {
      sourceAdjustments = adjustments;
      copiedFromPath = selectedImage.path;
    } else {
      const pathToCopyFrom = pathOverride || libraryActivePath || multiSelectedPaths[0];
      copiedFromPath = pathToCopyFrom || null;
      if (pathToCopyFrom) {
        try {
          const meta: any = await invoke(Invokes.LoadMetadata, { path: pathToCopyFrom });
          if (meta?.adjustments && !meta.adjustments.is_null) {
            sourceAdjustments = normalizeLoadedAdjustments(meta.adjustments);
          } else {
            sourceAdjustments = INITIAL_ADJUSTMENTS;
          }
        } catch (err) {
          toast.error(`Failed to load metadata for copying: ${err}`);
          return;
        }
      }
    }

    if (!sourceAdjustments) return;

    const adjustmentsToCopy: any = {};

    for (const key of COPYABLE_ADJUSTMENT_KEYS) {
      if (Object.prototype.hasOwnProperty.call(sourceAdjustments, key)) {
        adjustmentsToCopy[key] = structuredClone(sourceAdjustments[key]);
      }
    }
    useEditorStore.getState().setEditor({ copiedAdjustments: adjustmentsToCopy });
    useProcessStore.getState().setProcess({ isCopied: true });
  }, []);

  const handlePasteAdjustments = useCallback(
    (paths?: string[]) => {
      const { copiedAdjustments, selectedImage, adjustments } = useEditorStore.getState();
      const { multiSelectedPaths } = useLibraryStore.getState();
      const { appSettings } = useSettingsStore.getState();
      const { setProcess } = useProcessStore.getState();

      if (!copiedAdjustments || !appSettings?.copyPasteSettings) return;

      const { mode, includedAdjustments } = appSettings.copyPasteSettings;
      let adjustmentsToApply: Partial<Adjustments> = {};

      for (const key of includedAdjustments) {
        // Persisted copy settings may predate the photo-owned field exclusion.
        if (!COPYABLE_ADJUSTMENT_KEYS.includes(key)) continue;
        // v3's settings are pasted part by part, below.
        if (key === 'v3') continue;
        if (Object.prototype.hasOwnProperty.call(copiedAdjustments, key)) {
          const value = copiedAdjustments[key as keyof Adjustments];
          if (mode === PasteMode.Merge) {
            const defaultValue = INITIAL_ADJUSTMENTS[key as keyof Adjustments];
            if (JSON.stringify(value) !== JSON.stringify(defaultValue))
              adjustmentsToApply[key as keyof Adjustments] = value;
          } else {
            adjustmentsToApply[key as keyof Adjustments] = value;
          }
        }
      }

      // How a LUT is read goes with a LUT, and never without one.
      delete adjustmentsToApply.lutInputSpace;
      delete adjustmentsToApply.lutSimExposure;
      adjustmentsToApply = withLutReading(adjustmentsToApply, copiedAdjustments);

      // The new engine's settings that the chosen groups cover (Warmth with
      // White balance, its sharpening with Sharpness…), merged into each
      // photo's own: the backend merges them the same way.
      const v3 = v3ForPaste(copiedAdjustments.v3, includedAdjustments, mode === PasteMode.Merge);
      if (v3) (adjustmentsToApply as Record<string, unknown>).v3 = v3;

      if (includedAdjustments.includes(LensAdjustment.LensMaker)) {
        if (!adjustmentsToApply.lensMaker) {
          adjustmentsToApply.lensDistortionParams = null;
        }
      }

      if (Object.keys(adjustmentsToApply).length === 0) {
        setProcess({ isPasted: true });
        return;
      }

      const pathsToUpdate =
        paths || (multiSelectedPaths.length > 0 ? multiSelectedPaths : selectedImage ? [selectedImage.path] : []);
      if (pathsToUpdate.length === 0) return;

      pathsToUpdate.forEach((p) => globalImageCache.delete(p));

      // A crop and masks from another photo are fitted to this one's frame
      // by the backend: the open photo takes them from what it saved.
      const realPath = (p: string | null) => p?.split('?vc=')[0] ?? null;
      const fitted =
        selectedImage && realPath(selectedImage.path) !== realPath(copiedFromPath)
          ? (['crop', 'masks'] as const).filter((k) => k in adjustmentsToApply)
          : [];
      const isOpen = () => useEditorStore.getState().selectedImage?.path === selectedImage?.path;
      let moved = Promise.resolve();
      if (selectedImage && pathsToUpdate.includes(selectedImage.path)) {
        const appliedHere: Partial<Adjustments> = { ...adjustmentsToApply };
        fitted.forEach((k) => delete appliedHere[k]);
        const rest = () =>
          setAdjustments((prev) => {
            const next = {
              ...prev,
              ...appliedHere,
              ...(v3 ? { v3: mergePastedV3(prev.v3, v3) } : {}),
            };
            // A pasted turn takes this photo's own crop along.
            return !('crop' in adjustmentsToApply) && isTurned(prev, next)
              ? carryCrop(prev, next, selectedImage)
              : next;
          });
        // This photo's own masks stay on their subjects through a pasted
        // Transform or lens correction.
        const warp = warpOf(appliedHere);
        if ('masks' in appliedHere || !Object.keys(warp).length) rest();
        else
          moved = applyWarp(warp).then(() => {
            if (isOpen()) rest();
          });
      }

      const pasteFailed = (err: unknown) => toast.error(`Failed to paste adjustments: ${err}`);
      const others = pathsToUpdate.filter((path) => path !== selectedImage?.path);
      if (others.length > 0) applyToPhotos(others, adjustmentsToApply, copiedFromPath).catch(pasteFailed);
      if (!selectedImage || others.length === pathsToUpdate.length) {
        setProcess({ isPasted: true });
        return;
      }

      layOnOpenPhoto(selectedImage.path, adjustmentsToApply, copiedFromPath)
        .then(async () => {
          const meta: any = await invoke(Invokes.LoadMetadata, { path: selectedImage.path });
          await moved;
          if (!meta?.adjustments || !isOpen()) return;
          // The lens's own numbers are looked up as the paste is saved, and
          // it is they that move the picture, and this photo's masks with it.
          const { lensMaker, lensModel, lensDistortionParams } = meta.adjustments;
          await applyWarp({ lensMaker, lensModel, lensDistortionParams });
          if (fitted.length && isOpen())
            setAdjustments((prev: any) => ({
              ...prev,
              ...Object.fromEntries(fitted.map((k) => [k, meta.adjustments[k] ?? INITIAL_ADJUSTMENTS[k]])),
            }));
        })
        .catch(pasteFailed);

      setProcess({ isPasted: true });
    },
    [setAdjustments],
  );

  const handleZoomChange = useCallback((zoomValue: number, fitToWindow: boolean = false) => {
    const { originalSize, baseRenderSize, adjustments } = useEditorStore.getState();
    const dpr = typeof window !== 'undefined' ? window.devicePixelRatio || 1 : 1;
    let targetZoomPercent: number;

    const orientationSteps = adjustments.orientationSteps || 0;
    const isSwapped = orientationSteps === 1 || orientationSteps === 3;
    const effectiveOriginalWidth = isSwapped ? originalSize.height : originalSize.width;
    const effectiveOriginalHeight = isSwapped ? originalSize.width : originalSize.height;

    if (fitToWindow) {
      if (
        effectiveOriginalWidth > 0 &&
        effectiveOriginalHeight > 0 &&
        baseRenderSize.width > 0 &&
        baseRenderSize.height > 0
      ) {
        const originalAspect = effectiveOriginalWidth / effectiveOriginalHeight;
        const baseAspect = baseRenderSize.width / baseRenderSize.height;
        targetZoomPercent =
          originalAspect > baseAspect
            ? baseRenderSize.width / effectiveOriginalWidth
            : baseRenderSize.height / effectiveOriginalHeight;
      } else {
        targetZoomPercent = 1.0;
      }
    } else {
      targetZoomPercent = zoomValue / dpr;
    }

    targetZoomPercent = Math.max(0.1 / dpr, Math.min(2.0, targetZoomPercent));

    let transformZoom = 1.0;
    if (
      effectiveOriginalWidth > 0 &&
      effectiveOriginalHeight > 0 &&
      baseRenderSize.width > 0 &&
      baseRenderSize.height > 0
    ) {
      const originalAspect = effectiveOriginalWidth / effectiveOriginalHeight;
      const baseAspect = baseRenderSize.width / baseRenderSize.height;
      if (originalAspect > baseAspect) {
        transformZoom = (targetZoomPercent * effectiveOriginalWidth) / baseRenderSize.width;
      } else {
        transformZoom = (targetZoomPercent * effectiveOriginalHeight) / baseRenderSize.height;
      }
    }
    useEditorStore.getState().setEditor({ zoom: transformZoom });
  }, []);

  return {
    setAdjustments,
    handleRotate,
    applyWarp,
    handleAutoAdjustments,
    handleLutSelect,
    setLutPreviewOverride,
    handleResetAdjustments,
    handleCopyAdjustments,
    handlePasteAdjustments,
    handleZoomChange,
  };
}
