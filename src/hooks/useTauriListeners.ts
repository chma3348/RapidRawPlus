import { useEffect, useRef } from 'react';
import { offerAdobeImport } from '../components/modals/AdobeImportModal';
import { listen } from '@tauri-apps/api/event';
import { toast } from 'react-toastify';
import { Status } from '../components/ui/ExportImportProperties';
import { useProcessStore } from '../store/useProcessStore';
import { useEditorStore } from '../store/useEditorStore';
import { useUIStore } from '../store/useUIStore';
import { useLibraryStore } from '../store/useLibraryStore';

interface TauriListenerProps {
  refreshAllFolderTrees: () => void;
  handleSelectSubfolder: (path: string, isNewRoot?: boolean, preloadedImages?: any[], expandParents?: boolean) => void;
  refreshImageList: () => void;
  markGenerated: (path: string) => void;
  clearThumbnailQueue: () => void;
}

export function useTauriListeners({
  refreshAllFolderTrees,
  handleSelectSubfolder,
  refreshImageList,
  markGenerated,
  clearThumbnailQueue,
}: TauriListenerProps) {
  const refs = useRef({
    refreshAllFolderTrees,
    handleSelectSubfolder,
    refreshImageList,
    markGenerated,
    clearThumbnailQueue,
  });

  useEffect(() => {
    refs.current = {
      refreshAllFolderTrees,
      handleSelectSubfolder,
      refreshImageList,
      markGenerated,
      clearThumbnailQueue,
    };
  });

  const thumbnailBuffer = useRef<Record<string, string>>({});
  const editStatusBuffer = useRef<Record<string, boolean>>({});
  const flushHandle = useRef<number | null>(null);

  useEffect(() => {
    let isEffectActive = true;

    // Only what actually changed is applied: the library re-sorts and the
    // grid rebuilds its rows whenever the photo list changes, and a folder's
    // thumbnails arrive a frame's worth at a time. A thumbnail's rating is
    // not taken at all: it was read before a render that can take seconds,
    // and a rating given meanwhile must stay.
    const flushThumbnailBatch = () => {
      flushHandle.current = null;
      if (!isEffectActive) return;

      const pendingThumbs = thumbnailBuffer.current;
      const pendingEdits = editStatusBuffer.current;

      thumbnailBuffer.current = {};
      editStatusBuffer.current = {};

      const current = useProcessStore.getState().thumbnails;
      const newThumbs = Object.keys(pendingThumbs).filter((path) => current[path] !== pendingThumbs[path]);
      if (newThumbs.length > 0) {
        useProcessStore.getState().setProcess((state) => ({
          thumbnails: { ...state.thumbnails, ...pendingThumbs },
        }));
      }

      const { imageList } = useLibraryStore.getState();
      const changesEditStatus = imageList.some(
        (img) => pendingEdits[img.path] !== undefined && pendingEdits[img.path] !== img.is_edited,
      );
      if (changesEditStatus) {
        useLibraryStore.getState().setLibrary((state) => ({
          imageList: state.imageList.map((img) =>
            pendingEdits[img.path] !== undefined && pendingEdits[img.path] !== img.is_edited
              ? { ...img, is_edited: pendingEdits[img.path] }
              : img,
          ),
        }));
      }
    };

    const scheduleFlush = () => {
      if (flushHandle.current !== null) return;
      flushHandle.current = requestAnimationFrame(flushThumbnailBatch);
    };

    const listeners = [
      // Fill pre-flight: the backend measures whether a region can work
      // before spending minutes on it, so the advice arrives up front.
      listen('fill-warning', (event: any) => {
        if (typeof event.payload === 'string' && event.payload.length > 0) {
          toast.warn(event.payload, { autoClose: 12000 });
        }
      }),
      // Every slider tick fails alike: one message, not one a tick.
      listen('preview-failed', (event: any) => {
        if (isEffectActive) toast.error(String(event.payload), { toastId: 'preview-failed' });
      }),
      listen('preview-update-uncropped', (event: any) => {
        if (isEffectActive) useEditorStore.getState().setEditor({ uncroppedAdjustedPreviewUrl: event.payload });
      }),
      listen('histogram-update', (event: any) => {
        if (isEffectActive && event.payload.path === useEditorStore.getState().selectedImage?.path) {
          useEditorStore.getState().setEditor({ histogram: event.payload.data });
        }
      }),
      listen('open-with-file', (event: any) => {
        if (isEffectActive) useProcessStore.getState().setProcess({ initialFileToOpen: event.payload as string });
      }),
      listen('waveform-update', (event: any) => {
        if (isEffectActive && event.payload.path === useEditorStore.getState().selectedImage?.path) {
          useEditorStore.getState().setEditor({ waveform: event.payload.data });
        }
      }),
      listen('thumbnail-progress', (event: any) => {
        if (isEffectActive)
          useProcessStore
            .getState()
            .setProcess({ thumbnailProgress: { current: event.payload.current, total: event.payload.total } });
      }),
      listen('thumbnail-generation-complete', () => {
        if (isEffectActive) useProcessStore.getState().setProcess({ thumbnailProgress: { current: 0, total: 0 } });
      }),
      listen('thumbnail-generated', (event: any) => {
        if (!isEffectActive) return;
        const { path, data, is_edited } = event.payload;

        if (data) {
          thumbnailBuffer.current[path] = data;
          refs.current.markGenerated(path);
        }
        if (is_edited !== undefined) {
          editStatusBuffer.current[path] = is_edited;
        }
        if (data || is_edited !== undefined) {
          scheduleFlush();
        }
      }),
      // "Clear cache": the thumbnails shown are dropped, and the grid asks
      // for them again (made anew).
      listen('thumbnail-cache-cleared', () => {
        if (!isEffectActive) return;
        thumbnailBuffer.current = {};
        refs.current.clearThumbnailQueue();
        useProcessStore.getState().setProcess({ thumbnails: {} });
        useLibraryStore.getState().setLibrary((state) => ({ imageList: [...state.imageList] }));
      }),
      listen('ai-model-download-start', (event: any) => {
        if (isEffectActive) useProcessStore.getState().setProcess({ aiModelDownloadStatus: event.payload });
      }),
      listen('ai-model-download-finish', () => {
        if (isEffectActive) useProcessStore.getState().setProcess({ aiModelDownloadStatus: null });
      }),
      listen('indexing-started', () => {
        if (isEffectActive)
          useProcessStore.getState().setProcess({ isIndexing: true, indexingProgress: { current: 0, total: 0 } });
      }),
      listen('indexing-progress', (event: any) => {
        if (isEffectActive) useProcessStore.getState().setProcess({ indexingProgress: event.payload });
      }),
      listen('indexing-finished', () => {
        if (isEffectActive) {
          useProcessStore.getState().setProcess({ isIndexing: false, indexingProgress: { current: 0, total: 0 } });
          const currentPath = useLibraryStore.getState().currentFolderPath;
          if (currentPath) {
            refs.current.refreshImageList();
          }
        }
      }),
      listen('batch-export-progress', (event: any) => {
        if (isEffectActive) useProcessStore.getState().setExportState({ progress: event.payload });
      }),
      listen('export-complete', () => {
        if (isEffectActive) useProcessStore.getState().setExportState({ status: Status.Success });
      }),
      listen('export-error', (event: any) => {
        if (isEffectActive)
          useProcessStore.getState().setExportState({
            status: Status.Error,
            errorMessage: typeof event.payload === 'string' ? event.payload : 'Unknown error',
          });
      }),
      listen('export-cancelled', () => {
        if (isEffectActive) useProcessStore.getState().setExportState({ status: Status.Cancelled });
      }),
      listen('import-start', (event: any) => {
        if (isEffectActive)
          useProcessStore.getState().setImportState({
            errorMessage: '',
            path: '',
            progress: { current: 0, total: event.payload.total },
            status: Status.Importing,
          });
      }),
      listen('import-progress', (event: any) => {
        if (isEffectActive)
          useProcessStore.getState().setImportState({
            path: event.payload.path,
            progress: { current: event.payload.current, total: event.payload.total },
          });
      }),
      listen('import-complete', (event: any) => {
        if (isEffectActive) {
          useProcessStore.getState().setImportState({ status: Status.Success });
          const summary = event.payload as {
            imported: number;
            skipped: number;
            failed: string[];
            paths?: string[];
          } | null;
          // Photos brought in with Lightroom edits beside them: offer to bring those over too.
          if (summary?.paths?.length) void offerAdobeImport({ paths: summary.paths });
          if (summary && (summary.skipped > 0 || summary.failed.length > 0)) {
            const parts = [`Imported ${summary.imported}`];
            if (summary.skipped > 0) parts.push(`skipped ${summary.skipped} already imported`);
            if (summary.failed.length > 0) parts.push(`${summary.failed.length} failed`);
            const detail = summary.failed.slice(0, 3).join('\n');
            (summary.failed.length > 0 ? toast.warn : toast.info)(`${parts.join(', ')}${detail ? `\n${detail}` : ''}`);
          }
          refs.current.refreshAllFolderTrees();
          const currentPath = useLibraryStore.getState().currentFolderPath;
          if (currentPath) {
            refs.current.handleSelectSubfolder(currentPath, false);
          }
        }
      }),
      listen('import-error', (event: any) => {
        if (isEffectActive)
          useProcessStore.getState().setImportState({
            status: Status.Error,
            errorMessage: typeof event.payload === 'string' ? event.payload : 'Unknown error',
          });
      }),
      listen('denoise-progress', (event: any) => {
        if (isEffectActive)
          useUIStore.getState().setUI((state) => ({
            denoiseModalState: { ...state.denoiseModalState, progressMessage: event.payload as string },
          }));
      }),
      listen('denoise-complete', (event: any) => {
        if (isEffectActive) {
          const payload = event.payload;
          const isObject = typeof payload === 'object' && payload !== null;
          useUIStore.getState().setUI((state) => ({
            denoiseModalState: {
              ...state.denoiseModalState,
              isProcessing: false,
              previewBase64: isObject ? payload.denoised : payload,
              originalBase64: isObject ? payload.original : null,
              progressMessage: null,
            },
          }));
        }
      }),
      listen('denoise-error', (event: any) => {
        if (isEffectActive) {
          useUIStore.getState().setUI((state) => ({
            denoiseModalState: {
              ...state.denoiseModalState,
              isProcessing: false,
              error: String(event.payload),
              progressMessage: null,
            },
          }));
        }
      }),
      listen('enhance-progress', (event: any) => {
        if (isEffectActive)
          useUIStore.getState().setUI((state) => ({
            enhanceModalState: { ...state.enhanceModalState, progressMessage: event.payload as string },
          }));
      }),
      listen('enhance-complete', (event: any) => {
        if (isEffectActive) {
          const payload = event.payload;
          useUIStore.getState().setUI((state) => ({
            enhanceModalState: {
              ...state.enhanceModalState,
              isProcessing: false,
              previewBase64: payload?.enhanced ?? null,
              originalBase64: payload?.original ?? null,
              resultDims: payload?.width && payload?.height ? { width: payload.width, height: payload.height } : null,
              progressMessage: null,
              // Finished while dismissed → light up the background pill.
              hasUnseenResult: !state.enhanceModalState.isOpen,
            },
          }));
        }
      }),
      listen('enhance-error', (event: any) => {
        if (isEffectActive) {
          useUIStore.getState().setUI((state) => ({
            enhanceModalState: {
              ...state.enhanceModalState,
              isProcessing: false,
              error: String(event.payload),
              progressMessage: null,
            },
          }));
        }
      }),
      listen('expand-progress', (event: any) => {
        if (isEffectActive)
          useUIStore.getState().setUI((state) => ({
            expandModalState: { ...state.expandModalState, progressMessage: event.payload as string },
          }));
      }),
      listen('expand-complete', (event: any) => {
        if (isEffectActive) {
          useUIStore.getState().setUI((state) => ({
            expandModalState: {
              ...state.expandModalState,
              isProcessing: false,
              variants: event.payload?.variants ?? [],
              progressMessage: null,
            },
          }));
        }
      }),
      listen('expand-error', (event: any) => {
        if (isEffectActive) {
          useUIStore.getState().setUI((state) => ({
            expandModalState: {
              ...state.expandModalState,
              isProcessing: false,
              error: String(event.payload),
              progressMessage: null,
            },
          }));
        }
      }),
      listen('wgpu-frame-ready', (event: any) => {
        if (isEffectActive && event.payload?.path === useEditorStore.getState().selectedImage?.path) {
          useEditorStore.getState().setEditor({ hasRenderedFirstFrame: true });
        }
      }),
      listen('panorama-progress', (event: any) => {
        if (isEffectActive) {
          useUIStore.getState().setUI((state) => {
            if (state.panoramaModalState.finalImageBase64 || state.panoramaModalState.error) return state;
            return { panoramaModalState: { ...state.panoramaModalState, progressMessage: event.payload } };
          });
        }
      }),
      listen('panorama-complete', (event: any) => {
        if (isEffectActive) {
          useUIStore.getState().setUI((state) => ({
            panoramaModalState: {
              ...state.panoramaModalState,
              error: null,
              finalImageBase64: event.payload.base64,
              isProcessing: false,
              progressMessage: null,
            },
          }));
        }
      }),
      listen('panorama-error', (event: any) => {
        if (isEffectActive) {
          useUIStore.getState().setUI((state) => ({
            panoramaModalState: {
              ...state.panoramaModalState,
              error: String(event.payload),
              finalImageBase64: null,
              isProcessing: false,
              progressMessage: null,
            },
          }));
        }
      }),
      listen('hdr-progress', (event: any) => {
        if (isEffectActive) {
          useUIStore.getState().setUI((state) => ({
            hdrModalState: {
              ...state.hdrModalState,
              error: null,
              finalImageBase64: null,
              isOpen: true,
              progressMessage: event.payload,
            },
          }));
        }
      }),
      listen('hdr-complete', (event: any) => {
        if (isEffectActive) {
          useUIStore.getState().setUI((state) => ({
            hdrModalState: {
              ...state.hdrModalState,
              error: null,
              finalImageBase64: event.payload.base64,
              isProcessing: false,
              progressMessage: 'Hdr Ready',
            },
          }));
        }
      }),
      listen('hdr-error', (event: any) => {
        if (isEffectActive) {
          useUIStore.getState().setUI((state) => ({
            hdrModalState: {
              ...state.hdrModalState,
              error: String(event.payload),
              finalImageBase64: null,
              isProcessing: false,
              progressMessage: 'An error occurred.',
            },
          }));
        }
      }),
      listen('culling-start', (event: any) => {
        if (isEffectActive) {
          useUIStore.getState().setUI((state) => ({
            cullingModalState: {
              ...state.cullingModalState,
              isOpen: true,
              progress: { current: 0, total: event.payload, stage: 'Initializing...' },
              suggestions: null,
              error: null,
            },
          }));
        }
      }),
      listen('culling-progress', (event: any) => {
        if (isEffectActive) {
          useUIStore
            .getState()
            .setUI((state) => ({ cullingModalState: { ...state.cullingModalState, progress: event.payload } }));
        }
      }),
      listen('culling-complete', (event: any) => {
        if (isEffectActive) {
          useUIStore.getState().setUI((state) => ({
            cullingModalState: { ...state.cullingModalState, progress: null, suggestions: event.payload },
          }));
        }
      }),
      listen('culling-error', (event: any) => {
        if (isEffectActive) {
          useUIStore.getState().setUI((state) => ({
            cullingModalState: { ...state.cullingModalState, progress: null, error: String(event.payload) },
          }));
        }
      }),
    ];

    return () => {
      isEffectActive = false;
      if (flushHandle.current !== null) {
        cancelAnimationFrame(flushHandle.current);
        flushHandle.current = null;
      }
      thumbnailBuffer.current = {};
      editStatusBuffer.current = {};
      listeners.forEach((p) => p.then((unlisten) => unlisten()));
    };
  }, []);
}
