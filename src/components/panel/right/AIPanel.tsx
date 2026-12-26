import { useState, useEffect, useRef, useCallback } from 'react';
import { flushSync } from 'react-dom';
import { invoke } from '@tauri-apps/api/core';
import { listen } from '@tauri-apps/api/event';
import { v4 as uuidv4 } from 'uuid';
import { motion, AnimatePresence } from 'framer-motion';
import { useTranslation } from 'react-i18next';
import {
  DndContext,
  DragOverlay,
  PointerSensor,
  useDraggable,
  useDroppable,
  useSensor,
  useSensors,
  DragEndEvent,
  DragStartEvent,
  pointerWithin,
} from '@dnd-kit/core';
import {
  Circle,
  ClipboardPaste,
  Copy,
  Eye,
  EyeOff,
  FileEdit,
  Loader2,
  Minus,
  Plus,
  PlusSquare,
  RotateCcw,
  Trash2,
  Wand2,
  Send,
  Sparkles,
  FolderOpen,
  SquaresIntersect,
  Stamp,
  Bandage,
  Eraser,
  Brush,
  ChevronRight,
  Shapes,
  Sun,
  type LucideIcon,
} from 'lucide-react';

import CollapsibleSection from '../../ui/CollapsibleSection';
import { useHealSelection, type HealOverlayMode } from '../../../store/useHealSelection';
import ReplacementBlendControls from './ReplacementBlendControls';
import Switch from '../../ui/Switch';
import Slider from '../../ui/Slider';
import SubjectSelectionControls from './SubjectSelectionControls';
import ColorSampleControls from './ColorSampleControls';
import Input from '../../ui/Input';
import Button from '../../ui/Button';

import { useContextMenu } from '../../../context/ContextMenuContext';
import {
  Mask,
  MaskType,
  SubMask,
  SubMaskMode,
  ToolType,
  MASK_ICON_MAP,
  AI_PANEL_CREATION_TYPES,
  AI_SUB_MASK_COMPONENT_TYPES,
  formatMaskTypeName,
  getSubMaskName,
  brushFirst,
} from './Masks';
import MaskModeButtons from './MaskModeButtons';
import { Adjustments, AiPatch, AiPatchResultVariant } from '../../../utils/adjustments';
import { Invokes, OPTION_SEPARATOR } from '../../ui/AppProperties';
import { createSubMask } from '../../../utils/maskUtils';
import ModelPicker, { ModelTaskType } from '../../ui/ModelPicker';
import Dropdown from '../../ui/Dropdown';
import Text from '../../ui/Text';
import { TEXT_COLOR_KEYS, TextColors, TextVariants, TextWeights } from '../../../types/typography';
import { useUser, useAuth } from '@clerk/react';
import { useSettingsStore } from '../../../store/useSettingsStore';
import { useEditorStore } from '../../../store/useEditorStore';
import { useProcessStore } from '../../../store/useProcessStore';
import { useUIStore } from '../../../store/useUIStore';
import { useEditorActions } from '../../../hooks/useEditorActions';
import {
  fillSelectionOf,
  isSelectionPending,
  selectionSignature,
  useAiMasking,
  usePendingAiSelections,
} from '../../../hooks/useAiMasking';
import { useEditorRequests } from '../../../store/useEditorRequests';

interface DragData {
  type: 'Container' | 'SubMask' | 'Creation';
  item?: AiPatch | SubMask;
  maskType?: Mask;
  parentId?: string;
}

const PLACEHOLDER_PATCH: AiPatch = {
  id: 'placeholder',
  invert: false,
  isLoading: false,
  name: '',
  prompt: '',
  subMasks: [],
  visible: true,
  patchData: null,
};

/**
 * The retouching tools, as Lightroom's Remove panel lays them out: Remove
 * fills a selection (generatively or with the fast fill), Heal and Clone
 * borrow detail from elsewhere in the photo (blended, or copied as is),
 * and Enhance sharpens, deblurs or restores an area.
 */
export type RetouchTool = 'remove' | 'heal' | 'clone' | 'enhance';

const RETOUCH_TOOLS: Array<{ id: RetouchTool; icon: LucideIcon; label: string; hint: string }> = [
  { id: 'remove', icon: Eraser, label: 'Remove', hint: 'Paint over something to fill it in' },
  { id: 'heal', icon: Bandage, label: 'Heal', hint: 'Borrow detail from nearby, blended into its surroundings' },
  { id: 'clone', icon: Stamp, label: 'Clone', hint: 'Copy detail from nearby exactly as it is' },
  { id: 'enhance', icon: Sparkles, label: 'Enhance', hint: 'Sharpen, deblur or restore an area' },
];

const readFlag = (key: string, fallback: boolean) => {
  try {
    const stored = localStorage.getItem(key);
    return stored === null ? fallback : stored === '1';
  } catch {
    return fallback;
  }
};
const writeFlag = (key: string, value: boolean) => {
  try {
    localStorage.setItem(key, value ? '1' : '0');
  } catch {
    // Remembered for this session only.
  }
};

/** What to do next with a tool picked and nothing painted yet. */
const TOOL_START: Record<RetouchTool, string> = {
  remove:
    'Paint over what you want gone, then press the button that appears. With Detect objects on, paint roughly over an object to select it.',
  heal: 'Paint over a blemish: it is repaired straight away from a matching area nearby. Each stroke is its own spot.',
  clone: 'Paint over something to cover it with an exact copy from nearby. Each stroke is its own spot.',
  enhance: 'Paint over an area, then choose how to enhance it.',
};

/** The name Spot Enhance gave its results before retouches were typed. */
const LEGACY_ENHANCE_NAME = /^Spot (deblur|restore|upscale)$/;

/**
 * Which tool a retouch was made with; a sky replacement belongs to none.
 * Decided by its type, never by its name alone: a fill is renamed to its
 * prompt, and "Spotted dog" made a Remove into an Enhance.
 */
const toolOf = (patch: AiPatch | undefined): RetouchTool | null => {
  if (!patch || patch.patchType === 'sky') return null;
  if (patch.patchType === 'heal') return 'heal';
  if (patch.patchType === 'clone') return 'clone';
  if (patch.patchType === 'enhance') return 'enhance';
  // Older Enhance results carry only their name. A name taken from the
  // prompt equals the prompt, so a prompt can't pass for one.
  const name = String(patch.name || '');
  if (!patch.patchType && LEGACY_ENHANCE_NAME.test(name) && name !== (patch.prompt || '').trim()) return 'enhance';
  return 'remove';
};

/**
 * Other ways to choose what Remove or Enhance works on, beyond painting it:
 * Lightroom's Distraction Removal rows, holding the selection tools.
 */
const SELECTION_GROUPS: Array<{ id: string; title: string; icon: LucideIcon; types: Mask[] }> = [
  {
    id: 'objects',
    title: 'Objects and people',
    icon: Shapes,
    types: [Mask.QuickEraser, Mask.AiSubject, Mask.AiPaint, Mask.AiForeground],
  },
  { id: 'areas', title: 'Areas', icon: Brush, types: [Mask.Brush, Mask.Linear, Mask.Radial, Mask.Color] },
  { id: 'highlights', title: 'Blown highlights', icon: Sun, types: [Mask.Clipped] },
];

function RetouchTools({
  active,
  disabled,
  onPick,
}: {
  active: RetouchTool | null;
  disabled: boolean;
  onPick: (tool: RetouchTool) => void;
}) {
  const { t } = useTranslation();
  return (
    <div className="flex items-center gap-2" onClick={(e) => e.stopPropagation()}>
      {RETOUCH_TOOLS.map((tool, i) => (
        <div key={tool.id} className="flex items-center gap-2">
          {/* Enhance is apart from the three that remove, as Lightroom
              sets Red Eye apart. */}
          {i === 3 && <div className="h-8 w-px bg-surface" />}
          <button
            type="button"
            disabled={disabled}
            onClick={() => onPick(tool.id)}
            aria-pressed={active === tool.id}
            className={`flex h-11 w-11 items-center justify-center rounded-lg transition-colors disabled:opacity-50 ${
              active === tool.id
                ? 'bg-card-active text-text-primary ring-1 ring-accent'
                : 'text-text-secondary hover:bg-surface hover:text-text-primary'
            }`}
            data-tooltip={`${t(`editor.ai.tools.${tool.id}`, { defaultValue: tool.label })}: ${t(
              `editor.ai.tools.${tool.id}Hint`,
              { defaultValue: tool.hint },
            )}`}
          >
            <tool.icon size={22} />
          </button>
        </div>
      ))}
    </div>
  );
}

/** A row that opens to show more, like Lightroom's Distraction Removal rows. */
function DisclosureRow({
  icon: Icon,
  title,
  open,
  onToggle,
  action,
  children,
}: {
  icon: LucideIcon;
  title: string;
  open: boolean;
  onToggle: () => void;
  action?: React.ReactNode;
  children: React.ReactNode;
}) {
  return (
    <div className="rounded-lg bg-bg-tertiary" onClick={(e) => e.stopPropagation()}>
      <div
        role="button"
        tabIndex={0}
        onClick={onToggle}
        onKeyDown={(e) => {
          if (e.key === 'Enter' || e.key === ' ') {
            e.preventDefault();
            onToggle();
          }
        }}
        className="flex w-full cursor-pointer items-center gap-3 rounded-lg px-2 py-2 text-left hover:bg-surface"
      >
        <span className="flex h-7 w-7 items-center justify-center rounded-md bg-surface text-text-secondary">
          <Icon size={16} />
        </span>
        <Text as="span" weight={TextWeights.medium} className="flex-1 truncate">
          {title}
        </Text>
        {action}
        <ChevronRight size={16} className={`text-text-secondary transition-transform ${open ? 'rotate-90' : ''}`} />
      </div>
      {open && children}
    </div>
  );
}

const SUB_MASK_CONFIG: any = {
  [Mask.Radial]: {
    parameters: [{ key: 'feather', min: 0, max: 100, step: 1, multiplier: 100, defaultValue: 50 }],
  },
  [Mask.Brush]: { showBrushTools: true },
  [Mask.Linear]: { parameters: [] },
  [Mask.AiSubject]: {
    parameters: [
      { key: 'grow', min: -100, max: 100, step: 1, defaultValue: 50 },
      { key: 'feather', min: 0, max: 100, step: 1, defaultValue: 25 },
    ],
  },
  [Mask.Color]: {
    parameters: [
      { key: 'tolerance', min: 1, max: 100, step: 1, defaultValue: 20 },
      { key: 'solidify', min: 0, max: 100, step: 1, defaultValue: 40 },
      { key: 'clean', min: 0, max: 100, step: 1, defaultValue: 15 },
      { key: 'grow', min: -100, max: 100, step: 1, defaultValue: 10 },
      { key: 'feather', min: 0, max: 100, step: 1, defaultValue: 25 },
    ],
  },
  [Mask.Clipped]: {
    // Refine brush: paint adds to the clipped selection, eraser removes.
    showBrushTools: true,
    parameters: [
      { key: 'whiteThreshold', min: 50, max: 100, step: 1, defaultValue: 98 },
      { key: 'blackThreshold', min: 0, max: 50, step: 1, defaultValue: 2 },
      { key: 'solidify', min: 0, max: 100, step: 1, defaultValue: 40 },
      { key: 'clean', min: 0, max: 100, step: 1, defaultValue: 12 },
      { key: 'grow', min: -100, max: 100, step: 1, defaultValue: 0 },
      { key: 'feather', min: 0, max: 100, step: 1, defaultValue: 10 },
    ],
  },
  [Mask.AiPaint]: {
    showBrushTools: true,
    parameters: [
      { key: 'grow', min: -100, max: 100, step: 1, defaultValue: 50 },
      { key: 'feather', min: 0, max: 100, step: 1, defaultValue: 25 },
    ],
  },
  [Mask.AiForeground]: {
    parameters: [
      { key: 'grow', min: -100, max: 100, step: 1, defaultValue: 50 },
      { key: 'feather', min: 0, max: 100, step: 1, defaultValue: 25 },
    ],
  },
  [Mask.AiSky]: {
    parameters: [
      { key: 'grow', min: -100, max: 100, step: 1, defaultValue: 0 },
      { key: 'feather', min: 0, max: 100, step: 1, defaultValue: 0 },
    ],
  },
  [Mask.QuickEraser]: {
    parameters: [
      { key: 'grow', min: -100, max: 100, step: 1, defaultValue: 75 },
      { key: 'feather', min: 0, max: 100, step: 1, defaultValue: 75 },
    ],
  },
};

const BrushTools = ({ settings, onSettingsChange }: { settings: any; onSettingsChange: any }) => {
  const { t } = useTranslation();

  return (
    <div>
      <Slider
        defaultValue={100}
        label={t('editor.ai.brush.size')}
        max={200}
        min={1}
        onChange={(e: any) => onSettingsChange((s: any) => ({ ...s, size: Number(e.target.value) }))}
        step={1}
        value={settings.size}
        fillOrigin="min"
      />
      <Slider
        defaultValue={50}
        label={t('editor.ai.brush.feather')}
        max={100}
        min={0}
        onChange={(e: any) => onSettingsChange((s: any) => ({ ...s, feather: Number(e.target.value) }))}
        step={1}
        value={settings.feather}
        fillOrigin="min"
      />
      <div className="grid grid-cols-2 gap-2 pt-2">
        <button
          className={`p-2 rounded-md text-sm font-medium transition-colors flex items-center justify-center gap-2 ${
            settings.tool === ToolType.Brush
              ? 'text-primary bg-surface'
              : 'bg-surface text-text-secondary hover:bg-card-active'
          }`}
          onClick={() => onSettingsChange((s: any) => ({ ...s, tool: ToolType.Brush }))}
        >
          {t('editor.ai.brush.add')}
        </button>
        <button
          className={`p-2 rounded-md text-sm font-medium transition-colors flex items-center justify-center gap-2 ${
            settings.tool === ToolType.Eraser
              ? 'text-primary bg-surface'
              : 'bg-surface text-text-secondary hover:bg-card-active'
          }`}
          onClick={() => onSettingsChange((s: any) => ({ ...s, tool: ToolType.Eraser }))}
        >
          {t('editor.ai.brush.erase')}
        </button>
      </div>
    </div>
  );
};

interface ConnectionStatusProps {
  aiProvider: string;
  isAIConnectorConnected: boolean;
  isSignedIn: boolean;
  isPro: boolean;
  cloudUsage: { requests: number; limit: number; month: string } | null;
}

const ConnectionStatus = ({
  aiProvider,
  isAIConnectorConnected,
  isSignedIn,
  isPro,
  cloudUsage,
}: ConnectionStatusProps) => {
  const { t } = useTranslation();
  const [isHovered, setIsHovered] = useState(false);

  let statusColor = 'bg-green-500';
  let statusText = t('editor.ai.connection.ready');
  let titleText = t('editor.ai.connection.backendLabel');
  let hoverContent: React.ReactNode = null;

  if (aiProvider === 'cloud') {
    titleText = t('editor.ai.connection.cloudLabel');
    if (isSignedIn && isPro) {
      statusColor = 'bg-green-500';
      statusText = t('editor.ai.connection.ready');

      const reqs = cloudUsage?.requests ?? 0;
      const limit = cloudUsage?.limit ?? 500;
      const percent = Math.min(100, (reqs / limit) * 100);

      hoverContent = (
        <div className="w-full mt-1">
          <div className="flex justify-between items-center mb-1.5">
            <Text variant={TextVariants.small}>{t('editor.ai.connection.monthlyUsage')}</Text>
            <Text variant={TextVariants.small}>
              {t('settings.processing.ai.cloud.signedIn.usageStats', { requests: reqs, limit: limit })}
            </Text>
          </div>
          <div className="w-full bg-bg-tertiary rounded-full h-1.5 border border-border-color">
            <div
              className="bg-accent h-1.5 rounded-full transition-all duration-500"
              style={{ width: `${percent}%` }}
            />
          </div>
        </div>
      );
    } else if (isSignedIn && !isPro) {
      statusColor = 'bg-red-500';
      statusText = t('editor.ai.connection.upgradeRequired');
      hoverContent = <Text variant={TextVariants.small}>{t('editor.ai.connection.proRequiredDesc')}</Text>;
    } else {
      statusColor = 'bg-red-500';
      statusText = t('editor.ai.connection.notLoggedIn');
      hoverContent = <Text variant={TextVariants.small}>{t('editor.ai.connection.loginRequiredDesc')}</Text>;
    }
  } else if (aiProvider === 'ai-connector') {
    titleText = t('editor.ai.connection.connectorLabel');
    if (isAIConnectorConnected) {
      statusColor = 'bg-green-500';
      statusText = t('editor.ai.connection.ready');
      hoverContent = <Text variant={TextVariants.small}>{t('editor.ai.connection.connectorConnectedDesc')}</Text>;
    } else {
      statusColor = 'bg-red-500';
      statusText = t('editor.ai.connection.notDetected');
      hoverContent = <Text variant={TextVariants.small}>{t('editor.ai.connection.connectorDisconnectedDesc')}</Text>;
    }
  } else {
    titleText = t('editor.ai.connection.builtinLabel');
    statusColor = 'bg-green-500';
    statusText = t('editor.ai.connection.ready');
    hoverContent = <Text variant={TextVariants.small}>{t('editor.ai.connection.builtinDesc')}</Text>;
  }

  return (
    <div
      className="bg-surface rounded-lg"
      onMouseEnter={() => setIsHovered(true)}
      onMouseLeave={() => setIsHovered(false)}
    >
      <div className={`flex items-center gap-2 px-4 ${hoverContent ? 'pt-2' : 'py-2'}`}>
        <div className={`w-2.5 h-2.5 rounded-full ${statusColor}`} />
        <Text variant={TextVariants.label}>{titleText}</Text>
        <Text
          variant={TextVariants.label}
          weight={TextWeights.bold}
          className={statusColor === 'bg-green-500' ? 'text-green-500' : 'text-red-500'}
        >
          {statusText}
        </Text>
      </div>
      {hoverContent && (
        <div className="px-4 pb-3">
          <motion.div
            animate={{ height: isHovered ? 'auto' : 0, opacity: isHovered ? 1 : 0, marginTop: isHovered ? '2px' : 0 }}
            className="overflow-hidden"
            initial={{ height: 0, opacity: 0, marginTop: 0 }}
            transition={{ duration: 0.2, ease: 'easeInOut' }}
          >
            {hoverContent}
          </motion.div>
        </div>
      )}
    </div>
  );
};

export default function AIPanel() {
  const { t } = useTranslation();
  const activePatchContainerId = useEditorStore((s) => s.activeAiPatchContainerId);
  const activeSubMaskId = useEditorStore((s) => s.activeAiSubMaskId);
  const adjustments = useEditorStore((s) => s.adjustments);
  const brushSettings = useEditorStore((s) => s.brushSettings);
  const isAIConnectorConnected = useEditorStore((s) => s.isAIConnectorConnected);
  const isGeneratingAi = useEditorStore((s) => s.isGeneratingAi);
  const isGeneratingAiMask = useEditorStore((s) => s.isGeneratingAiMask);
  const selectedImage = useEditorStore((s) => s.selectedImage);
  const setEditor = useEditorStore((s) => s.setEditor);

  const aiModelDownloadStatus = useProcessStore((s) => s.aiModelDownloadStatus);
  const setCustomEscapeHandler = useUIStore((s) => s.setCustomEscapeHandler);

  const { setAdjustments } = useEditorActions();
  const {
    handleGenerativeReplace,
    handleReblendReplacement,
    handleAdjustFillArea,
    handleCloneStamp,
    handleSpotEnhance,
    handleRespotEnhance,
    handleDeleteAiPatch,
    handleGenerateAiForegroundMask,
    handleSelectAiPatchVariant,
  } = useAiMasking();
  const appSettings = useSettingsStore((s) => s.appSettings);
  const aiProvider = appSettings?.aiProvider || 'cpu';

  const { user, isSignedIn } = useUser();
  const { getToken } = useAuth();
  const isPro = user?.publicMetadata?.plan === 'pro';
  const [cloudUsage, setCloudUsage] = useState<{ requests: number; limit: number; month: string } | null>(null);

  const isGenerativeAvailable =
    (aiProvider === 'cloud' && !!isSignedIn && !!isPro) || (aiProvider === 'ai-connector' && isAIConnectorConnected);

  useEffect(() => {
    if (aiProvider !== 'cloud' || !isSignedIn || !isPro) return;

    const fetchUsage = async () => {
      try {
        const token = await getToken();
        if (!token) return;

        const res = await fetch('https://getrapidraw.com/api/usage', {
          headers: { Authorization: `Bearer ${token}` },
        });
        if (res.ok) {
          setCloudUsage(await res.json());
        }
      } catch (e) {
        console.error('Failed to fetch cloud usage', e);
      }
    };

    fetchUsage();
  }, [aiProvider, isSignedIn, isPro, getToken]);

  const setBrushSettings = useCallback(
    (updater: any) =>
      setEditor((state) => ({ brushSettings: typeof updater === 'function' ? updater(state.brushSettings) : updater })),
    [setEditor],
  );
  const selectBrushToolForNewMask = useCallback(() => {
    setEditor((state) => ({
      brushSettings: {
        ...(state.brushSettings ?? { size: 50, feather: 50, tool: ToolType.Brush }),
        tool: ToolType.Brush,
      },
    }));
  }, [setEditor]);

  const onSelectPatchContainer = useCallback(
    (id: string | null) => setEditor({ activeAiPatchContainerId: id }),
    [setEditor],
  );
  const onSelectSubMask = useCallback((id: string | null) => setEditor({ activeAiSubMaskId: id }), [setEditor]);
  const onDragStateChange = useCallback(
    (isDragging: boolean) => setEditor({ isSliderDragging: isDragging }),
    [setEditor],
  );

  const [expandedContainers, setExpandedContainers] = useState<Set<string>>(new Set());
  const [activeDragItem, setActiveDragItem] = useState<DragData | null>(null);
  const [renamingId, setRenamingId] = useState<string | null>(null);
  const [tempName, setTempName] = useState('');
  const [pendingAction, setPendingAction] = useState<(() => void) | null>(null);
  // The tool picked last: it stays lit with nothing selected, as
  // Lightroom's does, and says what the next new retouch is.
  const [pickedTool, setPickedTool] = useState<RetouchTool>('remove');
  // Remove with Detect objects: a rough stroke snaps to the object (AI Paint).
  const [detectObjects, setDetectObjects] = useState(() => readFlag('darkroom.retouchDetectObjects', false));
  const [openGroups, setOpenGroups] = useState<Set<string>>(new Set());
  const [listOpen, setListOpen] = useState(() => readFlag('darkroom.retouchListOpen', true));
  useEffect(() => writeFlag('darkroom.retouchDetectObjects', detectObjects), [detectObjects]);
  useEffect(() => writeFlag('darkroom.retouchListOpen', listOpen), [listOpen]);
  const hasPerformedInitialSelection = useRef(false);
  const [analyzingSubMaskId, setAnalyzingSubMaskId] = useState<string | null>(null);
  const [copiedPatch, setCopiedPatch] = useState<AiPatch | null>(null);
  const [copiedSubMask, setCopiedSubMask] = useState<SubMask | null>(null);

  const [collapsibleState, setCollapsibleState] = useState({
    // Replace with… (prompt, model, LoRAs) opens when asked for, as
    // Lightroom's Remove has no prompt; Enhance opens itself for the
    // Enhance tool.
    generative: false,
    spotEnhance: false,
    properties: true,
  });

  const { showContextMenu } = useContextMenu();
  const { setNodeRef: setRootDroppableRef, isOver: isRootOver } = useDroppable({ id: 'ai-list-root' });
  const sensors = useSensors(useSensor(PointerSensor, { activationConstraint: { distance: 5 } }));

  const activeContainer = (adjustments.aiPatches || []).find((p) => p.id === activePatchContainerId);
  const activeSubMaskData = activeContainer?.subMasks.find((sm) => sm.id === activeSubMaskId);
  const isAiMask =
    activeSubMaskData && [Mask.AiSubject, Mask.AiForeground, Mask.AiSky].includes(activeSubMaskData.type);

  useEffect(() => {
    let timer: ReturnType<typeof setTimeout> | null = null;
    if (isGeneratingAiMask && isAiMask) {
      timer = setTimeout(() => {
        setAnalyzingSubMaskId(activeSubMaskId);
      }, 200);
    } else {
      setAnalyzingSubMaskId(null);
    }
    return () => {
      if (timer) clearTimeout(timer);
    };
  }, [isGeneratingAiMask, isAiMask, activeSubMaskId]);

  useEffect(() => {
    if (activePatchContainerId) {
      const patchExists = adjustments.aiPatches?.some((p) => p.id === activePatchContainerId);
      if (!patchExists) {
        onSelectPatchContainer(null);
        onSelectSubMask(null);
      }
    }
  }, [adjustments.aiPatches, activePatchContainerId, onSelectPatchContainer, onSelectSubMask]);

  useEffect(() => {
    if (activePatchContainerId) {
      const shouldAutoExpand = !hasPerformedInitialSelection.current || activeSubMaskId;
      if (shouldAutoExpand) {
        setExpandedContainers((prev) => {
          if (prev.has(activePatchContainerId)) return prev;
          return new Set(prev).add(activePatchContainerId);
        });
      }
      hasPerformedInitialSelection.current = true;
    }
  }, [activePatchContainerId, activeSubMaskId, adjustments.aiPatches, onSelectPatchContainer, onSelectSubMask]);

  useEffect(() => {
    const handler = () => {
      if (renamingId) {
        setRenamingId(null);
        setTempName('');
      } else if (activeSubMaskId) onSelectSubMask(null);
      else if (activePatchContainerId) onSelectPatchContainer(null);
    };
    if (activePatchContainerId || renamingId) setCustomEscapeHandler(() => handler);
    else setCustomEscapeHandler(null);
    return () => setCustomEscapeHandler(null);
  }, [
    activePatchContainerId,
    activeSubMaskId,
    renamingId,
    onSelectPatchContainer,
    onSelectSubMask,
    setCustomEscapeHandler,
  ]);

  const handleDeselect = () => {
    onSelectPatchContainer(null);
    onSelectSubMask(null);
  };

  const handleToggleExpand = (id: string) => {
    setExpandedContainers((prev) => {
      const next = new Set(prev);
      if (next.has(id)) next.delete(id);
      else next.add(id);
      return next;
    });
  };

  const handleResetAllAiEdits = () => {
    if (isGeneratingAi) return;
    handleDeselect();
    setAdjustments((prev: Adjustments) => ({ ...prev, aiPatches: [] }));
  };

  const createMaskLogic = (type: Mask, mode: SubMaskMode = SubMaskMode.Additive) => {
    if (!selectedImage) return createSubMask(type, {} as any, mode);
    const subMask = createSubMask(type, selectedImage, mode);

    const steps = adjustments?.orientationSteps || 0;
    const isRotated = steps === 1 || steps === 3;
    const imgW = isRotated ? selectedImage.height || 1000 : selectedImage.width || 1000;
    const imgH = isRotated ? selectedImage.width || 1000 : selectedImage.height || 1000;

    const config = SUB_MASK_CONFIG[type];
    if (config && config.parameters) {
      config.parameters.forEach((param: any) => {
        if (param.defaultValue !== undefined) {
          subMask.parameters[param.key] = param.defaultValue / (param.multiplier || 1);
        }
      });
    }

    if (type === Mask.Linear && subMask.parameters) {
      subMask.parameters.range = Math.min(imgW, imgH) * 0.1;
    }

    if (type === Mask.Linear || type === Mask.Radial) {
      if (!subMask.parameters) subMask.parameters = {};
      subMask.parameters.isInitialDraw = true;
      subMask.parameters.startX = -10000;
      subMask.parameters.startY = -10000;
      subMask.parameters.endX = -10000;
      subMask.parameters.endY = -10000;
      subMask.parameters.centerX = -10000;
      subMask.parameters.centerY = -10000;
      subMask.parameters.radiusX = 0;
      subMask.parameters.radiusY = 0;
    }
    if (type === Mask.Color) {
      if (!subMask.parameters) subMask.parameters = {} as any;
      Object.assign(subMask.parameters as any, {
        isInitialDraw: true,
        targetX: -10000,
        targetY: -10000,
        tolerance: 20,
        // Fill selections are region-biased by default: washed-out areas
        // should key as solid blobs (reconstruct-grade diffusion), not
        // lace (which routes to texture fill).
        solidify: 40,
        clean: 15,
        feather: 25,
        // Remove and Replace work on a thing in the photo, so a new colour
        // selection here is the Magic Wand: the connected area clicked.
        contiguous: true,
      });
    }
    if (type === Mask.Clipped) {
      if (!subMask.parameters) subMask.parameters = {} as any;
      Object.assign(subMask.parameters as any, {
        whiteThreshold: 98,
        blackThreshold: 2,
        clean: 12,
        grow: 0,
        feather: 10,
        rotation: adjustments?.rotation || 0,
        flipHorizontal: adjustments?.flipHorizontal || false,
        flipVertical: adjustments?.flipVertical || false,
        orientationSteps: adjustments?.orientationSteps || 0,
      });
    }
    return subMask;
  };

  const handleAddAiPatchContainer = (type: Mask, options?: { tool?: RetouchTool }) => {
    const subMask = createMaskLogic(type);

    let name: string;
    if (type === Mask.QuickEraser) {
      const count =
        (adjustments.aiPatches || []).filter((p: AiPatch) =>
          p.subMasks.some((sm: SubMask) => sm.type === Mask.QuickEraser),
        ).length + 1;
      name = t('editor.ai.patches.quickErase', { count });
    } else {
      const count = (adjustments.aiPatches || []).length + 1;
      name = t('editor.ai.patches.aiEdit', { count });
    }

    // Heal and Clone are brush containers that carry a clone offset; an
    // Enhance one is marked so the panel opens its controls. The tool is a
    // parameter, not state: state set in the same click is not visible here.
    const tool = options?.tool;
    const isHeal = (tool === 'heal' || tool === 'clone') && type === Mask.Brush;
    const count = (adjustments.aiPatches || []).length + 1;
    const newContainer: AiPatch = {
      id: uuidv4(),
      invert: false,
      isLoading: false,
      name:
        tool === 'heal'
          ? t('editor.ai.patches.heal', { count })
          : tool === 'clone'
            ? t('editor.ai.patches.clone', { count, defaultValue: 'Clone {{count}}' })
            : tool === 'enhance'
              ? t('editor.ai.patches.enhance', { count, defaultValue: 'Enhance {{count}}' })
              : name,
      patchData: null,
      prompt: '',
      subMasks: [subMask],
      visible: true,
      // A heal patch keeps its own source offset, so the source stays
      // draggable long after the clone was applied.
      ...(isHeal ? { patchType: tool, cloneOffset: { x: 0, y: -220 } } : {}),
      ...(tool === 'enhance' ? { patchType: 'enhance' } : {}),
    } as AiPatch;
    if (tool) setPickedTool(tool);

    setAdjustments((prev: Adjustments) => ({ ...prev, aiPatches: [...(prev.aiPatches || []), newContainer] }));
    onSelectPatchContainer(newContainer.id);
    onSelectSubMask(subMask.id);
    setExpandedContainers((prev) => new Set(prev).add(newContainer.id));
    if (type === Mask.Brush || type === Mask.AiPaint) selectBrushToolForNewMask();

    if (type === Mask.AiForeground) handleGenerateAiForegroundMask(subMask.id);
  };

  // The tool on show: the selected retouch's own, else the one picked last.
  const activeTool: RetouchTool | null = activeContainer ? toolOf(activeContainer) : pickedTool;

  /**
   * Picking a tool, as in Lightroom: paint straight after. Heal and Clone
   * keep every spot in one retouch each (each stroke is its own spot), so
   * picking one again goes back to it; Remove and Enhance start a new one,
   * unless the selected one of that tool has nothing painted yet.
   */
  const handlePickTool = (tool: RetouchTool) => {
    setPickedTool(tool);
    const patches = adjustments.aiPatches || [];
    const isEmpty = (p: AiPatch) =>
      !p.patchData &&
      p.subMasks.every((sm) => {
        const lines = (sm.parameters as { lines?: unknown[] } | undefined)?.lines;
        return !Array.isArray(lines) || lines.length === 0;
      });
    const reuse =
      tool === 'heal' || tool === 'clone'
        ? [...patches].reverse().find((p) => toolOf(p) === tool && p.visible)
        : activeContainer && toolOf(activeContainer) === tool && isEmpty(activeContainer)
          ? activeContainer
          : undefined;
    if (reuse) {
      const brush = reuse.subMasks.find((sm) => SUB_MASK_CONFIG[sm.type]?.showBrushTools) || reuse.subMasks[0];
      onSelectPatchContainer(reuse.id);
      onSelectSubMask(brush?.id ?? null);
      selectBrushToolForNewMask();
      return;
    }
    if (tool === 'remove') {
      handleAddAiPatchContainer(detectObjects ? Mask.AiPaint : Mask.Brush, { tool });
    } else {
      handleAddAiPatchContainer(Mask.Brush, { tool });
    }
  };

  // The lit tool paints from the first press on the photo. It is only then
  // that a retouch is made for it, so that opening the panel changes nothing;
  // made before the press reaches the canvas, which starts the stroke.
  // A finished Remove is done with too, as in Lightroom: painting on starts
  // the next one, and leaves the result as it is. Erasing still changes its
  // own selection, and so does painting in a part just added to it.
  const pickOnPress = useRef<((altKey: boolean) => void) | null>(null);
  const isFinishedRemove =
    !!activeContainer?.patchData && !activeContainer.isLoading && toolOf(activeContainer) === 'remove';
  const isPainted = (sm: SubMask) => ((sm.parameters as { lines?: unknown[] } | undefined)?.lines?.length ?? 0) > 0;
  const isBrushed = (sm: SubMask) => sm.type === Mask.Brush || sm.type === Mask.AiPaint;
  pickOnPress.current = !activePatchContainerId
    ? () => handlePickTool(pickedTool)
    : isFinishedRemove && (!activeSubMaskData || (isBrushed(activeSubMaskData) && isPainted(activeSubMaskData)))
      ? (altKey) => {
          const erases = (brushSettings?.tool === ToolType.Eraser) !== altKey;
          if (!erases) handlePickTool('remove');
          else if (!activeSubMaskData) onSelectSubMask(activeContainer.subMasks.find(isBrushed)?.id ?? null);
        }
      : null;
  useEffect(() => {
    const press = (e: PointerEvent) => {
      const pick = pickOnPress.current;
      const onPhoto = (e.target as Element | null)?.closest?.('.konvajs-content');
      if (pick && onPhoto && e.button === 0 && !e.metaKey && !e.ctrlKey) {
        flushSync(() => pick(e.altKey));
      }
    };
    document.addEventListener('pointerdown', press, true);
    return () => document.removeEventListener('pointerdown', press, true);
  }, []);

  // The healing brush asked for by key (H, as Lightroom).
  const pendingRequest = useEditorRequests((r) => r.request);
  useEffect(() => {
    if (!useEditorRequests.getState().take('heal')) return;
    handlePickTool('heal');
  }, [pendingRequest]);

  const handleAddSubMask = (
    containerId: string,
    type: Mask,
    mode: SubMaskMode = SubMaskMode.Additive,
    insertIndex: number = -1,
  ) => {
    const subMask = createMaskLogic(type, mode);
    setAdjustments((prev: Adjustments) => ({
      ...prev,
      aiPatches: prev.aiPatches?.map((c: AiPatch) => {
        if (c.id === containerId) {
          const newSubMasks = [...c.subMasks];
          if (insertIndex >= 0) newSubMasks.splice(insertIndex, 0, subMask);
          else newSubMasks.push(subMask);
          return { ...c, subMasks: newSubMasks };
        }
        return c;
      }),
    }));
    onSelectPatchContainer(containerId);
    onSelectSubMask(subMask.id);
    setExpandedContainers((prev) => new Set(prev).add(containerId));
    if (type === Mask.Brush || type === Mask.AiPaint) selectBrushToolForNewMask();
    if (type === Mask.AiForeground) handleGenerateAiForegroundMask(subMask.id);
  };

  const handleAddAiContextMenu = (event: React.MouseEvent, targetContainerId?: string | null) => {
    event.preventDefault();
    event.stopPropagation();
    const rect = (event.currentTarget as HTMLElement).getBoundingClientRect();

    const buildMenu = (types: MaskType[], mode: SubMaskMode = SubMaskMode.Additive) =>
      types
        .filter((mt) => !mt.disabled)
        .map((maskType: MaskType) => ({
          label: maskType.name,
          icon: maskType.icon,
          onClick: () => {
            if (targetContainerId) {
              handleAddSubMask(targetContainerId, maskType.type, mode);
            } else {
              handleAddAiPatchContainer(maskType.type);
            }
          },
        }));

    const container = targetContainerId ? adjustments.aiPatches.find((m) => m.id === targetContainerId) : null;
    const hasComponents = container && container.subMasks.length > 0;

    let options: any[];

    if (!targetContainerId) {
      options = buildMenu(AI_PANEL_CREATION_TYPES, SubMaskMode.Additive);
    } else {
      options = buildMenu(AI_SUB_MASK_COMPONENT_TYPES, SubMaskMode.Additive);

      if (hasComponents) {
        options.push(
          { type: OPTION_SEPARATOR },
          {
            label: t('editor.ai.actions.subtractFromEdit'),
            icon: Minus,
            submenu: buildMenu(AI_SUB_MASK_COMPONENT_TYPES, SubMaskMode.Subtractive),
          },
          {
            label: t('editor.ai.actions.intersectEditWith'),
            icon: SquaresIntersect,
            submenu: buildMenu(AI_SUB_MASK_COMPONENT_TYPES, SubMaskMode.Intersect),
          },
        );
      }
    }

    showContextMenu(rect.left, rect.bottom + 5, options);
  };

  // An edit's Add / Subtract / Intersect buttons: every component tool, the
  // Brush first, adding its selection to the edit in that mode.
  const handleAiModeMenu = (event: React.MouseEvent, containerId: string, mode: SubMaskMode) => {
    const rect = (event.currentTarget as HTMLElement).getBoundingClientRect();
    showContextMenu(
      rect.left,
      rect.bottom + 5,
      brushFirst(AI_SUB_MASK_COMPONENT_TYPES)
        .filter((mt) => !mt.disabled)
        .map((maskType: MaskType) => ({
          label: maskType.name,
          icon: maskType.icon,
          onClick: () => handleAddSubMask(containerId, maskType.type, mode),
        })),
    );
  };

  const updatePatch = (id: string, data: any) =>
    setAdjustments((prev: Adjustments) => ({
      ...prev,
      aiPatches: prev.aiPatches.map((p) => (p.id === id ? { ...p, ...data } : p)),
    }));

  const updateSubMask = (id: string, data: any) =>
    setAdjustments((prev: Adjustments) => ({
      ...prev,
      aiPatches: prev.aiPatches.map((p) => ({
        ...p,
        subMasks: p.subMasks.map((sm) => (sm.id === id ? { ...sm, ...data } : sm)),
      })),
    }));

  const handleDeleteContainer = (id: string) => {
    if (activePatchContainerId === id) handleDeselect();
    handleDeleteAiPatch(id);
  };

  const handleDeleteSubMask = (containerId: string, subMaskId: string) => {
    if (activeSubMaskId === subMaskId) onSelectSubMask(null);
    setAdjustments((prev: Adjustments) => ({
      ...prev,
      aiPatches: prev.aiPatches.map((p) =>
        p.id === containerId ? { ...p, subMasks: p.subMasks.filter((sm) => sm.id !== subMaskId) } : p,
      ),
    }));
  };

  const clonePatchData = (container: AiPatch, options: { invert?: boolean; rename?: boolean } = {}): AiPatch => {
    const clonedContainer = JSON.parse(JSON.stringify(container));

    clonedContainer.id = uuidv4();
    clonedContainer.invert = options.invert ? !clonedContainer.invert : clonedContainer.invert;
    clonedContainer.isLoading = false;
    clonedContainer.name = options.rename === false ? clonedContainer.name : `${container.name} Copy`;
    clonedContainer.patchData = null;
    clonedContainer.subMasks = clonedContainer.subMasks.map((subMask: SubMask) => ({
      ...subMask,
      id: uuidv4(),
    }));

    return clonedContainer;
  };

  const cloneSubMaskData = (subMask: SubMask, options: { invert?: boolean; rename?: boolean } = {}): SubMask => {
    const clonedSubMask = JSON.parse(JSON.stringify(subMask));

    clonedSubMask.id = uuidv4();
    clonedSubMask.invert = options.invert ? !clonedSubMask.invert : clonedSubMask.invert;
    clonedSubMask.name = options.rename === false ? clonedSubMask.name : `${getSubMaskName(subMask)} Copy`;

    return clonedSubMask;
  };

  const copyPatchToClipboard = (container: AiPatch) => {
    setCopiedPatch(JSON.parse(JSON.stringify(container)));
  };

  const copySubMaskToClipboard = (subMask: SubMask) => {
    setCopiedSubMask(JSON.parse(JSON.stringify(subMask)));
  };

  const insertPatchContainer = (container: AiPatch, insertIndex?: number) => {
    setAdjustments((prev: Adjustments) => {
      const newPatches = [...(prev.aiPatches || [])];
      const targetIndex = Math.max(0, Math.min(insertIndex ?? newPatches.length, newPatches.length));

      newPatches.splice(targetIndex, 0, container);
      return { ...prev, aiPatches: newPatches };
    });

    onSelectPatchContainer(container.id);
    onSelectSubMask(null);
    setExpandedContainers((prev) => new Set(prev).add(container.id));
  };

  const insertSubMaskIntoContainer = (containerId: string, subMask: SubMask, insertIndex?: number) => {
    setAdjustments((prev: Adjustments) => ({
      ...prev,
      aiPatches: (prev.aiPatches || []).map((container) => {
        if (container.id !== containerId) {
          return container;
        }

        const newSubMasks = [...container.subMasks];
        const targetIndex = Math.max(0, Math.min(insertIndex ?? newSubMasks.length, newSubMasks.length));

        newSubMasks.splice(targetIndex, 0, subMask);
        return { ...container, subMasks: newSubMasks };
      }),
    }));

    onSelectPatchContainer(containerId);
    onSelectSubMask(subMask.id);
    setExpandedContainers((prev) => new Set(prev).add(containerId));
  };

  const handleDuplicatePatchContainer = (container: AiPatch) => {
    const patchIndex = (adjustments.aiPatches || []).findIndex((patch) => patch.id === container.id);
    const duplicatedContainer = clonePatchData(container, { rename: true });

    insertPatchContainer(duplicatedContainer, patchIndex >= 0 ? patchIndex + 1 : undefined);
  };

  const handleDuplicateAndInvertPatchContainer = (container: AiPatch) => {
    const patchIndex = (adjustments.aiPatches || []).findIndex((patch) => patch.id === container.id);
    const duplicatedContainer = clonePatchData(container, { invert: true, rename: false });
    duplicatedContainer.name = t('editor.ai.patches.invertedName', { name: container.name });

    insertPatchContainer(duplicatedContainer, patchIndex >= 0 ? patchIndex + 1 : undefined);
  };

  const handlePastePatch = (insertAfterContainerId?: string) => {
    if (!copiedPatch) {
      return;
    }

    const pastedContainer = clonePatchData(copiedPatch, { rename: false });
    const patchIndex = insertAfterContainerId
      ? (adjustments.aiPatches || []).findIndex((patch) => patch.id === insertAfterContainerId)
      : -1;

    insertPatchContainer(pastedContainer, patchIndex >= 0 ? patchIndex + 1 : undefined);
  };

  const handleDuplicateSubMask = (containerId: string, subMask: SubMask, insertIndex?: number) => {
    const duplicatedSubMask = cloneSubMaskData(subMask, { rename: true });
    insertSubMaskIntoContainer(containerId, duplicatedSubMask, insertIndex);
  };

  const handleDuplicateAndInvertSubMask = (containerId: string, subMask: SubMask) => {
    const parentContainer = (adjustments.aiPatches || []).find((p) => p.id === containerId);
    if (!parentContainer) return;

    const duplicatedSubMask = cloneSubMaskData(subMask, { invert: true, rename: false });
    const newContainer = clonePatchData(parentContainer, { rename: false });

    newContainer.name = t('editor.ai.patches.invertedName', { name: getSubMaskName(subMask) });
    newContainer.subMasks = [duplicatedSubMask];
    newContainer.invert = false;

    const parentIndex = (adjustments.aiPatches || []).findIndex((p) => p.id === containerId);
    insertPatchContainer(newContainer, parentIndex >= 0 ? parentIndex + 1 : undefined);
  };

  const handlePasteSubMask = (containerId: string, insertIndex?: number) => {
    if (!copiedSubMask) {
      return;
    }

    const pastedSubMask = cloneSubMaskData(copiedSubMask, { rename: false });
    insertSubMaskIntoContainer(containerId, pastedSubMask, insertIndex);
  };

  const handlePanelContextMenu = (e: React.MouseEvent) => {
    e.preventDefault();
    if (!selectedImage) {
      return;
    }

    const newEditSubMenu = [
      ...AI_PANEL_CREATION_TYPES.filter((maskType) => !maskType.disabled).map((maskType) => ({
        label: maskType.name,
        icon: maskType.icon,
        onClick: () => handleAddAiPatchContainer(maskType.type),
      })),
      ...RETOUCH_TOOLS.map((tool) => ({
        label: t(`editor.ai.tools.${tool.id}`, { defaultValue: tool.label }),
        icon: tool.icon,
        onClick: () => handlePickTool(tool.id),
      })),
    ];

    showContextMenu(e.clientX, e.clientY, [
      {
        label: t('editor.ai.actions.pasteEdit'),
        icon: ClipboardPaste,
        disabled: !copiedPatch,
        onClick: () => handlePastePatch(),
      },
      {
        label: t('editor.ai.addNewEdit'),
        icon: Plus,
        submenu: newEditSubMenu,
      },
    ]);
  };

  const handleDragStart = (event: DragStartEvent) => {
    setActiveDragItem(event.active.data.current as DragData);
    if (onDragStateChange) onDragStateChange(true);
  };

  const handleDragEnd = (event: DragEndEvent) => {
    const { active, over } = event;
    const dragData = active.data.current as DragData;
    const overData = over?.data.current as DragData;

    setActiveDragItem(null);
    if (onDragStateChange) onDragStateChange(false);

    if (dragData.type === 'Creation' && dragData.maskType) {
      const creationFn = () => {
        if (overData?.type === 'Container') {
          handleAddSubMask(overData.item!.id, dragData.maskType!);
        } else if (overData?.type === 'SubMask') {
          const container = adjustments.aiPatches.find((p) => p.id === overData.parentId);
          if (container) {
            const targetIndex = container.subMasks.findIndex((sm) => sm.id === over!.id);
            handleAddSubMask(overData.parentId!, dragData.maskType!, SubMaskMode.Additive, targetIndex);
          }
        } else {
          handleAddAiPatchContainer(dragData.maskType!);
        }
      };

      if ((adjustments.aiPatches || []).length > 0) setPendingAction(() => creationFn);
      else creationFn();
      return;
    }

    if (dragData.type === 'Container') {
      const overId = over?.id;
      if (!overId || active.id === overId) return;

      setAdjustments((prev: Adjustments) => {
        const oldIndex = prev.aiPatches.findIndex((p) => p.id === dragData.item!.id);
        let newIndex = -1;

        if (overId === 'ai-list-root') newIndex = prev.aiPatches.length - 1;
        else if (overData?.type === 'Container') newIndex = prev.aiPatches.findIndex((p) => p.id === overId);
        else if (overData?.type === 'SubMask') newIndex = prev.aiPatches.findIndex((p) => p.id === overData.parentId);

        if (oldIndex !== -1 && newIndex !== -1 && oldIndex !== newIndex) {
          const newPatches = [...prev.aiPatches];
          const [movedItem] = newPatches.splice(oldIndex, 1);
          newPatches.splice(newIndex, 0, movedItem);
          return { ...prev, aiPatches: newPatches };
        }
        return prev;
      });
      return;
    }

    if (dragData.type === 'SubMask') {
      const sourceContainerId = dragData.parentId;
      if (!sourceContainerId) return;

      if (over?.id === 'ai-list-root' || !over) {
        setAdjustments((prev: Adjustments) => {
          // Only the sub-mask lists change: the fills' data is shared, not copied.
          const newPatches = prev.aiPatches.map((p) => ({ ...p, subMasks: [...p.subMasks] }));
          const sourceContainer = newPatches.find((p: AiPatch) => p.id === sourceContainerId);
          if (!sourceContainer) return prev;
          const subMaskIndex = sourceContainer.subMasks.findIndex((sm: SubMask) => sm.id === dragData.item!.id);
          if (subMaskIndex === -1) return prev;

          const [movedSubMask] = sourceContainer.subMasks.splice(subMaskIndex, 1);

          const newContainer: AiPatch = {
            id: uuidv4(),
            invert: false,
            isLoading: false,
            name: t('editor.ai.patches.aiEdit', { count: newPatches.length + 1 }),
            patchData: null,
            prompt: '',
            subMasks: [movedSubMask],
            visible: true,
          };
          newPatches.push(newContainer);

          setTimeout(() => {
            onSelectPatchContainer(newContainer.id);
            onSelectSubMask(movedSubMask.id);
            setExpandedContainers((p) => new Set(p).add(newContainer.id));
          }, 0);
          return { ...prev, aiPatches: newPatches };
        });
        return;
      }

      let targetContainerId: string | null = null;
      if (overData?.type === 'Container') targetContainerId = overData.item!.id;
      else if (overData?.type === 'SubMask') targetContainerId = overData.parentId || null;

      if (targetContainerId) {
        setAdjustments((prev: Adjustments) => {
          const newPatches = prev.aiPatches.map((p) => ({ ...p, subMasks: [...p.subMasks] }));
          const sourceContainer = newPatches.find((p) => p.id === sourceContainerId);
          const targetContainer = newPatches.find((p) => p.id === targetContainerId);
          if (!sourceContainer || !targetContainer) return prev;

          const sourceIndex = sourceContainer.subMasks.findIndex((sm) => sm.id === dragData.item!.id);
          if (sourceIndex === -1) return prev;
          const [movedSubMask] = sourceContainer.subMasks.splice(sourceIndex, 1);

          if (sourceContainerId === targetContainerId) {
            if (overData?.type === 'SubMask') {
              const overIndex = sourceContainer.subMasks.findIndex((sm) => sm.id === over.id);
              const insertIndex = overIndex >= 0 ? overIndex : sourceContainer.subMasks.length;
              sourceContainer.subMasks.splice(insertIndex, 0, movedSubMask);
            } else {
              sourceContainer.subMasks.push(movedSubMask);
            }
          } else {
            if (overData?.type === 'SubMask') {
              const overIndex = targetContainer.subMasks.findIndex((sm) => sm.id === over.id);
              const insertIndex = overIndex >= 0 ? overIndex : targetContainer.subMasks.length;
              targetContainer.subMasks.splice(insertIndex, 0, movedSubMask);
            } else {
              targetContainer.subMasks.push(movedSubMask);
            }
            setExpandedContainers((p) => new Set(p).add(targetContainerId!));
          }
          return { ...prev, aiPatches: newPatches };
        });
      }
    }
  };

  return (
    <DndContext
      sensors={sensors}
      onDragStart={handleDragStart}
      onDragEnd={handleDragEnd}
      collisionDetection={pointerWithin}
    >
      <div className="flex flex-col h-full select-none overflow-hidden" onContextMenu={handlePanelContextMenu}>
        <div className="p-4 flex justify-between items-center shrink-0 border-b border-surface">
          <Text variant={TextVariants.title}>{t('editor.ai.inpaintingTitle')}</Text>
          <button
            className="p-2 rounded-full hover:bg-surface transition-colors"
            onClick={handleResetAllAiEdits}
            data-tooltip={t('editor.ai.resetInpaintingTooltip')}
          >
            <RotateCcw size={18} />
          </button>
        </div>

        <div className="flex-1 overflow-y-auto overflow-x-hidden flex flex-col min-h-0 p-4 gap-5">
          {!selectedImage ? (
            <Text
              variant={TextVariants.heading}
              color={TextColors.secondary}
              weight={TextWeights.normal}
              className="text-center mt-4"
            >
              {t('editor.ai.noImageSelected')}
            </Text>
          ) : (
            <>
              <RetouchTools active={activeTool} disabled={isGeneratingAi} onPick={handlePickTool} />
              <BrushTools settings={brushSettings} onSettingsChange={setBrushSettings} />
              {activeTool === 'remove' && (
                <Switch
                  checked={detectObjects}
                  label={t('editor.ai.settings.detectObjects', { defaultValue: 'Detect objects' })}
                  onChange={setDetectObjects}
                  tooltip={t('editor.ai.settings.detectObjectsTooltip', {
                    defaultValue:
                      'Paint roughly over an object and the selection snaps to it (AI Paint). Applies to the next removal.',
                  })}
                />
              )}
              <SettingsPanel
                container={activeContainer || null}
                activeSubMask={activeSubMaskData || null}
                aiModelDownloadStatus={aiModelDownloadStatus}
                updateContainer={updatePatch}
                updateSubMask={updateSubMask}
                isGeneratingAi={isGeneratingAi}
                isGeneratingAiMask={isGeneratingAiMask}
                onGenerativeReplace={handleGenerativeReplace}
                onReblendReplacement={handleReblendReplacement}
                onSelectAiPatchVariant={handleSelectAiPatchVariant}
                onAdjustFillArea={handleAdjustFillArea}
                onCloneStamp={handleCloneStamp}
                onSpotEnhance={handleSpotEnhance}
                onRespotEnhance={handleRespotEnhance}
                collapsibleState={collapsibleState}
                setCollapsibleState={setCollapsibleState}
                isGenerativeAvailable={isGenerativeAvailable}
                tool={activeTool}
              />

              <div className="flex flex-col gap-1" onClick={(e) => e.stopPropagation()}>
                <Text variant={TextVariants.heading} className="mb-1">
                  {t('editor.ai.selectToRemove', { defaultValue: 'Select what to change' })}
                </Text>
                {SELECTION_GROUPS.map((group) => (
                  <DisclosureRow
                    key={group.id}
                    icon={group.icon}
                    title={t(`editor.ai.groups.${group.id}`, { defaultValue: group.title })}
                    open={openGroups.has(group.id)}
                    onToggle={() =>
                      setOpenGroups((prev) => {
                        const next = new Set(prev);
                        if (next.has(group.id)) next.delete(group.id);
                        else next.add(group.id);
                        return next;
                      })
                    }
                  >
                    <div className="grid grid-cols-3 gap-2 p-2">
                      {group.types.map((type) => {
                        const maskType = AI_PANEL_CREATION_TYPES.find((m) => m.type === type);
                        return maskType ? (
                          <DraggableGridItem
                            key={maskType.type}
                            maskType={maskType}
                            isGenerating={isGeneratingAi}
                            onClick={() => handleAddAiPatchContainer(maskType.type)}
                          />
                        ) : null;
                      })}
                    </div>
                  </DisclosureRow>
                ))}
              </div>

              <DisclosureRow
                icon={Wand2}
                title={t('editor.ai.onThisPhoto', {
                  defaultValue: 'On this photo ({{count}})',
                  count: (adjustments.aiPatches || []).length,
                })}
                open={listOpen}
                onToggle={() => setListOpen((open) => !open)}
              >
                <div
                  ref={setRootDroppableRef}
                  className={`flex flex-col p-1 transition-colors ${isRootOver ? 'bg-surface' : ''}`}
                  onClick={handleDeselect}
                >
                  <AnimatePresence
                    initial={false}
                    mode="popLayout"
                    onExitComplete={() => {
                      if (pendingAction) {
                        pendingAction();
                        setPendingAction(null);
                      }
                    }}
                  >
                    {(adjustments.aiPatches || []).map((container) => (
                      <ContainerRow
                        key={container.id}
                        container={container}
                        isSelected={activePatchContainerId === container.id && activeSubMaskId === null}
                        hasActiveChild={activePatchContainerId === container.id && activeSubMaskId !== null}
                        isExpanded={expandedContainers.has(container.id)}
                        onToggle={() => handleToggleExpand(container.id)}
                        onSelect={() => {
                          onSelectPatchContainer(container.id);
                          onSelectSubMask(null);
                        }}
                        renamingId={renamingId}
                        setRenamingId={setRenamingId}
                        tempName={tempName}
                        setTempName={setTempName}
                        updateContainer={updatePatch}
                        handleDelete={handleDeleteContainer}
                        handleDuplicate={handleDuplicatePatchContainer}
                        handleDuplicateAndInvert={handleDuplicateAndInvertPatchContainer}
                        handlePastePatch={handlePastePatch}
                        copyPatchToClipboard={copyPatchToClipboard}
                        copiedPatch={copiedPatch}
                        setAdjustments={setAdjustments}
                        activeDragItem={activeDragItem}
                        activeSubMaskId={activeSubMaskId}
                        onSelectContainer={onSelectPatchContainer}
                        onSelectSubMask={onSelectSubMask}
                        updateSubMask={updateSubMask}
                        handleDeleteSubMask={handleDeleteSubMask}
                        handleDuplicateSubMask={handleDuplicateSubMask}
                        handleDuplicateAndInvertSubMask={handleDuplicateAndInvertSubMask}
                        handlePasteSubMask={handlePasteSubMask}
                        copySubMaskToClipboard={copySubMaskToClipboard}
                        copiedSubMask={copiedSubMask}
                        analyzingSubMaskId={analyzingSubMaskId}
                        onModeMenu={(e: React.MouseEvent, mode: SubMaskMode) => handleAiModeMenu(e, container.id, mode)}
                      />
                    ))}
                  </AnimatePresence>

                  <AnimatePresence>
                    {activeDragItem?.type === 'Creation' && (adjustments.aiPatches || []).length > 0 && (
                      <NewMaskDropZone isOver={isRootOver} />
                    )}
                  </AnimatePresence>

                  <Text
                    as="div"
                    weight={TextWeights.medium}
                    className="flex items-center gap-2 p-2 rounded-md transition-colors transition-opacity opacity-70 hover:opacity-100 hover:bg-card-active cursor-pointer hover:text-text-primary"
                    onClick={(e) => handleAddAiContextMenu(e, null)}
                  >
                    <div className="p-0.5">
                      <Plus size={18} />
                    </div>
                    <span>{t('editor.ai.addNewEdit')}</span>
                  </Text>
                </div>
              </DisclosureRow>

              <ConnectionStatus
                aiProvider={aiProvider}
                isAIConnectorConnected={isAIConnectorConnected}
                isSignedIn={!!isSignedIn}
                isPro={!!isPro}
                cloudUsage={cloudUsage}
              />
            </>
          )}
        </div>
      </div>
      <DragOverlay dropAnimation={{ duration: 150, easing: 'cubic-bezier(0.18, 0.67, 0.6, 1.22)' }}>
        {activeDragItem ? (
          <div className="w-(--sidebar-width,280px) pointer-events-none">
            {activeDragItem.type === 'Container' && activeDragItem.item && (
              <Text
                as="div"
                color={TextColors.primary}
                weight={TextWeights.medium}
                className="flex items-center gap-2 p-2 rounded-md bg-surface shadow-2xl opacity-90 ring-1 ring-black/10"
              >
                <Wand2 size={18} className={TEXT_COLOR_KEYS[TextColors.secondary]} />
                <span className="flex-1 truncate">{(activeDragItem.item as AiPatch).name}</span>
              </Text>
            )}
            {activeDragItem.type === 'SubMask' && activeDragItem.item && (
              <Text
                as="div"
                color={TextColors.primary}
                weight={TextWeights.medium}
                className="flex items-center gap-2 p-2 rounded-md bg-surface shadow-2xl opacity-90 ring-1 ring-black/10 ml-3.75"
              >
                {(() => {
                  const sm = activeDragItem.item as SubMask;
                  const Icon = MASK_ICON_MAP[sm.type] || Circle;
                  return <Icon size={16} className={`shrink-0 ml-1 ${TEXT_COLOR_KEYS[TextColors.secondary]}`} />;
                })()}
                <span className="flex-1 truncate">{getSubMaskName(activeDragItem.item as SubMask)}</span>
              </Text>
            )}
            {activeDragItem.type === 'Creation' && (
              <Text
                as="div"
                variant={TextVariants.small}
                color={TextColors.primary}
                className="bg-surface rounded-lg gap-2 p-2 flex flex-col items-center justify-center aspect-square w-20 shadow-xl opacity-90"
              >
                {(() => {
                  const maskType = AI_PANEL_CREATION_TYPES.find((m) => m.type === activeDragItem.maskType);
                  const Icon = maskType?.icon || Circle;
                  return (
                    <>
                      <Icon size={24} />
                      <span className="text-center">
                        {activeDragItem.maskType ? formatMaskTypeName(activeDragItem.maskType) : 'Mask'}
                      </span>
                    </>
                  );
                })()}
              </Text>
            )}
          </div>
        ) : null}
      </DragOverlay>
    </DndContext>
  );
}

function NewMaskDropZone({ isOver }: { isOver: boolean }) {
  const { t } = useTranslation();
  return (
    <motion.div
      layout
      initial={{ opacity: 0, height: 0, marginTop: 0 }}
      animate={{ opacity: 1, height: 'auto', marginTop: '4px' }}
      exit={{ opacity: 0, height: 0, marginTop: 0 }}
      transition={{ duration: 0.2, ease: 'easeOut' }}
      className={`p-4 rounded-lg text-center ${isOver ? 'border border-accent/80 bg-bg-tertiary/50' : ''}`}
    >
      <Text weight={TextWeights.medium}>{t('editor.ai.dropzoneText')}</Text>
    </motion.div>
  );
}

function DraggableGridItem({ maskType, isGenerating, onClick }: any) {
  const { t } = useTranslation();
  const { attributes, listeners, setNodeRef, isDragging } = useDraggable({
    id: `create-ai-${maskType.type}`,
    data: { type: 'Creation', maskType: maskType.type },
    disabled: isGenerating,
  });
  return (
    <motion.div
      ref={setNodeRef}
      {...listeners}
      {...attributes}
      onClick={onClick}
      className={`bg-surface text-text-primary rounded-lg p-2 flex flex-col items-center justify-center gap-2 aspect-square transition-colors
            ${
              maskType.disabled || isGenerating
                ? 'opacity-50 cursor-not-allowed'
                : 'hover:bg-card-active active:bg-accent/20'
            }
            ${isDragging ? 'opacity-50' : ''}`}
      data-tooltip={
        maskType.disabled ? t('editor.ai.comingSoon') : t('editor.ai.createNewTooltip', { name: maskType.name })
      }
      whileTap={{ scale: 0.98 }}
      transition={{ type: 'spring', stiffness: 400, damping: 17 }}
    >
      <maskType.icon size={24} />{' '}
      <Text as="span" variant={TextVariants.small} color={TextColors.primary}>
        {maskType.name}
      </Text>
    </motion.div>
  );
}

function ContainerRow({
  container,
  isSelected,
  hasActiveChild,
  isExpanded,
  onToggle,
  onSelect,
  renamingId,
  setRenamingId,
  tempName,
  setTempName,
  updateContainer,
  handleDelete,
  handleDuplicate,
  handleDuplicateAndInvert,
  handlePastePatch,
  copyPatchToClipboard,
  copiedPatch,
  activeDragItem,
  activeSubMaskId,
  onSelectContainer,
  onSelectSubMask,
  updateSubMask,
  handleDeleteSubMask,
  handleDuplicateSubMask,
  handleDuplicateAndInvertSubMask,
  handlePasteSubMask,
  copySubMaskToClipboard,
  copiedSubMask,
  analyzingSubMaskId,
  onModeMenu,
}: any) {
  const { t } = useTranslation();
  const { setNodeRef: setDroppableRef, isOver } = useDroppable({
    id: container.id,
    data: { type: 'Container', item: container },
  });
  const {
    attributes,
    listeners,
    setNodeRef: setDraggableRef,
    isDragging,
  } = useDraggable({ id: container.id, data: { type: 'Container', item: container } });
  const { showContextMenu } = useContextMenu();

  const setCombinedRef = (node: HTMLElement | null) => {
    setDroppableRef(node);
    setDraggableRef(node);
  };

  const handleRenameSubmit = () => {
    if (tempName.trim()) {
      updateContainer(container.id, { name: tempName.trim() });
    }
    setRenamingId(null);
  };

  const onContextMenu = (e: React.MouseEvent) => {
    e.preventDefault();
    e.stopPropagation();
    showContextMenu(e.clientX, e.clientY, [
      {
        label: t('editor.ai.actions.rename'),
        icon: FileEdit,
        onClick: () => {
          setRenamingId(container.id);
          setTempName(container.name);
        },
      },
      { label: t('editor.ai.actions.duplicateEdit'), icon: PlusSquare, onClick: () => handleDuplicate(container) },
      {
        label: t('editor.ai.actions.duplicateAndInvertEdit'),
        icon: RotateCcw,
        onClick: () => handleDuplicateAndInvert(container),
      },
      { label: t('editor.ai.actions.copyEdit'), icon: Copy, onClick: () => copyPatchToClipboard(container) },
      {
        label: t('editor.ai.actions.pasteEdit'),
        icon: ClipboardPaste,
        disabled: !copiedPatch,
        onClick: () => handlePastePatch(container.id),
      },
      { type: OPTION_SEPARATOR },
      {
        label: t('editor.ai.actions.resetSelection'),
        icon: RotateCcw,
        onClick: () => updateContainer(container.id, { subMasks: [] }),
      },
      {
        label: t('editor.ai.actions.deleteEdit'),
        icon: Trash2,
        isDestructive: true,
        onClick: () => handleDelete(container.id),
      },
    ]);
  };

  const isDraggingContainer = activeDragItem?.type === 'Container';
  let borderClass = '';

  if (isOver) {
    if (isDraggingContainer) {
      borderClass = 'border-t-2 border-accent';
    } else if (
      (activeDragItem?.type === 'SubMask' && activeDragItem?.parentId !== container.id) ||
      activeDragItem?.type === 'Creation'
    ) {
      borderClass = 'bg-card-active border border-accent/50';
    }
  }

  return (
    <motion.div
      layout="position"
      initial={{ opacity: 0, height: 0 }}
      animate={{ opacity: isDragging ? 0.4 : 1, height: 'auto' }}
      exit={{ opacity: 0, scale: 0.95, transition: { duration: 0.2 } }}
      ref={setCombinedRef}
      className="overflow-hidden"
    >
      <div
        {...listeners}
        {...attributes}
        className={`flex items-center gap-2 p-2 rounded-md transition-colors group
                ${isSelected ? 'bg-surface' : 'hover:bg-card-active'}
                ${borderClass}`}
        onClick={(e) => {
          e.stopPropagation();
          onSelect();
        }}
        onMouseEnter={() => useEditorStore.getState().setEditor({ hoveredAiPatchId: container.id })}
        onMouseLeave={() => useEditorStore.getState().setEditor({ hoveredAiPatchId: null })}
        onContextMenu={onContextMenu}
      >
        <Text
          as="div"
          color={hasActiveChild || isExpanded ? TextColors.primary : TextColors.secondary}
          onClick={(e) => {
            e.stopPropagation();
            onToggle();
          }}
          className="p-0.5 rounded transition-colors cursor-pointer"
        >
          {isExpanded ? <FolderOpen size={18} /> : <Wand2 size={18} />}
        </Text>
        <div
          className="flex-1 min-w-0 cursor-pointer"
          onDoubleClick={(e) => {
            e.stopPropagation();
            onToggle();
          }}
        >
          {renamingId === container.id ? (
            <input
              autoFocus
              className="bg-bg-primary text-sm w-full rounded-sm px-1 outline-hidden border border-accent"
              value={tempName}
              onChange={(e) => setTempName(e.target.value)}
              onBlur={handleRenameSubmit}
              onKeyDown={(e) => e.key === 'Enter' && handleRenameSubmit()}
              onClick={(e) => e.stopPropagation()}
            />
          ) : (
            <Text color={TextColors.primary} weight={TextWeights.medium} className="truncate select-none">
              {container.name}
            </Text>
          )}
        </div>
        <div className="flex opacity-0 group-hover:opacity-100 transition-opacity">
          <button
            className="p-1 hover:text-text-primary text-text-secondary"
            data-tooltip={container.visible ? t('editor.ai.actions.hideEdit') : t('editor.ai.actions.showEdit')}
            onClick={(e) => {
              e.stopPropagation();
              updateContainer(container.id, { visible: !container.visible });
            }}
          >
            {container.visible ? <Eye size={16} /> : <EyeOff size={16} />}
          </button>
          <button
            className="p-1 hover:text-red-500 text-text-secondary"
            data-tooltip={t('editor.ai.actions.deleteEdit')}
            onClick={(e) => {
              e.stopPropagation();
              handleDelete(container.id);
            }}
          >
            <Trash2 size={16} />
          </button>
        </div>
      </div>

      <AnimatePresence initial={false}>
        {isExpanded && (
          <motion.div
            initial={{ height: 0, opacity: 0 }}
            animate={{ height: 'auto', opacity: 1 }}
            exit={{ height: 0, opacity: 0 }}
            className="overflow-hidden pl-2 border-l-[1.5px] border-border-color/50 ml-3.75"
            layout
          >
            <AnimatePresence mode="popLayout" initial={false}>
              {container.subMasks.map((subMask: SubMask, index: number) => (
                <SubMaskRow
                  key={subMask.id}
                  subMask={subMask}
                  index={index + 1}
                  totalCount={container.subMasks.length}
                  containerId={container.id}
                  isActive={activeSubMaskId === subMask.id}
                  parentVisible={container.visible}
                  activeDragItem={activeDragItem}
                  onSelect={() => {
                    onSelectContainer(container.id);
                    onSelectSubMask(subMask.id);
                  }}
                  updateSubMask={updateSubMask}
                  handleDelete={() => handleDeleteSubMask(container.id, subMask.id)}
                  handleDuplicate={() => handleDuplicateSubMask(container.id, subMask, index + 1)}
                  handleDuplicateAndInvert={() => handleDuplicateAndInvertSubMask(container.id, subMask)}
                  handlePaste={() => handlePasteSubMask(container.id, index + 1)}
                  handleCopy={() => copySubMaskToClipboard(subMask)}
                  hasCopiedSubMask={!!copiedSubMask}
                  analyzingSubMaskId={analyzingSubMaskId}
                  renamingId={renamingId}
                  setRenamingId={setRenamingId}
                  tempName={tempName}
                  setTempName={setTempName}
                  isParentLoading={container.isLoading}
                />
              ))}
            </AnimatePresence>
          </motion.div>
        )}
      </AnimatePresence>

      <MaskModeButtons
        visible={isSelected || hasActiveChild || container.subMasks.length === 0}
        hasParts={container.subMasks.length > 0}
        onPick={onModeMenu}
        hints={{
          [SubMaskMode.Additive]: t('editor.ai.actions.addToEdit', { defaultValue: 'Add to Edit' }),
          [SubMaskMode.Subtractive]: t('editor.ai.actions.subtractFromEdit'),
          [SubMaskMode.Intersect]: t('editor.ai.actions.intersectEditWith'),
        }}
      />
    </motion.div>
  );
}

function SubMaskRow({
  subMask,
  index,
  totalCount,
  containerId,
  isActive,
  parentVisible,
  onSelect,
  updateSubMask,
  handleDelete,
  handleDuplicate,
  handleDuplicateAndInvert,
  handlePaste,
  handleCopy,
  hasCopiedSubMask,
  activeDragItem,
  analyzingSubMaskId,
  renamingId,
  setRenamingId,
  tempName,
  setTempName,
  isParentLoading,
}: any) {
  const { t } = useTranslation();
  const { attributes, listeners, setNodeRef, isDragging } = useDraggable({
    id: subMask.id,
    data: { type: 'SubMask', item: subMask, parentId: containerId },
  });
  const { setNodeRef: setDroppableRef, isOver } = useDroppable({
    id: subMask.id,
    data: { type: 'SubMask', item: subMask, parentId: containerId },
  });
  const setCombinedRef = (node: HTMLElement | null) => {
    setNodeRef(node);
    setDroppableRef(node);
  };
  const MaskIcon = MASK_ICON_MAP[subMask.type] || Circle;
  const { showContextMenu } = useContextMenu();
  const [isHovered, setIsHovered] = useState(false);
  const hoverTimeoutRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  const isDraggingContainer = activeDragItem?.type === 'Container';
  const isAnalyzing = subMask.id === analyzingSubMaskId || (isParentLoading && subMask.type === Mask.QuickEraser);

  const handleMouseEnter = () => {
    if (hoverTimeoutRef.current) {
      clearTimeout(hoverTimeoutRef.current);
      hoverTimeoutRef.current = null;
    }
    setIsHovered(true);
  };
  const handleMouseLeave = () => {
    hoverTimeoutRef.current = setTimeout(() => setIsHovered(false), 1000);
  };
  useEffect(() => {
    return () => {
      if (hoverTimeoutRef.current) clearTimeout(hoverTimeoutRef.current);
    };
  }, []);

  const handleRenameSubmit = () => {
    if (tempName.trim()) {
      const newName = tempName.trim();
      updateSubMask(subMask.id, { name: newName });
    }
    setRenamingId(null);
  };

  const onContextMenu = (e: React.MouseEvent) => {
    e.preventDefault();
    e.stopPropagation();
    showContextMenu(e.clientX, e.clientY, [
      {
        label: t('editor.ai.actions.rename'),
        icon: FileEdit,
        onClick: () => {
          setRenamingId(subMask.id);
          setTempName(getSubMaskName(subMask));
        },
      },
      { label: t('editor.ai.actions.duplicateComponent'), icon: PlusSquare, onClick: handleDuplicate },
      { label: t('editor.ai.actions.duplicateAndInvertComponent'), icon: RotateCcw, onClick: handleDuplicateAndInvert },
      { label: t('editor.ai.actions.copyComponent'), icon: Copy, onClick: handleCopy },
      {
        label: t('editor.ai.actions.pasteComponent'),
        icon: ClipboardPaste,
        disabled: !hasCopiedSubMask,
        onClick: handlePaste,
      },
      { type: OPTION_SEPARATOR },
      { label: t('editor.ai.actions.deleteComponent'), icon: Trash2, isDestructive: true, onClick: handleDelete },
    ]);
  };
  const showNumber = isHovered && totalCount > 1;

  return (
    <motion.div
      layout="position"
      initial={{ opacity: 0, x: -15 }}
      animate={{ opacity: 1, x: 0, scale: 1 }}
      exit={{ opacity: 0, x: -15, scale: 0.95, transition: { duration: 0.2 } }}
      ref={setCombinedRef}
      {...attributes}
      {...listeners}
      onMouseEnter={handleMouseEnter}
      onMouseLeave={handleMouseLeave}
      className={`flex items-center gap-2 p-2 rounded-md transition-colors group cursor-pointer
            ${isActive ? 'bg-surface' : 'hover:bg-card-active'}
            ${isOver && !isDraggingContainer ? 'border-t-2 border-accent' : ''}
            ${isDragging ? 'opacity-40 z-50' : ''}
            ${parentVisible === false ? 'opacity-50' : ''}
            ${isDraggingContainer ? 'opacity-30 pointer-events-none' : ''}
            transition-opacity duration-300`}
      onClick={(e) => {
        e.stopPropagation();
        onSelect();
      }}
      onContextMenu={onContextMenu}
    >
      <Text
        as="div"
        variant={TextVariants.small}
        weight={TextWeights.bold}
        className="relative w-4 h-4 ml-1 shrink-0 flex items-center justify-center"
      >
        <AnimatePresence mode="wait" initial={false}>
          {isAnalyzing ? (
            <motion.div
              key="analyzing"
              initial={{ opacity: 0, scale: 0.5 }}
              animate={{ opacity: 1, scale: 1 }}
              exit={{ opacity: 0, scale: 0.5 }}
              transition={{ duration: 0.15 }}
              className="absolute"
            >
              <Loader2 size={16} className="animate-spin" />
            </motion.div>
          ) : showNumber ? (
            <motion.span
              key="number"
              initial={{ opacity: 0, scale: 0.5 }}
              animate={{ opacity: 1, scale: 1 }}
              exit={{ opacity: 0, scale: 0.5 }}
              transition={{ duration: 0.15 }}
              className="absolute"
            >
              {index}
            </motion.span>
          ) : (
            <motion.div
              key="icon"
              initial={{ opacity: 0, scale: 0.5 }}
              animate={{ opacity: 1, scale: 1 }}
              exit={{ opacity: 0, scale: 0.5 }}
              transition={{ duration: 0.15 }}
              className="absolute"
            >
              <MaskIcon size={16} />
            </motion.div>
          )}
        </AnimatePresence>
      </Text>
      {renamingId === subMask.id ? (
        <input
          autoFocus
          className="bg-bg-primary text-sm w-full rounded px-1 outline-none border border-accent"
          value={tempName}
          onChange={(e) => setTempName(e.target.value)}
          onBlur={handleRenameSubmit}
          onKeyDown={(e) => e.key === 'Enter' && handleRenameSubmit()}
          onClick={(e) => e.stopPropagation()}
        />
      ) : (
        <Text color={TextColors.primary} className="flex-1 truncate select-none">
          {getSubMaskName(subMask)}
        </Text>
      )}
      <div className="flex opacity-0 group-hover:opacity-100 transition-opacity">
        {index > 1 && (
          <button
            className="p-1 hover:text-text-primary text-text-secondary"
            data-tooltip={
              subMask.mode === SubMaskMode.Additive
                ? t('editor.ai.actions.switchToSubtract')
                : subMask.mode === SubMaskMode.Subtractive
                  ? t('editor.ai.actions.switchToIntersect')
                  : t('editor.ai.actions.switchToAdd')
            }
            onClick={(e) => {
              e.stopPropagation();
              updateSubMask(subMask.id, {
                mode:
                  subMask.mode === SubMaskMode.Additive
                    ? SubMaskMode.Subtractive
                    : subMask.mode === SubMaskMode.Subtractive
                      ? SubMaskMode.Intersect
                      : SubMaskMode.Additive,
              });
            }}
          >
            {subMask.mode === SubMaskMode.Additive ? (
              <Plus size={16} />
            ) : subMask.mode === SubMaskMode.Subtractive ? (
              <Minus size={16} />
            ) : (
              <SquaresIntersect size={16} />
            )}
          </button>
        )}
        <button
          className="p-1 hover:text-red-500 text-text-secondary"
          data-tooltip={t('editor.ai.actions.deleteComponent')}
          onClick={(e) => {
            e.stopPropagation();
            handleDelete();
          }}
        >
          <Trash2 size={16} />
        </button>
      </div>
    </motion.div>
  );
}

/**
 * Refresh source and Delete for the spot selected on the photo, with
 * Lightroom's keys (/ and Delete) shown on the buttons.
 */
function HealSpotActions() {
  const { t } = useTranslation();
  const selected = useHealSelection((s) => s.selected);
  const request = useHealSelection((s) => s.request);
  if (!selected) {
    return null;
  }
  return (
    <div className="mt-2 flex gap-2">
      <button
        type="button"
        onClick={() => request('refresh')}
        className="flex flex-1 items-center justify-center gap-1.5 rounded-md bg-surface px-2 py-1.5 text-xs text-text-primary hover:bg-card-active"
        data-tooltip={t('editor.ai.settings.refreshSourceHint', {
          defaultValue: 'Copy it from elsewhere in the photo instead; press again for another place',
        })}
      >
        <RotateCcw size={13} />
        {t('editor.ai.settings.refreshSource', { defaultValue: 'Refresh source' })}
        <kbd className="font-sans opacity-60">/</kbd>
      </button>
      <button
        type="button"
        onClick={() => request('delete')}
        className="flex items-center justify-center gap-1.5 rounded-md bg-surface px-2 py-1.5 text-xs text-text-primary hover:bg-card-active"
      >
        <Trash2 size={13} />
        {t('editor.ai.settings.deleteSpot', { defaultValue: 'Delete' })}
        <kbd className="font-sans opacity-60">⌫</kbd>
      </button>
    </div>
  );
}

/**
 * Lightroom's Tool Overlay for the spots' pins: Auto while the pointer is
 * over the photo, Always, or Never. O hides every overlay for a look at the
 * result, and brings them back.
 */
function HealOverlayControl() {
  const { t } = useTranslation();
  const overlayMode = useHealSelection((s) => s.overlayMode);
  const setOverlayMode = useHealSelection((s) => s.setOverlayMode);
  const overlaysHidden = useHealSelection((s) => s.overlaysHidden);
  const modes: Array<{ mode: HealOverlayMode; label: string }> = [
    { mode: 'auto', label: t('editor.ai.settings.healOverlayAuto', { defaultValue: 'Auto' }) },
    { mode: 'always', label: t('editor.ai.settings.healOverlayAlways', { defaultValue: 'Always' }) },
    { mode: 'never', label: t('editor.ai.settings.healOverlayNever', { defaultValue: 'Never' }) },
  ];
  return (
    <div
      className="mt-2 flex items-center gap-2"
      data-tooltip={t('editor.ai.settings.healOverlayHint', {
        defaultValue: 'When the spots show on the photo. Press O to hide or show them all.',
      })}
    >
      <Text variant={TextVariants.small} className="flex-1 text-text-secondary">
        {overlaysHidden
          ? t('editor.ai.settings.healOverlayHidden', { defaultValue: 'Overlay hidden (O)' })
          : t('editor.ai.settings.healOverlay', { defaultValue: 'Show overlay' })}
      </Text>
      <div className="flex rounded-md bg-surface p-0.5">
        {modes.map(({ mode, label }) => (
          <button
            key={mode}
            type="button"
            onClick={() => setOverlayMode(mode)}
            className={`rounded px-2 py-0.5 text-xs transition-colors ${
              overlayMode === mode ? 'bg-card-active text-text-primary' : 'text-text-secondary hover:text-text-primary'
            }`}
          >
            {label}
          </button>
        ))}
      </div>
    </div>
  );
}

function SettingsPanel({
  container,
  activeSubMask,
  aiModelDownloadStatus,
  updateContainer,
  updateSubMask,
  isGeneratingAi,
  isGeneratingAiMask: _isGeneratingAiMask,
  onGenerativeReplace,
  onReblendReplacement,
  onSelectAiPatchVariant,
  onAdjustFillArea,
  onCloneStamp,
  onSpotEnhance,
  onRespotEnhance,
  collapsibleState,
  setCollapsibleState,
  isGenerativeAvailable,
  tool,
}: any) {
  const { t } = useTranslation();
  const { appSettings, handleSettingsChange } = useSettingsStore();
  const isActive = !!container;
  const isComponentMode = !!activeSubMask;
  const displayContainer = container || PLACEHOLDER_PATCH;
  const isQuickErasePatch = displayContainer.subMasks?.some((sm: SubMask) => sm.type === Mask.QuickEraser);
  const isReconstructPatch = displayContainer.subMasks?.some((sm: SubMask) => sm.type === Mask.Clipped);
  // Generate waits for the selection: while Detect objects waits out its
  // pause after a stroke or is finding the object, and while painted strokes
  // have no object yet (that run failed). A fill made then followed the bare
  // strokes, not the object.
  const subMaskIds: string[] = (container?.subMasks || []).map((sm: SubMask) => sm.id);
  const selectionPending = usePendingAiSelections((s) => isSelectionPending(s, subMaskIds));
  const paintWithoutObject = (container?.subMasks || []).some(
    (sm: SubMask) =>
      sm.type === Mask.AiPaint && (sm.parameters?.lines || []).length > 0 && !sm.parameters?.maskDataBase64,
  );
  const selectionNotReady = selectionPending || paintWithoutObject;
  const selectionNotReadyReason = selectionPending
    ? t('editor.ai.settings.selectionPending', { defaultValue: 'Finding the object you painted…' })
    : t('editor.ai.settings.selectionMissing', {
        defaultValue: 'No object was found for these strokes yet. Paint over the object again.',
      });
  // A fill is out of date once its selection has changed since it ran.
  const madeFrom = container ? fillSelectionOf(container.id) : undefined;
  const selectionChanged = !!container && madeFrom !== undefined && madeFrom !== selectionSignature(container.subMasks);
  const [prompt, setPrompt] = useState(displayContainer.prompt || '');
  const [useFastInpaint, setUseFastInpaint] = useState(!isGenerativeAvailable);
  // With Generative AI off (Lightroom's Remove default): content-aware, which
  // copies real texture from the photo, or the fast LaMa fill.
  const [offMethod, setOffMethod] = useState<'content-aware' | 'fast'>(
    displayContainer.fillMethod === 'fast' || isQuickErasePatch ? 'fast' : 'content-aware',
  );
  const [generateMode, setGenerateMode] = useState(false);
  // The new Remove/Replace model, once its files are installed: painted over
  // and run, with words only for putting something new in. The older models
  // stay available behind a switch.
  const [aiReplace, setAiReplace] = useState({ ready: false, prompts: false });
  const [olderModel, setOlderModel] = useState(displayContainer.fillMethod === 'classic');
  const [replaceProgress, setReplaceProgress] = useState<{ stage: string; at: number } | null>(null);
  const newEngine = aiReplace.ready && !olderModel;
  useEffect(() => {
    invoke<{ ready: boolean; prompts: boolean }>(Invokes.AiReplaceStatus)
      .then(setAiReplace)
      .catch(() => setAiReplace({ ready: false, prompts: false }));
  }, [container?.id]);
  useEffect(() => {
    const unlisten = listen<{ stage: string; at: number }>('ai-replace-progress', (e) => setReplaceProgress(e.payload));
    return () => {
      unlisten.then((f) => f());
    };
  }, []);
  useEffect(() => {
    if (!isGeneratingAi) setReplaceProgress(null);
  }, [isGeneratingAi]);
  const [contentScale, setContentScale] = useState(1.0);
  const [matchPhoto, setMatchPhoto] = useState(0.8);
  const [availableLoras, setAvailableLoras] = useState<Array<string>>([]);
  const [loraFolder, setLoraFolder] = useState<string>('');
  const [loras, setLoras] = useState<Array<{ name: string; strength: number }>>([]);
  // Slider fires onDragStateChange from a useEffect whose deps include the
  // callback itself, so an inline closure re-runs it on EVERY render — and
  // with `false`, including on mount. Writing to the store there re-renders
  // and fires it again: an infinite loop, not a race. Persist only on a real
  // true -> false transition.
  const loraDrag = useRef(false);
  const [reconstructSinglePath, setReconstructSinglePath] = useState(
    isReconstructPatch && displayContainer.reconstructSinglePath !== false,
  );
  const [inpaintModels, setInpaintModels] = useState<Array<any>>([]);
  const [spotTask, setSpotTask] = useState<'deblur' | 'restore' | 'upscale'>('deblur');
  // Clone source offset, in source pixels: where to copy FROM relative to
  // the painted area.
  const [cloneOffsetX, setCloneOffsetX] = useState(0);
  const [cloneOffsetY, setCloneOffsetY] = useState(-200);
  const [spotStrength, setSpotStrength] = useState(70);
  const [spotTexture, setSpotTexture] = useState(40);
  const [spotGrain, setSpotGrain] = useState(50);

  // Live re-edit of a rendered spot patch: sliders re-blend the cached raw
  // region backend-side — instant, no model re-run, no glitches.
  // Dragging the source or target markers on the photo re-runs the heal.
  // It is deterministic and engine-free, so the result follows the markers
  // instead of waiting for a button press.
  const healTimer = useRef<any>(null);
  const isRepair = (container as any)?.patchType === 'heal' || (container as any)?.patchType === 'clone';
  const healSignature = isRepair
    ? JSON.stringify([
        (container as any)?.cloneOffset,
        (container?.subMasks || []).map((sm: any) =>
          ((sm.parameters as any)?.lines || []).map((line: any) => [
            line.points?.length,
            line.points?.[0]?.x,
            line.points?.[0]?.y,
            // Each stroke carries its own source, so dragging one must
            // re-run the blend even though nothing else changed.
            line.cloneOffset?.x,
            line.cloneOffset?.y,
            // Refresh source turns the current one down: heal again.
            line.rejectedSources?.length,
            line.copied,
          ]),
        ),
      ])
    : '';
  // The arrangement last applied, per retouch: one value for the panel made
  // switching between heal patches (or pressing H) re-run a heal for nothing.
  const healApplied = useRef(new Map<string, string>());
  useEffect(() => {
    if (!container || !isRepair) return;
    const strokes = (container.subMasks || []).reduce(
      (n: number, sm: any) => n + ((sm.parameters as any)?.lines || []).length,
      0,
    );
    // Nothing painted and nothing left over to clear.
    if (strokes === 0 && !container.patchData) return;
    // A retouch first seen with its result already made (opened from a
    // saved photo, or made before this panel showed it) is up to date.
    // One with no strokes left still runs, to clear what they left behind.
    if (!healApplied.current.has(container.id) && strokes > 0 && container.patchData && !container.isLoading) {
      healApplied.current.set(container.id, healSignature);
    }
    // Already applied exactly this arrangement of strokes and sources.
    // This is also what stops the retry below from looping: once a run
    // lands, the flip back to idle re-enters here and finds nothing to do.
    if (healSignature === healApplied.current.get(container.id)) return;
    // A change made while a heal was in flight must not be dropped — with
    // every stroke auto-applying, deleting a spot mid-run is easy to do.
    // isGeneratingAi is a dependency, so this re-enters when the run ends.
    if (isGeneratingAi || container.isLoading) return;
    // Heal runs itself: every stroke, every marker drag and every deletion
    // re-applies. The source is chosen automatically, so there is nothing
    // to set up first and no button to press.
    clearTimeout(healTimer.current);
    const applying = healSignature;
    const containerId = container.id;
    healTimer.current = setTimeout(() => {
      healApplied.current.set(containerId, applying);
      onCloneStamp?.(containerId);
    }, 450);
    return () => clearTimeout(healTimer.current);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [container?.id, healSignature, isGeneratingAi, container?.isLoading]);

  const spotRespotTimer = useRef<any>(null);
  useEffect(() => {
    const isSpotPatch = container?.patchData && toolOf(container) === 'enhance';
    if (!isSpotPatch || isGeneratingAi || container?.isLoading) return;
    clearTimeout(spotRespotTimer.current);
    spotRespotTimer.current = setTimeout(() => {
      onRespotEnhance?.(container.id, spotStrength / 100, spotTexture / 100, spotGrain / 100);
    }, 400);
    return () => clearTimeout(spotRespotTimer.current);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [spotStrength, spotTexture, spotGrain]);

  // Files get dropped into the folder while the app is running, so re-read
  // on anything that means "the user is about to look at this list": mount,
  // an engine change, opening a patch, turning generate mode on — plus an
  // explicit refresh, since none of those fire if they add a file with the
  // panel already open.
  const refreshLoras = useCallback(() => {
    invoke(Invokes.ListEngineLoras)
      .then((l: any) => {
        setAvailableLoras(l?.files || []);
        setLoraFolder(l?.folder || '');
      })
      .catch(() => {
        setAvailableLoras([]);
        setLoraFolder('');
      });
  }, []);

  useEffect(() => {
    refreshLoras();
  }, [refreshLoras, appSettings?.preferredModels?.inpaint, container?.id, generateMode]);

  useEffect(() => {
    invoke(Invokes.ListRegisteredModels, { taskType: 'inpaint' })
      .then((m: any) => setInpaintModels(m || []))
      .catch(() => setInpaintModels([]));
  }, []);

  // Mirror ModelPicker's fallback so this matches what actually runs.
  const selectedInpaintId = inpaintModels.some((m) => m.id === appSettings?.preferredModels?.inpaint && m.available)
    ? appSettings?.preferredModels?.inpaint
    : inpaintModels.find((m) => m.available)?.id;
  const selectedInpaint = inpaintModels.find((m) => m.id === selectedInpaintId);
  const isEngineFill = selectedInpaint?.params?.engine === 'comfy';
  // LoRAs here are Flux-architecture adapters; they will not load onto SDXL,
  // so the picker only appears when a Flux engine is selected.
  const isFluxSelected = selectedInpaint?.params?.fill_workflow === 'flux';
  const reconstructVariants = (
    (displayContainer.patchData?.reconstructVariants || []) as AiPatchResultVariant[]
  ).filter((variant) => variant?.id?.startsWith('attempt-') && variant?.color && variant?.mask);
  const activeReconstructVariantId =
    displayContainer.patchData?.reconstructActiveVariantId || reconstructVariants[0]?.id;
  const hasReconstructHistory = reconstructVariants.length > 1;

  const handleInpaintModelChange = (modelId: string) => {
    if (!appSettings) return;
    handleSettingsChange({
      ...appSettings,
      preferredModels: { ...(appSettings.preferredModels || {}), inpaint: modelId },
    });
  };
  const prevContainerId = useRef<string | null>(null);

  useEffect(() => {
    if (container) {
      setPrompt(container.prompt || '');
      const hasClippedMask = container.subMasks?.some((sm: SubMask) => sm.type === Mask.Clipped);
      setReconstructSinglePath(hasClippedMask && container.reconstructSinglePath !== false);
      setGenerateMode(!!container.generateMode);
      setContentScale(container.contentScale ?? 1.0);
      setMatchPhoto(container.matchPhoto ?? 0.8);
      setLoras(container.loras ?? []);
      setOlderModel(container.fillMethod === 'classic');
    }
  }, [container?.id]);

  // Generative AI is on by default whenever a generative model can run, as
  // in Lightroom; the switch is the user's word, and a selection remembers
  // what it was last filled with. Re-decided when the selection changes or
  // a model becomes available (the model list loads after the panel), so the
  // choice is never left stranded off once a model appears.
  const generativePossible = !!(isGenerativeAvailable || isEngineFill || aiReplace.ready);
  const prevGenerativePossible = useRef(generativePossible);
  useEffect(() => {
    if (!container) {
      prevContainerId.current = null;
      return;
    }
    const changed = container.id !== prevContainerId.current || generativePossible !== prevGenerativePossible.current;
    prevContainerId.current = container.id;
    prevGenerativePossible.current = generativePossible;
    if (!changed) return;
    const stored = container.fillMethod;
    if (stored === 'content-aware' || stored === 'fast') {
      setUseFastInpaint(true);
      setOffMethod(stored);
    } else if (!generativePossible) {
      setUseFastInpaint(true);
      setOffMethod(isQuickErasePatch ? 'fast' : 'content-aware');
    } else {
      // Quick-erase patches prefer the fast LaMa path.
      setUseFastInpaint(isQuickErasePatch && stored !== 'generative');
      setOffMethod(isQuickErasePatch ? 'fast' : 'content-aware');
    }
  }, [generativePossible, container, isQuickErasePatch]);

  const subMaskConfig = activeSubMask ? SUB_MASK_CONFIG[activeSubMask.type] || {} : {};
  const isAiMask =
    activeSubMask &&
    (activeSubMask.type === Mask.AiSubject ||
      activeSubMask.type === Mask.AiForeground ||
      activeSubMask.type === Mask.AiSky);

  const replaceMode = generateMode && !newEngine;

  const handleGenerateClick = () => {
    if (!container) {
      console.error('[ai] generate blocked: no active patch container');
      return;
    }
    // Enter in the prompt field gets here without the button.
    if (selectionNotReady) {
      console.error('[ai] generate blocked: selection not ready', container.id);
      return;
    }
    // A prompt or Replace always needs the generative model.
    const fillMethod: 'generative' | 'content-aware' | 'fast' | 'classic' =
      replaceMode || prompt.trim() || !useFastInpaint
        ? aiReplace.ready && olderModel
          ? 'classic'
          : 'generative'
        : offMethod;
    const generates = fillMethod === 'generative' || fillMethod === 'classic';
    updateContainer(container.id, {
      prompt,
      reconstructSinglePath,
      generateMode: replaceMode,
      contentScale,
      matchPhoto,
      loras,
      fillMethod,
    });
    // The single-path engine is a generative route: with Fast AI fill chosen
    // it would override LaMa and run the engine anyway.
    onGenerativeReplace(container.id, prompt, fillMethod === 'fast', generates && reconstructSinglePath, replaceMode, {
      contentScale,
      matchPhoto,
      loras,
      fillEngine: fillMethod === 'content-aware' || fillMethod === 'classic' ? fillMethod : undefined,
    });
  };

  const handleVariantClick = (variantId: string) => {
    if (!container) return;
    onSelectAiPatchVariant?.(container.id, variantId);
  };

  const handleToggleSection = (section: string) =>
    setCollapsibleState((prev: any) => ({ ...prev, [section]: !prev[section] }));

  // Nothing selected: what the picked tool does, until something is painted.
  if (!container) {
    return (
      <Text variant={TextVariants.small} className="block text-text-secondary">
        {t(`editor.ai.tools.${tool ?? 'remove'}Start`, { defaultValue: TOOL_START[(tool ?? 'remove') as RetouchTool] })}
      </Text>
    );
  }
  const isSky = (container as any)?.patchType === 'sky';
  // A fill: Remove's, or any older retouch made from a selection.
  const isFill = !isRepair && !isSky && tool !== 'enhance';
  const generative = replaceMode || !useFastInpaint;
  const simpleFill = newEngine && generative;
  const running = isGeneratingAi || displayContainer.isLoading;
  return (
    <div className="space-y-3" onClick={(e) => e.stopPropagation()}>
      <div className="flex items-center gap-2">
        <Text variant={TextVariants.heading} className="flex-1 truncate">
          {container.name}
        </Text>
        {(isGeneratingAi || container.isLoading) && <Loader2 size={14} className="animate-spin text-text-secondary" />}
      </div>
      {isRepair && (
        <div className="p-2 bg-bg-tertiary rounded-md">
          <Text variant={TextVariants.heading} className="mb-2">
            {t('editor.ai.settings.cloneTitle')}
          </Text>
          <Text variant={TextVariants.small} className="block text-text-secondary">
            {t('editor.ai.settings.cloneHint')}
          </Text>
          <HealSpotActions />
          <HealOverlayControl />
        </div>
      )}
      {(container as any)?.patchType === 'sky' && (
        <div className="p-2 bg-bg-tertiary rounded-md">
          <Text variant={TextVariants.heading} className="mb-2">
            {t('editor.ai.settings.skyTitle', { defaultValue: 'Replaced sky' })}
          </Text>
          <Text variant={TextVariants.small} className="block text-text-secondary">
            {t('editor.ai.settings.skyHint', {
              defaultValue: 'Made by Sky Replace. Hide or fade it here; to change the sky itself, open the Sky panel.',
            })}
          </Text>
        </div>
      )}
      {isFill && (
        <div className="space-y-3">
          {aiModelDownloadStatus && aiModelDownloadStatus.includes('Inpainting') && (
            <Text
              as="div"
              variant={TextVariants.small}
              color={TextColors.accent}
              weight={TextWeights.medium}
              className="p-3 bg-card-active rounded-md border border-surface flex items-center gap-3"
            >
              <Loader2 size={16} className="animate-spin shrink-0" />
              <div className="leading-relaxed">
                <Text variant={TextVariants.small}>{t('editor.ai.settings.downloading')}</Text>
                <span>{aiModelDownloadStatus}</span>
              </div>
            </Text>
          )}
          <Switch
            checked={generative}
            disabled={!generativePossible || replaceMode}
            label={t('editor.ai.settings.useGenerativeAi', { defaultValue: 'Use Generative AI' })}
            onChange={(on: boolean) => setUseFastInpaint(!on)}
            tooltip={
              !generativePossible
                ? t('editor.ai.settings.basicInpaintTooltipDisabled')
                : replaceMode
                  ? t('editor.ai.settings.generativeChosen', {
                      defaultValue: 'Replace selected content always generates.',
                    })
                  : t('editor.ai.settings.generativeTooltip', {
                      defaultValue:
                        'On: the AI model invents what belongs there, and can follow a prompt (Replace with…). Off: the fill is built from the photo itself.',
                    })
            }
          />
          {!generative && (
            <div className="flex gap-1.5">
              {(
                [
                  [
                    'content-aware',
                    t('editor.ai.settings.contentAware', { defaultValue: 'Content-Aware' }),
                    t('editor.ai.settings.contentAwareTooltip', {
                      defaultValue:
                        'Copies real texture from elsewhere in the photo, at full detail. Fast; Try Again gives another arrangement.',
                    }),
                  ],
                  [
                    'fast',
                    t('editor.ai.settings.fastFill', { defaultValue: 'Fast AI fill' }),
                    t('editor.ai.settings.fastFillTooltip', {
                      defaultValue: 'LaMa: a quick, smooth fill from the surrounding pixels.',
                    }),
                  ],
                ] as const
              ).map(([method, label, tip]) => (
                <button
                  key={method}
                  type="button"
                  disabled={isGeneratingAi || displayContainer.isLoading}
                  onClick={() => setOffMethod(method)}
                  data-tooltip={tip}
                  className={`flex-1 rounded-md px-2 py-1 text-xs font-medium transition-colors ${
                    offMethod === method
                      ? 'bg-accent text-button-text'
                      : 'bg-surface text-text-secondary hover:bg-card-active hover:text-text-primary'
                  } disabled:opacity-50`}
                >
                  {label}
                </button>
              ))}
            </div>
          )}
          <Text variant={TextVariants.small}>
            {simpleFill && prompt.trim()
              ? t('editor.ai.settings.replaceDesc', {
                  defaultValue:
                    'Takes away what you painted, then adds this to the scene in its light. Paint an area about the size it should be.',
                })
              : simpleFill
                ? t('editor.ai.settings.removeDesc', {
                    defaultValue:
                      'Takes away what you painted, with the shadow it casts there, and rebuilds what is behind it. Paint a reflection, or a shadow lying apart from it, too.',
                  })
                : isQuickErasePatch && (generative || offMethod === 'fast')
                  ? t('editor.ai.settings.quickEraseDesc')
                  : !generative && offMethod === 'content-aware'
                    ? t('editor.ai.settings.contentAwareDesc', {
                        defaultValue: 'Fill the selection with texture copied from the rest of the photo.',
                      })
                    : useFastInpaint
                      ? t('editor.ai.settings.fastInpaintDesc')
                      : t('editor.ai.settings.generativeDesc')}
          </Text>
          {simpleFill && (
            <Input
              className="w-full"
              disabled={running || !aiReplace.prompts}
              onChange={(e: any) => setPrompt(e.target.value)}
              onBlur={() => updateContainer(container.id, { prompt })}
              onKeyDown={(e: any) => {
                if (e.key === 'Enter') handleGenerateClick();
              }}
              placeholder={
                aiReplace.prompts
                  ? t('editor.ai.settings.replacePlaceholder', {
                      defaultValue: 'Or say what to put here',
                    })
                  : t('editor.ai.settings.replaceNeedsReader', {
                      defaultValue: 'Needs the prompt reader (Settings)',
                    })
              }
              type="text"
              value={prompt}
            />
          )}
          <Button
            className="w-full"
            disabled={
              isGeneratingAi ||
              displayContainer.isLoading ||
              displayContainer.subMasks.length === 0 ||
              selectionNotReady
            }
            onClick={handleGenerateClick}
          >
            {isGeneratingAi || displayContainer.isLoading ? (
              <Loader2 size={16} className="animate-spin" />
            ) : (
              <Send size={16} />
            )}
            <span className="ml-2">
              {isGeneratingAi || displayContainer.isLoading
                ? t('editor.ai.settings.generating')
                : simpleFill
                  ? prompt.trim()
                    ? t('editor.ai.settings.replaceButton', { defaultValue: 'Replace' })
                    : t('editor.ai.settings.removeButton', { defaultValue: 'Remove' })
                  : generateMode || prompt.trim()
                    ? 'Replace selection'
                    : isEngineFill
                      ? prompt.trim()
                        ? t('editor.ai.settings.generateWithAiButton')
                        : t('editor.ai.settings.inpaintSelectionButton')
                      : useFastInpaint
                        ? t('editor.ai.settings.inpaintSelectionButton')
                        : t('editor.ai.settings.generateWithAiButton')}
            </span>
          </Button>
          {simpleFill && running && replaceProgress && (
            <div className="flex items-center gap-2">
              <div className="flex-1 min-w-0">
                <Text variant={TextVariants.small} className="block text-text-secondary">
                  {replaceProgress.stage === 'installing'
                    ? t('editor.ai.settings.replaceInstalling', {
                        defaultValue: 'Setting up (once, about 60 MB)…',
                      })
                    : replaceProgress.stage === 'starting'
                      ? t('editor.ai.settings.replaceStarting', { defaultValue: 'Loading the model…' })
                      : t('editor.ai.settings.replacePainting', { defaultValue: 'Painting…' })}
                </Text>
                <div className="mt-1 h-1 rounded-full bg-surface overflow-hidden">
                  <div
                    className="h-full bg-accent transition-[width] duration-500"
                    style={{ width: `${Math.round(Math.max(0.03, replaceProgress.at) * 100)}%` }}
                  />
                </div>
              </div>
              <button
                type="button"
                className="text-xs px-2 py-1 rounded-md bg-surface text-text-secondary hover:text-text-primary transition-colors"
                onClick={() => invoke(Invokes.CancelAiReplace)}
              >
                {t('editor.ai.settings.replaceCancel', { defaultValue: 'Cancel' })}
              </button>
            </div>
          )}
          {selectionNotReady && !isGeneratingAi && !displayContainer.isLoading && (
            <Text variant={TextVariants.small} className="block mt-2 text-text-secondary">
              {selectionNotReadyReason}
            </Text>
          )}
          {!selectionNotReady && selectionChanged && displayContainer.patchData && (
            <Text variant={TextVariants.small} className="block mt-2 text-text-secondary">
              {t('editor.ai.settings.selectionChanged', {
                defaultValue: 'The selection has changed since this was made. Run it again to update it.',
              })}
            </Text>
          )}
          {!generateMode &&
            !prompt.trim() &&
            !selectionChanged &&
            displayContainer.needsPromptReason !== undefined &&
            !displayContainer.patchData && (
              <Text variant={TextVariants.small} className="block mt-2 text-text-secondary">
                Only {displayContainer.needsPromptReason}% of the area around this selection has usable detail, so there
                is nothing to rebuild from. Describe what should be here and run it again.
              </Text>
            )}
          {(displayContainer.patchData?.replacementRunId ||
            displayContainer.patchData?.reconstructActiveKind === 'context-replace') && (
            <ReplacementBlendControls
              key={`${displayContainer.id}-${displayContainer.patchData?.replacementRunId ?? displayContainer.patchData?.reconstructDebugRunId}`}
              patch={displayContainer}
              disabled={isGeneratingAi || displayContainer.isLoading}
              onApply={onReblendReplacement}
            />
          )}
          {displayContainer.patchData && onAdjustFillArea && (
            <>
              <button
                className="w-full mt-2 px-3 py-2 bg-bg-primary text-text-secondary rounded-md hover:text-text-primary transition-colors text-sm"
                onClick={() => container && onAdjustFillArea(container.id)}
              >
                Adjust this area
              </button>
              <Text variant={TextVariants.small} className="block mt-1 text-text-secondary">
                Adds a mask over the filled area so you can set its exposure, colour and contrast by eye in the Masks
                panel.
              </Text>
            </>
          )}
        </div>
      )}
      {container?.patchData && (
        <div className="p-2 bg-bg-tertiary rounded-md">
          <Text variant={TextVariants.heading} className="mb-2">
            {t('editor.ai.settings.resultBlendTitle')}
          </Text>
          {hasReconstructHistory && (
            <div className="mb-3 space-y-2">
              <div className="flex items-center justify-between gap-2">
                <Text variant={TextVariants.small} weight={TextWeights.medium}>
                  Attempts
                </Text>
              </div>
              <div className="flex flex-wrap gap-1.5">
                {reconstructVariants.map((variant) => {
                  const isCurrent = variant.id === activeReconstructVariantId;
                  return (
                    <button
                      key={variant.id}
                      type="button"
                      disabled={isGeneratingAi || displayContainer.isLoading}
                      onClick={() => handleVariantClick(variant.id)}
                      className={`min-w-0 rounded-md px-2 py-1 text-xs font-medium transition-colors ${
                        isCurrent
                          ? 'bg-accent text-button-text'
                          : 'bg-surface text-text-secondary hover:bg-card-active hover:text-text-primary'
                      } disabled:opacity-50`}
                      data-tooltip={variant.debugDir ? `Debug: ${variant.debugDir}` : variant.prompt || variant.label}
                    >
                      <span className="block max-w-24 truncate">{variant.label}</span>
                    </button>
                  );
                })}
              </div>
            </div>
          )}
          {displayContainer.patchData?.reconstructVariants && (
            <div className="mb-3">
              <Button
                className="w-full bg-surface text-text-primary text-sm py-1.5"
                disabled={
                  isGeneratingAi ||
                  displayContainer.isLoading ||
                  displayContainer.subMasks.length === 0 ||
                  selectionNotReady
                }
                onClick={handleGenerateClick}
                title="Generate one more attempt"
              >
                {isGeneratingAi || displayContainer.isLoading ? (
                  <Loader2 size={15} className="animate-spin" />
                ) : (
                  <RotateCcw size={15} />
                )}
                <span>Try Again</span>
              </Button>
            </div>
          )}
          <Slider
            label={t('editor.ai.settings.resultFeather')}
            min={0}
            max={100}
            step={1}
            defaultValue={0}
            value={(container as any).feather ?? 0}
            onChange={(e: any) => updateContainer(container.id, { feather: Number(e.target.value) })}
            fillOrigin="min"
          />
          <Slider
            label={t('editor.ai.settings.resultOpacity')}
            min={0}
            max={100}
            step={1}
            defaultValue={100}
            value={(container as any).opacity ?? 100}
            onChange={(e: any) => updateContainer(container.id, { opacity: Number(e.target.value) })}
            fillOrigin="min"
          />
        </div>
      )}
      {isFill && (
        <CollapsibleSection
          title={
            aiReplace.ready
              ? t('editor.ai.settings.olderModels', { defaultValue: 'Older fill models' })
              : t('editor.ai.settings.replaceWith', { defaultValue: 'Replace with…' })
          }
          isOpen={collapsibleState.generative}
          onToggle={() => handleToggleSection('generative')}
          canToggleVisibility={false}
          isContentVisible={true}
        >
          {aiReplace.ready && (
            <div className="pt-2">
              <Switch
                checked={olderModel}
                disabled={running}
                label={t('editor.ai.settings.useOlderModel', { defaultValue: 'Use an older model' })}
                onChange={setOlderModel}
                tooltip={t('editor.ai.settings.useOlderModelTooltip', {
                  defaultValue: 'FLUX.1 Fill or SDXL, with LoRAs. Slower, and more likely to paint something new.',
                })}
              />
            </div>
          )}
          {!newEngine && (
            <div className="space-y-3 pt-2">
              <div className="mb-3">
                <Text variant={TextVariants.small} weight={TextWeights.medium} className="mb-1 block">
                  {t('modelRegistry.model')}
                </Text>
                <ModelPicker
                  taskType={ModelTaskType.Inpaint}
                  value={appSettings?.preferredModels?.inpaint ?? null}
                  onChange={handleInpaintModelChange}
                />
              </div>
              <div className="mt-3">
                <Switch
                  checked={generateMode}
                  disabled={isGeneratingAi || displayContainer.isLoading}
                  label="Replace selected content"
                  onChange={setGenerateMode}
                  tooltip="Generate a replacement using the selection and surrounding scene. Leave the prompt blank for automatic content, or describe what should replace the selection. Turn off and clear the prompt for fast texture repair."
                />
              </div>
              {generateMode && (
                <div className="mt-3 p-2 bg-bg-tertiary rounded-md">
                  <Text variant={TextVariants.small} className="block text-text-secondary mt-1">
                    The model sees your selection with surrounding scene context and replaces it in one pass. Describe
                    the new content, or leave the prompt blank for an automatic fill. Lighting and perspective come from
                    the photo; only the selected area is applied.
                  </Text>
                </div>
              )}
              {isFluxSelected && (
                <div className="mt-3 p-2 bg-bg-tertiary rounded-md">
                  <div className="flex items-center justify-between mb-1">
                    <Text variant={TextVariants.heading}>LoRAs</Text>
                    <button
                      className="text-xs px-2 py-1 rounded-md bg-bg-primary text-text-secondary hover:text-text-primary transition-colors"
                      onClick={refreshLoras}
                      title="Re-read the loras folder"
                    >
                      Refresh
                    </button>
                  </div>
                  <Text variant={TextVariants.small} className="mb-2 block text-text-secondary">
                    Flux only. Each one nudges the model's style; strength 0.5–0.8 is usually plenty.
                  </Text>
                  {availableLoras.length === 0 && (
                    <Text variant={TextVariants.small} className="block text-text-secondary">
                      None installed. Drop <code>.safetensors</code> files into{' '}
                      <span className="break-all">{loraFolder || 'the engine models/loras folder'}</span> and switch the
                      model picker away and back to refresh.
                    </Text>
                  )}
                  {availableLoras.map((name: string) => {
                    const active = loras.find((l) => l.name === name);
                    return (
                      <div key={name} className="mb-2">
                        <Switch
                          checked={!!active}
                          disabled={isGeneratingAi || displayContainer.isLoading}
                          label={name.replace(/\.(safetensors|ckpt|pt)$/i, '')}
                          onChange={(on: boolean) =>
                            setLoras((prev) =>
                              on ? [...prev, { name, strength: 0.8 }] : prev.filter((l) => l.name !== name),
                            )
                          }
                        />
                        {active && (
                          <Slider
                            label="Strength"
                            min={0}
                            max={150}
                            step={5}
                            defaultValue={80}
                            value={Math.round(active.strength * 100)}
                            onChange={(e: any) =>
                              setLoras((prev) =>
                                prev.map((l) =>
                                  l.name === name ? { ...l, strength: Number(e.target.value) / 100 } : l,
                                ),
                              )
                            }
                            onDragStateChange={(dragging: boolean) => {
                              if (dragging) {
                                loraDrag.current = true;
                                return;
                              }
                              if (!loraDrag.current) return;
                              loraDrag.current = false;
                              if (container) updateContainer(container.id, { loras });
                            }}
                            suffix="%"
                          />
                        )}
                      </div>
                    );
                  })}
                </div>
              )}
              {isReconstructPatch && !generateMode && !prompt.trim() && (
                <div className="mt-3">
                  <Switch
                    checked={reconstructSinglePath}
                    disabled={isGeneratingAi || displayContainer.isLoading}
                    label="Single path test"
                    onChange={setReconstructSinglePath}
                    tooltip="Experimental: run this Reconstruct selection as one prompt-conditioned engine pass, without fast cleanup or fallback substitution."
                  />
                </div>
              )}
              <AnimatePresence>
                {(generateMode || isEngineFill || !useFastInpaint) && (
                  <motion.div
                    animate={{ opacity: 1, height: 'auto', marginTop: '0.75rem' }}
                    className="overflow-hidden"
                    exit={{ opacity: 0, height: 0, marginTop: 0 }}
                    initial={{ opacity: 0, height: 0, marginTop: 0 }}
                    transition={{ duration: 0.2 }}
                  >
                    <div className="flex items-center gap-2">
                      <Input
                        className="grow"
                        disabled={isGeneratingAi || displayContainer.isLoading}
                        onChange={(e: any) => {
                          setPrompt(e.target.value);
                        }}
                        onBlur={() => isActive && updateContainer(container.id, { prompt })}
                        onKeyDown={(e: any) => {
                          if (e.key === 'Enter') handleGenerateClick();
                        }}
                        placeholder={
                          generateMode
                            ? 'Optional: blue sky with soft clouds, a red linen shirt…'
                            : t('editor.ai.settings.placeholder')
                        }
                        type="text"
                        value={prompt}
                      />
                    </div>
                  </motion.div>
                )}
              </AnimatePresence>
            </div>
          )}
        </CollapsibleSection>
      )}
      {!isRepair && !isSky && (
        <>
          <CollapsibleSection
            title={t('editor.ai.settings.spotEnhanceTitle')}
            isOpen={tool === 'enhance' || collapsibleState.spotEnhance}
            onToggle={() => handleToggleSection('spotEnhance')}
            canToggleVisibility={false}
            isContentVisible={true}
          >
            <div className="space-y-4 pt-2">
              <Text variant={TextVariants.small}>{t('editor.ai.settings.spotEnhanceDesc')}</Text>
              <div>
                <Text variant={TextVariants.small} weight={TextWeights.medium} className="mb-1 block">
                  {t('editor.ai.settings.spotEnhanceMode')}
                </Text>
                <Dropdown
                  options={[
                    { label: t('editor.ai.settings.spotSharpen'), value: 'upscale' },
                    { label: t('settings.processing.aiModels.deblur'), value: 'deblur' },
                    { label: t('settings.processing.aiModels.restore'), value: 'restore' },
                  ]}
                  value={spotTask}
                  onChange={(v: any) => setSpotTask(v)}
                />
              </div>
              <div>
                <Text variant={TextVariants.small} weight={TextWeights.medium} className="mb-1 block">
                  {t('modelRegistry.model')}
                </Text>
                <ModelPicker
                  taskType={
                    spotTask === 'deblur'
                      ? ModelTaskType.Deblur
                      : spotTask === 'restore'
                        ? ModelTaskType.Restore
                        : ModelTaskType.Upscale
                  }
                  value={appSettings?.preferredModels?.[spotTask] ?? null}
                  onChange={(modelId: string) => {
                    if (!appSettings) return;
                    handleSettingsChange({
                      ...appSettings,
                      preferredModels: { ...(appSettings.preferredModels || {}), [spotTask]: modelId },
                    });
                  }}
                />
              </div>
              <Slider
                label={t('modals.enhance.strengthLabel')}
                value={spotStrength}
                min={10}
                max={100}
                step={5}
                defaultValue={70}
                onChange={(e: any) => setSpotStrength(Number(e.target.value))}
              />
              <Slider
                label={t('modals.enhance.textureLabel')}
                value={spotTexture}
                min={0}
                max={100}
                step={5}
                defaultValue={40}
                onChange={(e: any) => setSpotTexture(Number(e.target.value))}
              />
              <Slider
                label={t('modals.enhance.grainLabel')}
                value={spotGrain}
                min={0}
                max={100}
                step={5}
                defaultValue={50}
                onChange={(e: any) => setSpotGrain(Number(e.target.value))}
              />
              <Button
                className="w-full"
                disabled={
                  isGeneratingAi ||
                  displayContainer.isLoading ||
                  displayContainer.subMasks.length === 0 ||
                  selectionNotReady
                }
                onClick={() =>
                  container &&
                  onSpotEnhance(container.id, spotTask, spotStrength / 100, spotTexture / 100, spotGrain / 100)
                }
              >
                {isGeneratingAi || displayContainer.isLoading ? (
                  <Loader2 size={16} className="animate-spin" />
                ) : (
                  <Sparkles size={16} />
                )}
                <span className="ml-2">
                  {isGeneratingAi || displayContainer.isLoading
                    ? t('editor.ai.settings.generating')
                    : t('editor.ai.settings.spotEnhanceButton')}
                </span>
              </Button>
              {selectionNotReady && !isGeneratingAi && !displayContainer.isLoading && (
                <Text variant={TextVariants.small} className="block text-text-secondary">
                  {selectionNotReadyReason}
                </Text>
              )}
            </div>
          </CollapsibleSection>
        </>
      )}
      {!isRepair && (
        <>
          <CollapsibleSection
            title={
              isComponentMode
                ? t('editor.ai.settings.componentPropertiesTitle', { name: getSubMaskName(activeSubMask) })
                : t('editor.ai.settings.selectionPropertiesTitle')
            }
            isOpen={collapsibleState.properties}
            onToggle={() => handleToggleSection('properties')}
            canToggleVisibility={false}
            isContentVisible={true}
          >
            <div className="space-y-4 pt-2">
              <Switch
                checked={!!(isComponentMode ? activeSubMask.invert : displayContainer.invert)}
                label={
                  isComponentMode ? t('editor.ai.settings.invertComponent') : t('editor.ai.settings.invertSelection')
                }
                onChange={(v) =>
                  isComponentMode
                    ? updateSubMask(activeSubMask.id, { invert: v })
                    : updateContainer(container.id, { invert: v })
                }
              />
              {isComponentMode && (
                <>
                  {(activeSubMask.type === Mask.AiSubject || activeSubMask.type === Mask.AiPaint) && (
                    <SubjectSelectionControls
                      parameters={activeSubMask.parameters}
                      paint={activeSubMask.type === Mask.AiPaint}
                      onChange={(parameters) => updateSubMask(activeSubMask.id, { parameters })}
                    />
                  )}
                  {activeSubMask.type === Mask.Color && (
                    <ColorSampleControls
                      parameters={activeSubMask.parameters}
                      onChange={(changes) =>
                        updateSubMask(activeSubMask.id, {
                          parameters: { ...activeSubMask.parameters, ...changes },
                        })
                      }
                      showSwatches
                    />
                  )}
                  {isAiMask && aiModelDownloadStatus && (
                    <Text
                      as="div"
                      variant={TextVariants.small}
                      color={TextColors.accent}
                      weight={TextWeights.medium}
                      className="p-3 bg-card-active rounded-md border border-surface flex items-center gap-3"
                    >
                      <Loader2 size={16} className="animate-spin shrink-0" />
                      <div className="leading-relaxed">
                        <Text variant={TextVariants.small}>{t('editor.ai.settings.aiModelDownloading')}</Text>
                        <span>{aiModelDownloadStatus}</span>
                      </div>
                    </Text>
                  )}
                  {subMaskConfig.parameters?.map((param: any) => (
                    <Slider
                      key={param.key}
                      label={t(('editor.ai.params.' + param.key) as any)}
                      min={param.min}
                      max={param.max}
                      step={param.step}
                      defaultValue={param.defaultValue}
                      value={(activeSubMask.parameters[param.key] || 0) * (param.multiplier || 1)}
                      onChange={(e: any) =>
                        updateSubMask(activeSubMask.id, {
                          parameters: {
                            ...activeSubMask.parameters,
                            [param.key]: parseFloat(e.target.value) / (param.multiplier || 1),
                          },
                        })
                      }
                      {...(param.key !== 'grow' && { fillOrigin: 'min' })}
                    />
                  ))}
                </>
              )}
            </div>
          </CollapsibleSection>
        </>
      )}
    </div>
  );
}
