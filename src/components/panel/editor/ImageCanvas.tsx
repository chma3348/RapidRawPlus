import { useState, useEffect, useRef, useCallback, memo, useMemo } from 'react';
import ReactCrop from 'react-image-crop';
import 'react-image-crop/dist/ReactCrop.css';
import { Stage, Layer, Ellipse, Line, Transformer, Group, Circle, Rect, Shape, Arrow } from 'react-konva';
import { PercentCrop, Crop } from 'react-image-crop';
import PickerLoupe from './PickerLoupe';
import { Adjustments, AiPatch, Coord, MaskContainer } from '../../../utils/adjustments';
import { addColorSample, ColorSample, Mask, SubMask, SubMaskMode, ToolType } from '../right/Masks';
import { AppSettings, BrushSettings, SelectedImage } from '../../ui/AppProperties';
import { RenderSize } from '../../../hooks/useImageRenderSize';
import type { OverlayMode } from '../right/CropPanel';
import CompositionOverlays from './overlays/CompositionOverlays';
import { healLines, useHealSelection, type HealLine, type Offset } from '../../../store/useHealSelection';
import type { KonvaEventObject, Node as KonvaNode } from 'konva/lib/Node';
import type { Stage as KonvaStage } from 'konva/lib/Stage';
import type { Context as KonvaContext } from 'konva/lib/Context';
import SkyBrushLayer from './SkyBrushLayer';
import type { SkyBrush } from '../../../store/useEditorStore';

/** One heal or clone stroke as the canvas draws it, in display pixels. */
interface HealSpot {
  key: string;
  subMaskId: string;
  lineIndex: number;
  patchId: string;
  /** Where the pin sits: the stroke's point nearest its centroid. */
  cx: number;
  cy: number;
  /** The stroke as painted, flattened for a Konva Line. */
  points: number[];
  /** The brush's diameter. */
  width: number;
  offset: Offset;
  /** The source offset as stored, in image pixels. */
  imageOffset: Offset;
  /** Painted to fit: there is no source to show or drag. */
  painted: boolean;
  scale: number;
}

/**
 * The selected spot's outline as last cut, kept while the stroke and the
 * zoom stay the same: the layer redraws on every brush-cursor move, and the
 * stroke and its source share the one picture, only placed apart.
 */
let healOutlineCache: {
  points: number[];
  width: number;
  px: number;
  matrix: string;
  canvas: HTMLCanvasElement;
} | null = null;

// Past this many device pixels a stroke is cut afresh each draw, kept to the
// part on the canvas, rather than held whole.
const HEAL_OUTLINE_CACHE_AREA = 2048 * 2048;

/** Strokes a brush stroke as an outline onto a scratch canvas. */
const cutHealOutline = (
  canvas: HTMLCanvasElement,
  transform: [number, number, number, number, number, number],
  points: number[],
  width: number,
  px: number,
) => {
  const sctx = canvas.getContext('2d');
  if (!sctx) return;
  sctx.setTransform(...transform);
  sctx.lineCap = 'round';
  sctx.lineJoin = 'round';
  const stroke = (lineWidth: number, color: string, erase = false) => {
    if (lineWidth <= 0) return;
    sctx.globalCompositeOperation = erase ? 'destination-out' : 'source-over';
    sctx.strokeStyle = color;
    sctx.lineWidth = lineWidth;
    sctx.beginPath();
    sctx.moveTo(points[0], points[1]);
    for (let i = 2; i < points.length; i += 2) sctx.lineTo(points[i], points[i + 1]);
    sctx.stroke();
  };
  stroke(width + 5 * px, 'rgba(15,23,42,0.7)');
  stroke(width + 3 * px, '#f8fafc');
  stroke(width, '#000', true);
  stroke(width, 'rgba(15,23,42,0.45)');
  stroke(width - 2 * px, '#000', true);
};

/**
 * Draws a brush stroke as an outline only, Lightroom's look for the
 * selected spot: a white edge with a thin dark rim either side, and the
 * inside left clear so the repair shows through. The outline is cut out on
 * a scratch canvas (erasing on the layer itself would erase what lies
 * under it), then copied in. `px` is one screen pixel in the shape's units.
 */
const drawHealOutline = (context: KonvaContext, points: number[], width: number, px: number, alpha: number) => {
  const ctx = context._context;
  const m = ctx.getTransform();
  const pad = width / 2 + 4 * px;
  let minX = Infinity;
  let minY = Infinity;
  let maxX = -Infinity;
  let maxY = -Infinity;
  for (let i = 0; i < points.length; i += 2) {
    minX = Math.min(minX, points[i]);
    maxX = Math.max(maxX, points[i]);
    minY = Math.min(minY, points[i + 1]);
    maxY = Math.max(maxY, points[i + 1]);
  }
  // The stroke's box in device pixels, relative to the shape's origin.
  const corners = [
    [minX - pad, minY - pad],
    [maxX + pad, minY - pad],
    [minX - pad, maxY + pad],
    [maxX + pad, maxY + pad],
  ].map(([x, y]) => [m.a * x + m.c * y, m.b * x + m.d * y]);
  const relLeft = Math.floor(Math.min(...corners.map((c) => c[0])));
  const relTop = Math.floor(Math.min(...corners.map((c) => c[1])));
  const relRight = Math.ceil(Math.max(...corners.map((c) => c[0])));
  const relBottom = Math.ceil(Math.max(...corners.map((c) => c[1])));
  const originX = Math.round(m.e);
  const originY = Math.round(m.f);

  let picture: HTMLCanvasElement;
  let left: number;
  let top: number;
  if ((relRight - relLeft) * (relBottom - relTop) <= HEAL_OUTLINE_CACHE_AREA) {
    const matrix = `${m.a},${m.b},${m.c},${m.d}`;
    let cache = healOutlineCache;
    if (!cache || cache.points !== points || cache.width !== width || cache.px !== px || cache.matrix !== matrix) {
      const canvas = cache?.canvas ?? document.createElement('canvas');
      canvas.width = Math.max(1, relRight - relLeft);
      canvas.height = Math.max(1, relBottom - relTop);
      cutHealOutline(canvas, [m.a, m.b, m.c, m.d, -relLeft, -relTop], points, width, px);
      cache = { points, width, px, matrix, canvas };
      healOutlineCache = cache;
    }
    picture = cache.canvas;
    left = originX + relLeft;
    top = originY + relTop;
  } else {
    // Too big to hold: cut just the part on the canvas, every draw.
    left = Math.max(0, originX + relLeft);
    top = Math.max(0, originY + relTop);
    const right = Math.min(ctx.canvas.width, originX + relRight);
    const bottom = Math.min(ctx.canvas.height, originY + relBottom);
    if (right <= left || bottom <= top) return;
    picture = document.createElement('canvas');
    picture.width = right - left;
    picture.height = bottom - top;
    cutHealOutline(picture, [m.a, m.b, m.c, m.d, originX - left, originY - top], points, width, px);
  }

  ctx.save();
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  ctx.globalAlpha *= alpha;
  ctx.drawImage(picture, left, top);
  ctx.restore();
};

/** What of a heal spot the pointer is over. */
type HealPart = 'pin' | 'spot' | 'source' | 'delete';

/** Screen pixels from a pin within which a press picks it. */
const HEAL_PIN_REACH = 10;

/**
 * A spot's pin, the same size on screen at any zoom (`px` is one screen
 * pixel): a faint ring, brighter under the pointer, filled when selected.
 * Pins never take the pointer themselves; the canvas picks the nearest.
 */
const HealPin = ({ x, y, px, state }: { x: number; y: number; px: number; state: 'idle' | 'hover' | 'selected' }) =>
  state === 'selected' ? (
    <Group x={x} y={y} listening={false}>
      <Circle radius={6.25 * px} stroke="rgba(15,23,42,0.7)" strokeWidth={px} perfectDrawEnabled={false} />
      <Circle radius={5 * px} fill="#38bdf8" stroke="#f8fafc" strokeWidth={1.5 * px} perfectDrawEnabled={false} />
    </Group>
  ) : (
    <Group x={x} y={y} listening={false}>
      <Circle
        radius={4 * px}
        stroke={state === 'hover' ? 'rgba(15,23,42,0.8)' : 'rgba(15,23,42,0.5)'}
        strokeWidth={3.5 * px}
        perfectDrawEnabled={false}
      />
      <Circle
        radius={4 * px}
        fill={state === 'hover' ? 'rgba(248,250,252,0.35)' : undefined}
        stroke={state === 'hover' ? '#ffffff' : 'rgba(248,250,252,0.75)'}
        strokeWidth={1.75 * px}
        perfectDrawEnabled={false}
      />
    </Group>
  );

/**
 * The selected spot: its stroke and its source drawn as outlines, an arrow
 * from the one to the other, its pin, and a small delete badge beside the
 * pin. Under them sit invisible copies of both strokes, named so a press
 * on either can drag it (see pickHealTarget); they stay live when the
 * outlines are hidden, so the selected spot can still be found by hovering.
 */
const HealSelectedSpot = ({
  spot,
  drag,
  px,
  showOutline,
  onDelete,
}: {
  spot: HealSpot;
  drag: { part: 'spot' | 'source'; dx: number; dy: number } | null;
  px: number;
  showOutline: boolean;
  onDelete(): void;
}) => {
  // Dragging the spot carries its source along (the source is an offset
  // from it); dragging the source moves only the source.
  const spotDx = drag?.part === 'spot' ? drag.dx : 0;
  const spotDy = drag?.part === 'spot' ? drag.dy : 0;
  const sourceX = spot.offset.x + (drag ? drag.dx : 0);
  const sourceY = spot.offset.y + (drag ? drag.dy : 0);
  const cx = spot.cx + spotDx;
  const cy = spot.cy + spotDy;
  const sx = spot.cx + sourceX;
  const sy = spot.cy + sourceY;
  const length = Math.hypot(sx - cx, sy - cy);
  const ux = length > 0 ? (sx - cx) / length : 0;
  const uy = length > 0 ? (sy - cy) / length : 0;
  const hitLine = {
    points: spot.points,
    // Seen by the hit canvas only.
    stroke: 'rgba(0,0,0,0.001)',
    strokeWidth: spot.width,
    lineCap: 'round' as const,
    lineJoin: 'round' as const,
    perfectDrawEnabled: false,
  };
  return (
    <Group>
      {!spot.painted && <Line {...hitLine} name="heal-source" x={sourceX} y={sourceY} />}
      <Line {...hitLine} name="heal-spot" x={spotDx} y={spotDy} />
      {showOutline && (
        <>
          {!spot.painted && (
            <Shape
              x={sourceX}
              y={sourceY}
              listening={false}
              sceneFunc={(context) => drawHealOutline(context, spot.points, spot.width, px, 0.6)}
            />
          )}
          <Shape
            x={spotDx}
            y={spotDy}
            listening={false}
            sceneFunc={(context) => drawHealOutline(context, spot.points, spot.width, px, 1)}
          />
          {!spot.painted && length > 16 * px && (
            <>
              <Line
                points={[cx + ux * 8 * px, cy + uy * 8 * px, sx, sy]}
                stroke="rgba(15,23,42,0.55)"
                strokeWidth={3 * px}
                lineCap="round"
                listening={false}
              />
              <Arrow
                points={[cx + ux * 8 * px, cy + uy * 8 * px, sx, sy]}
                stroke="#f8fafc"
                fill="#f8fafc"
                strokeWidth={1.25 * px}
                pointerLength={6 * px}
                pointerWidth={6 * px}
                listening={false}
              />
            </>
          )}
          <HealPin x={cx} y={cy} px={px} state="selected" />
          <Group
            x={cx + 13 * px}
            y={cy - 13 * px}
            // Delete on mousedown, not click: Konva only synthesises a click
            // when press and release land on the same node, and the hover
            // state changing in between re-renders it, so the click never
            // arrived and the x did nothing.
            onMouseDown={(e: KonvaEventObject<MouseEvent>) => {
              e.cancelBubble = true;
              onDelete();
            }}
          >
            {/* Invisible hit pad: the visible badge is small. */}
            <Circle name="heal-delete" radius={9 * px} fill="rgba(0,0,0,0.01)" />
            <Circle name="heal-delete" radius={6.5 * px} fill="#0f172a" stroke="#f8fafc" strokeWidth={1.25 * px} />
            <Line
              points={[-2.25 * px, -2.25 * px, 2.25 * px, 2.25 * px]}
              stroke="#f8fafc"
              strokeWidth={1.25 * px}
              listening={false}
            />
            <Line
              points={[2.25 * px, -2.25 * px, -2.25 * px, 2.25 * px]}
              stroke="#f8fafc"
              strokeWidth={1.25 * px}
              listening={false}
            />
          </Group>
        </>
      )}
    </Group>
  );
};

interface CursorPreview {
  visible: boolean;
  x: number;
  y: number;
}

interface DrawnLine {
  brushSize: number;
  feather?: number;
  flow?: number;
  points: Array<Coord>;
  tool: ToolType;
}

interface ImageCanvasProps {
  appSettings: AppSettings | null;
  activeAiPatchContainerId: string | null;
  activeAiSubMaskId: string | null;
  activeMaskContainerId: string | null;
  activeMaskId: string | null;
  adjustments: Adjustments;
  brushSettings: BrushSettings | null;
  crop: Crop | null;
  finalPreviewUrl: string | null;
  handleCropComplete(c: Crop, cp: PercentCrop): void;
  imageRenderSize: RenderSize;
  isAiEditing: boolean;
  isCropping: boolean;
  isMaskHighlightHidden: boolean;
  isMasking: boolean;
  isSliderDragging: boolean;
  isStraightenActive: boolean;
  isRotationActive?: boolean;
  // Sky Replace open: the detected sky shows in red, as AI masks do.
  isSkyEditing?: boolean;
  // Sky Replace: dragging on the photo moves the sky (see useEditorStore).
  skyDrag?: ((dx: number, dy: number, done: boolean) => void) | null;
  // Sky Replace's brush is on: dragging paints the sky mask instead.
  skyBrush?: SkyBrush | null;
  maskOverlayUrl: string | null;
  onGenerateAiMask(id: string | null, start: Coord, end: Coord, exclude?: boolean): void;
  onGenerateAiPaintMask?(id: string | null, lines: any[]): void;
  onLiveMaskPreview?: (previewMaskDef: any) => void;
  onQuickErase(subMaskId: string | null, startPoint: Coord, endpoint: Coord): void;
  onSelectAiSubMask(id: string | null): void;
  onSelectMask(id: string | null): void;
  onStraighten(val: number): void;
  selectedImage: SelectedImage;
  setCrop(crop: Crop, perfentCrop: PercentCrop): void;
  setIsMaskHovered(isHovered: boolean): void;
  setIsMaskTouchInteracting(isInteracting: boolean): void;
  showOriginal: boolean;
  transformedOriginalUrl: string | null;
  uncroppedAdjustedPreviewUrl: string | null;
  updateSubMask(id: string | null, subMask: Partial<SubMask>): void;
  interactivePatch?: { url: string; normX: number; normY: number; normW: number; normH: number } | null;
  /** Zoomed in: the region on screen at full detail, over the preview. */
  zoomTile?: { url: string; normX: number; normY: number; normW: number; normH: number } | null;
  isWbPickerActive?: boolean;
  onWbPicked?: () => void;
  isMixerPickerActive?: boolean;
  onMixerBandPicked?: (hsv: [number, number, number]) => void;
  setAdjustments(fn: (prev: Adjustments) => Adjustments): void;
  overlayMode?: OverlayMode;
  overlayRotation?: number;
  cursorStyle: string;
  isMaxZoom?: boolean;
  liveRotation?: number | null;
  transformState: { scale: number; positionX: number; positionY: number };
  hasRenderedFirstFrame: boolean;
}

interface MaskOverlay {
  adjustments: Adjustments;
  imageHeight: number;
  imageWidth: number;
  onMaskInteractionEnd(): void;
  onMaskInteractionStart(event?: any): void;
  isToolActive: boolean;
  isSelected: boolean;
  onMaskMouseEnter(): void;
  onMaskMouseLeave(): void;
  onPreviewUpdate?(id: string, subMask: Partial<SubMask>): void;
  onSelect(): void;
  onUpdate(id: string, subMask: Partial<SubMask>): void;
  scale: number;
  subMask: SubMask;
  offsetX: number;
  offsetY: number;
  stageScale: number;
}

const getEdgeFadeStyle = (fadeDistancePx: number = 128): React.CSSProperties => ({
  WebkitMaskImage: `
    linear-gradient(to right, transparent, black ${fadeDistancePx}px, black calc(100% - ${fadeDistancePx}px), transparent),
    linear-gradient(to bottom, transparent, black ${fadeDistancePx}px, black calc(100% - ${fadeDistancePx}px), transparent)
  `,
  WebkitMaskComposite: 'source-in',
  maskImage: `
    linear-gradient(to right, transparent, black ${fadeDistancePx}px, black calc(100% - ${fadeDistancePx}px), transparent),
    linear-gradient(to bottom, transparent, black ${fadeDistancePx}px, black calc(100% - ${fadeDistancePx}px), transparent)
  `,
  maskComposite: 'intersect',
});

const OptimizedBrushLine = memo(
  ({ line, scale, cropX, cropY }: { line: DrawnLine; scale: number; cropX: number; cropY: number }) => {
    const flattenedPoints = useMemo(() => {
      const pts = new Float32Array(line.points.length * 2);
      for (let i = 0; i < line.points.length; i++) {
        pts[i * 2] = (line.points[i].x - cropX) * scale;
        pts[i * 2 + 1] = (line.points[i].y - cropY) * scale;
      }
      return Array.from(pts);
    }, [line.points, scale, cropX, cropY]);

    return (
      <Line
        hitStrokeWidth={line.brushSize * scale}
        lineCap="round"
        lineJoin="round"
        points={flattenedPoints}
        stroke="transparent"
        strokeScaleEnabled={false}
        perfectDrawEnabled={false}
        shadowForStrokeEnabled={false}
      />
    );
  },
);

const MaskOverlay = memo(
  ({
    adjustments,
    imageHeight,
    imageWidth,
    onMaskInteractionEnd,
    onMaskInteractionStart,
    isToolActive,
    isSelected,
    onMaskMouseEnter,
    onMaskMouseLeave,
    onPreviewUpdate,
    onSelect,
    onUpdate,
    scale,
    subMask,
    offsetX,
    offsetY,
    stageScale, // <-- Add this here
  }: MaskOverlay) => {
    const shapeRef = useRef<any>(null);
    const trRef = useRef<any>(null);
    const rotateStartRef = useRef<any>(null);

    const crop = adjustments.crop;
    const isPercent = crop?.unit === '%';
    const cropX = crop ? (isPercent ? (crop.x / 100) * imageWidth : crop.x) : 0;
    const cropY = crop ? (isPercent ? (crop.y / 100) * imageHeight : crop.y) : 0;
    const cropW = crop ? (isPercent ? (crop.width / 100) * imageWidth : crop.width) : imageWidth;
    const cropH = crop ? (isPercent ? (crop.height / 100) * imageHeight : crop.height) : imageHeight;

    const [p, setP] = useState(subMask.parameters);
    const pRef = useRef(p);
    const isDragging = useRef(false);

    const dragStartPointer = useRef<Coord | null>(null);
    const dragStartParams = useRef<any>(null);

    const getPointer = useCallback(
      (stage: any) => {
        const pos = stage.getPointerPosition();
        if (!pos) return null;
        return { x: pos.x / stageScale - offsetX, y: pos.y / stageScale - offsetY };
      },
      [offsetX, offsetY, stageScale],
    );

    useEffect(() => {
      if (!isDragging.current) {
        setP(subMask.parameters);
        pRef.current = subMask.parameters;
      }
    }, [subMask.parameters]);

    const updateP = useCallback((newP: any) => {
      setP(newP);
      pRef.current = newP;
    }, []);

    const handleMaskTouchStart = useCallback(
      (e: any) => {
        if (e.evt && typeof e.evt.button === 'number' && e.evt.button !== 0) return;

        onMaskInteractionStart(e);
        if (e.evt.cancelable) e.evt.preventDefault();
        e.evt.stopPropagation?.();
      },
      [onMaskInteractionStart],
    );

    const handleMaskTouchEnd = useCallback(() => {
      onMaskInteractionEnd();
    }, [onMaskInteractionEnd]);

    const handleSelect = isToolActive ? undefined : onSelect;

    useEffect(() => {
      if (isSelected && trRef.current && shapeRef.current) {
        trRef.current?.nodes([shapeRef.current]);
        trRef.current?.getLayer().batchDraw();
      }
    }, [isSelected, isToolActive]);

    const lockDragBoundFunc = useCallback(function (this: any) {
      return this.getAbsolutePosition();
    }, []);

    const handleRadialDragStart = useCallback(
      (e: any) => {
        if (e.evt && typeof e.evt.button === 'number' && e.evt.button !== 0) return;
        isDragging.current = true;
        onMaskInteractionStart(e);
        dragStartPointer.current = getPointer(e.target.getStage());
        dragStartParams.current = { ...pRef.current };
      },
      [onMaskInteractionStart, getPointer],
    );

    const handleRadialDragMove = useCallback(
      (e: any) => {
        const pointerPos = getPointer(e.target.getStage());
        if (!pointerPos || !dragStartPointer.current || !dragStartParams.current) return;

        const dx = (pointerPos.x - dragStartPointer.current.x) / scale;
        const dy = (pointerPos.y - dragStartPointer.current.y) / scale;

        const newP = {
          ...dragStartParams.current,
          centerX: dragStartParams.current.centerX + dx,
          centerY: dragStartParams.current.centerY + dy,
        };

        updateP(newP);
        if (onPreviewUpdate) onPreviewUpdate(subMask.id, { parameters: newP });

        onUpdate(subMask.id, { parameters: newP });
      },
      [scale, updateP, onPreviewUpdate, subMask.id, getPointer, onUpdate],
    );

    const handleRadialDragEnd = useCallback(() => {
      isDragging.current = false;
      onMaskInteractionEnd();
      onUpdate(subMask.id, { parameters: pRef.current });
    }, [subMask.id, onMaskInteractionEnd, onUpdate]);

    const handleRadialTransformStart = useCallback(
      (e: any) => {
        isDragging.current = true;
        onMaskInteractionStart(e);
      },
      [onMaskInteractionStart],
    );

    const handleRadialTransform = useCallback(() => {
      const node = shapeRef.current;
      if (!node) return;

      const scaleX = Math.abs(node.scaleX());
      const scaleY = Math.abs(node.scaleY());

      if (pRef.current.radiusX * scaleX < 5 || pRef.current.radiusY * scaleY < 5) {
        node.scaleX(node.lastValidScaleX || 1);
        node.scaleY(node.lastValidScaleY || 1);
      } else {
        node.lastValidScaleX = scaleX;
        node.lastValidScaleY = scaleY;
      }

      const newRadiusX = pRef.current.radiusX * node.scaleX();
      const newRadiusY = pRef.current.radiusY * node.scaleY();

      const newP = {
        ...pRef.current,
        centerX: node.x() / scale + cropX,
        centerY: node.y() / scale + cropY,
        radiusX: newRadiusX,
        radiusY: newRadiusY,
        rotation: node.rotation(),
      };

      if (onPreviewUpdate) {
        onPreviewUpdate(subMask.id, { parameters: newP });
      }

      onUpdate(subMask.id, { parameters: newP });
    }, [onPreviewUpdate, scale, cropX, cropY, subMask.id, onUpdate]);

    const handleRadialTransformEnd = useCallback(() => {
      const node = shapeRef.current;
      if (!node) return;

      const scaleX = node.scaleX();
      const scaleY = node.scaleY();

      const newRadiusX = pRef.current.radiusX * scaleX;
      const newRadiusY = pRef.current.radiusY * scaleY;

      node.scaleX(1);
      node.scaleY(1);

      const newP = {
        ...pRef.current,
        centerX: node.x() / scale + cropX,
        centerY: node.y() / scale + cropY,
        radiusX: newRadiusX,
        radiusY: newRadiusY,
        rotation: node.rotation(),
      };

      updateP(newP);
      isDragging.current = false;
      onMaskInteractionEnd();
      onUpdate(subMask.id, { parameters: newP });
    }, [scale, cropX, cropY, updateP, onMaskInteractionEnd, onUpdate, subMask.id]);

    const setRotateCursor = useCallback(
      (stage: any, pointerPos: any) => {
        const cx = (pRef.current.centerX - cropX) * scale;
        const cy = (pRef.current.centerY - cropY) * scale;
        const angle = Math.atan2(pointerPos.y - cy, pointerPos.x - cx) * (180 / Math.PI);

        const svgStr = `<svg xmlns="http://www.w3.org/2000/svg" width="32" height="32" viewBox="0 0 32 32" fill="none" stroke="white" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" style="filter: drop-shadow(0px 1px 2px rgba(0,0,0,0.8));">
          <g transform="rotate(${Math.round(angle)} 16 16)">
            <path d="M 23 9 A 10 10 0 0 1 23 23" />
            <path d="M 28 9 L 23 9 L 23 14" />
            <path d="M 28 23 L 23 23 L 23 18" />
          </g>
        </svg>`;
        const encodedSvg = encodeURIComponent(svgStr);
        stage.container().style.cursor = `url('data:image/svg+xml;utf8,${encodedSvg}') 16 16, crosshair`;
      },
      [cropX, cropY, scale],
    );

    const handleRotateStart = useCallback(
      (e: any) => {
        if (e.evt && typeof e.evt.button === 'number' && e.evt.button !== 0) return;

        isDragging.current = true;
        onMaskInteractionStart(e);
        e.cancelBubble = true;
        if (e.evt && e.evt.cancelable) e.evt.preventDefault();

        const stage = e.target.getStage();
        const pointer = getPointer(stage);
        if (!pointer) return;

        const cx = (pRef.current.centerX - cropX) * scale;
        const cy = (pRef.current.centerY - cropY) * scale;

        const startAngle = Math.atan2(pointer.y - cy, pointer.x - cx);
        rotateStartRef.current = {
          angle: startAngle,
          rotation: pRef.current.rotation || 0,
        };
      },
      [onMaskInteractionStart, cropX, cropY, scale, getPointer],
    );

    const handleRotateMove = useCallback(
      (e: any) => {
        if (!rotateStartRef.current) return;
        const stage = e.target.getStage();
        const pointer = getPointer(stage);
        if (!pointer) return;

        setRotateCursor(stage, pointer);

        const cx = (pRef.current.centerX - cropX) * scale;
        const cy = (pRef.current.centerY - cropY) * scale;

        const currentAngle = Math.atan2(pointer.y - cy, pointer.x - cx);
        const angleDiff = currentAngle - rotateStartRef.current.angle;
        const angleDiffDeg = (angleDiff * 180) / Math.PI;

        const newRotation = rotateStartRef.current.rotation + angleDiffDeg;

        const newP = {
          ...pRef.current,
          rotation: newRotation,
        };

        updateP(newP);
        if (onPreviewUpdate) onPreviewUpdate(subMask.id, { parameters: newP });
        onUpdate(subMask.id, { parameters: newP });
      },
      [cropX, cropY, scale, updateP, onPreviewUpdate, subMask.id, setRotateCursor, getPointer, onUpdate],
    );

    const handleRotateEnd = useCallback(
      (e: any) => {
        isDragging.current = false;
        rotateStartRef.current = null;
        onMaskInteractionEnd();
        onUpdate(subMask.id, { parameters: pRef.current });

        if (e?.target?.getStage) {
          e.target.getStage().container().style.cursor = '';
        }
      },
      [subMask.id, onMaskInteractionEnd, onUpdate],
    );

    const handleRotateHoverMove = useCallback(
      (e: any) => {
        if (isToolActive || isDragging.current) return;
        const stage = e.target.getStage();
        const pointer = getPointer(stage);
        if (pointer) setRotateCursor(stage, pointer);
      },
      [isToolActive, setRotateCursor, getPointer],
    );

    const handleRotateMouseEnter = useCallback(
      (e: any) => {
        onMaskMouseEnter();
        if (!isToolActive && !isDragging.current) {
          const stage = e.target.getStage();
          const pointer = getPointer(stage);
          if (pointer) setRotateCursor(stage, pointer);
        }
      },
      [onMaskMouseEnter, isToolActive, setRotateCursor, getPointer],
    );

    const handleRotateMouseLeave = useCallback(
      (e: any) => {
        onMaskMouseLeave();
        if (!isDragging.current) {
          const stage = e.target.getStage();
          stage.container().style.cursor = '';
        }
      },
      [onMaskMouseLeave],
    );

    const handleLinearGroupDragStart = useCallback(
      (e: any) => {
        if (e.evt && typeof e.evt.button === 'number' && e.evt.button !== 0) return;
        isDragging.current = true;
        onMaskInteractionStart(e);
        dragStartPointer.current = getPointer(e.target.getStage());
        dragStartParams.current = { ...pRef.current };
        e.cancelBubble = true;
      },
      [onMaskInteractionStart, getPointer],
    );

    const handleLinearGroupDragMove = useCallback(
      (e: any) => {
        const pointerPos = getPointer(e.target.getStage());
        if (!pointerPos || !dragStartPointer.current || !dragStartParams.current) return;

        const dx = (pointerPos.x - dragStartPointer.current.x) / scale;
        const dy = (pointerPos.y - dragStartPointer.current.y) / scale;

        const newP = {
          ...dragStartParams.current,
          startX: dragStartParams.current.startX + dx,
          startY: dragStartParams.current.startY + dy,
          endX: dragStartParams.current.endX + dx,
          endY: dragStartParams.current.endY + dy,
        };

        updateP(newP);
        if (onPreviewUpdate) onPreviewUpdate(subMask.id, { parameters: newP });
        onUpdate(subMask.id, { parameters: newP });
      },
      [scale, updateP, onPreviewUpdate, subMask.id, getPointer, onUpdate],
    );

    const handleLinearGroupDragEnd = useCallback(
      (e: any) => {
        isDragging.current = false;
        e.cancelBubble = true;
        onMaskInteractionEnd();
        onUpdate(subMask.id, { parameters: pRef.current });
      },
      [subMask.id, onMaskInteractionEnd, onUpdate],
    );

    const handleLinearPointDragStart = useCallback(
      (e: any) => {
        if (e.evt && typeof e.evt.button === 'number' && e.evt.button !== 0) return;
        isDragging.current = true;
        onMaskInteractionStart(e);
        e.cancelBubble = true;
      },
      [onMaskInteractionStart],
    );

    const handleLinearPointDragMove = useCallback(
      (e: any, pointType: string) => {
        const stage = e.target.getStage();
        const pointerPos = getPointer(stage);
        if (!pointerPos) return;

        const newX = pointerPos.x / scale + cropX;
        const newY = pointerPos.y / scale + cropY;

        const newP = { ...pRef.current };
        if (pointType === 'start') {
          newP.startX = newX;
          newP.startY = newY;
        } else {
          newP.endX = newX;
          newP.endY = newY;
        }
        updateP(newP);
        if (onPreviewUpdate) onPreviewUpdate(subMask.id, { parameters: newP });
        onUpdate(subMask.id, { parameters: newP });
      },
      [scale, cropX, cropY, updateP, onPreviewUpdate, subMask.id, getPointer, onUpdate],
    );

    const handleLinearRangeDragMove = useCallback(
      (e: any) => {
        const stage = e.target.getStage();
        const pointerPos = getPointer(stage);
        if (!pointerPos) return;

        const { startX, startY, endX, endY } = pRef.current;
        const sX = (startX - cropX) * scale;
        const sY = (startY - cropY) * scale;
        const eX = (endX - cropX) * scale;
        const eY = (endY - cropY) * scale;

        const dx = eX - sX;
        const dy = eY - sY;
        const len = Math.sqrt(dx * dx + dy * dy);

        let newRange = pRef.current.range;
        if (len > 0) {
          const dist = Math.abs(dx * (sY - pointerPos.y) - (sX - pointerPos.x) * dy) / len;
          newRange = Math.max(0.1, dist / scale);
        }

        const newP = { ...pRef.current, range: newRange };
        updateP(newP);
        if (onPreviewUpdate) onPreviewUpdate(subMask.id, { parameters: newP });

        onUpdate(subMask.id, { parameters: newP });
      },
      [scale, cropX, cropY, updateP, onPreviewUpdate, subMask.id, getPointer, onUpdate],
    );

    const handleLinearPointDragEnd = useCallback(
      (e: any) => {
        isDragging.current = false;
        e.cancelBubble = true;
        onMaskInteractionEnd();
        onUpdate(subMask.id, { parameters: pRef.current });
      },
      [subMask.id, onMaskInteractionEnd, onUpdate],
    );

    if (!subMask.visible) {
      return null;
    }

    const commonProps = {
      dash: [4, 4],
      onClick: handleSelect,
      onTap: handleSelect,
      opacity: isSelected ? 1 : 0.7,
      stroke: isSelected
        ? '#0ea5e9'
        : subMask.mode === SubMaskMode.Subtractive
          ? '#f43f5e'
          : subMask.mode === SubMaskMode.Intersect
            ? '#a855f7'
            : 'white',
      strokeScaleEnabled: false,
      strokeWidth: isSelected ? 3 : 2,
    };

    if (subMask.type === Mask.AiSubject || subMask.type === Mask.QuickEraser) {
      if (subMask.type === Mask.AiSubject && Array.isArray(p.subjectPoints) && p.subjectPoints.length) {
        const points = p.subjectPoints;
        const boxStart = points.find((p: any) => p.label === 2);
        const boxEnd = points.find((p: any) => p.label === 3);
        return (
          <Group listening={!isToolActive} onClick={handleSelect} onTap={handleSelect}>
            {boxStart && boxEnd && <Rect x={(boxStart.x - cropX) * scale} y={(boxStart.y - cropY) * scale}
              width={(boxEnd.x - boxStart.x) * scale} height={(boxEnd.y - boxStart.y) * scale}
              stroke={isSelected ? '#0ea5e9' : 'white'} strokeWidth={1} dash={[4, 4]} />}
            {points.filter((p: any) => p.label <= 1).map((point: any, i: number) => (
              <Group key={i} x={(point.x - cropX) * scale} y={(point.y - cropY) * scale}>
                <Circle radius={6} fill={point.label === 1 ? '#0369a1' : '#be123c'} stroke="white" strokeWidth={1.5} />
                <Line points={[-3, 0, 3, 0]} stroke="white" strokeWidth={1.5} />
                {point.label === 1 && <Line points={[0, -3, 0, 3]} stroke="white" strokeWidth={1.5} />}
              </Group>
            ))}
          </Group>
        );
      }
      const { startX, startY, endX, endY } = p;
      if (startX !== undefined && startY !== undefined && endX !== undefined && endY !== undefined) {
        const isPoint = Math.abs(startX - endX) < 1e-6 && Math.abs(startY - endY) < 1e-6;
        if (isPoint) {
          return (
            <Circle
              x={(startX - cropX) * scale}
              y={(startY - cropY) * scale}
              radius={5}
              stroke={isSelected ? '#0ea5e9' : 'white'}
              strokeWidth={2}
              listening={!isToolActive}
              onClick={handleSelect}
              onTap={handleSelect}
              onTouchEnd={handleMaskTouchEnd}
              onTouchStart={handleMaskTouchStart}
              onMouseEnter={onMaskMouseEnter}
              onMouseLeave={onMaskMouseLeave}
              shadowColor="black"
              shadowBlur={2}
              shadowOpacity={0.8}
            />
          );
        } else {
          return (
            <Rect
              height={Math.max(0.1, Math.abs(endY - startY) * scale)}
              onMouseEnter={onMaskMouseEnter}
              onMouseLeave={onMaskMouseLeave}
              onTouchEnd={handleMaskTouchEnd}
              onTouchStart={handleMaskTouchStart}
              width={Math.max(0.1, Math.abs(endX - startX) * scale)}
              x={(Math.min(startX, endX) - cropX) * scale}
              y={(Math.min(startY, endY) - cropY) * scale}
              {...commonProps}
            />
          );
        }
      }
      return null;
    }

    if (subMask.type === Mask.Brush || subMask.type === Mask.Flow || subMask.type === Mask.AiPaint) {
      const { lines = [] } = p;
      return (
        <Group
          onClick={handleSelect}
          onTap={handleSelect}
          onTouchEnd={handleMaskTouchEnd}
          onTouchStart={handleMaskTouchStart}
        >
          {lines.map((line: DrawnLine, i: number) => (
            <OptimizedBrushLine key={i} line={line} scale={scale} cropX={cropX} cropY={cropY} />
          ))}
        </Group>
      );
    }

    if (subMask.type === Mask.Radial) {
      const { centerX, centerY, radiusX, radiusY, rotation } = p;
      if (p.isInitialDraw && (radiusX < 1 || radiusY < 2)) return null;

      return (
        <Group>
          {isSelected && !isToolActive && (
            <Ellipse
              x={(centerX - cropX) * scale}
              y={(centerY - cropY) * scale}
              radiusX={Math.max(0.1, radiusX * scale) + 35}
              radiusY={Math.max(0.1, radiusY * scale) + 35}
              rotation={rotation}
              fill="transparent"
              draggable
              dragBoundFunc={lockDragBoundFunc}
              onDragStart={handleRotateStart}
              onDragMove={handleRotateMove}
              onDragEnd={handleRotateEnd}
              onMouseEnter={handleRotateMouseEnter}
              onMouseMove={handleRotateHoverMove}
              onMouseLeave={handleRotateMouseLeave}
              onTouchStart={handleRotateStart}
              onTouchMove={handleRotateMove}
              onTouchEnd={handleRotateEnd}
            />
          )}

          <Ellipse
            {...commonProps}
            ref={shapeRef}
            fill="transparent"
            draggable={!isToolActive}
            dragBoundFunc={lockDragBoundFunc}
            onDragStart={handleRadialDragStart}
            onDragMove={handleRadialDragMove}
            onDragEnd={handleRadialDragEnd}
            onMouseEnter={(e: any) => {
              onMaskMouseEnter();
              if (!isToolActive && !isDragging.current) {
                e.target.getStage().container().style.cursor = 'move';
              }
            }}
            onMouseLeave={(e: any) => {
              onMaskMouseLeave();
              if (!isDragging.current && e?.target?.getStage) {
                e.target.getStage().container().style.cursor = '';
              }
            }}
            onTouchEnd={handleMaskTouchEnd}
            onTouchStart={handleMaskTouchStart}
            radiusX={Math.max(0.1, radiusX * scale)}
            radiusY={Math.max(0.1, radiusY * scale)}
            rotation={rotation}
            x={(centerX - cropX) * scale}
            y={(centerY - cropY) * scale}
          />
          {isSelected && !isToolActive && (
            <Transformer
              ref={trRef}
              centeredScaling={true}
              rotateEnabled={false}
              enabledAnchors={[
                'top-left',
                'top-right',
                'bottom-left',
                'bottom-right',
                'top-center',
                'bottom-center',
                'middle-left',
                'middle-right',
              ]}
              onMouseDown={(e) => {
                if (e.evt && typeof e.evt.button === 'number' && e.evt.button !== 0) return;
                e.cancelBubble = true;
                e.evt.preventDefault();
              }}
              onTouchStart={(e) => {
                handleMaskTouchStart(e);
                e.cancelBubble = true;
                e.evt.preventDefault();
              }}
              onTouchEnd={handleMaskTouchEnd}
              boundBoxFunc={(oldBox, newBox) => {
                if (Math.abs(newBox.width) < 5 || Math.abs(newBox.height) < 5) {
                  return oldBox;
                }
                return newBox;
              }}
              onTransformStart={handleRadialTransformStart}
              onTransform={handleRadialTransform}
              onTransformEnd={handleRadialTransformEnd}
              onMouseEnter={onMaskMouseEnter}
              onMouseLeave={onMaskMouseLeave}
            />
          )}
        </Group>
      );
    }

    if (subMask.type === Mask.Linear) {
      const defaultRange = Math.min(cropW, cropH) * 0.1;
      const { startX, startY, endX, endY, range = defaultRange } = p;

      const flickDistX = startX - endX;
      const flickDistY = startY - endY;
      if (p.isInitialDraw && Math.sqrt(flickDistX * flickDistX + flickDistY * flickDistY) < 1) return null;

      const sX = (startX - cropX) * scale;
      const sY = (startY - cropY) * scale;
      const eX = (endX - cropX) * scale;
      const eY = (endY - cropY) * scale;
      const r = range * scale;

      const idx = endX - startX;
      const idy = endY - startY;
      const angle = Math.atan2(idy, idx);
      const angleDeg = (angle * 180) / Math.PI;

      const centerX = sX + (eX - sX) / 2;
      const centerY = sY + (eY - sY) / 2;

      const nx = -Math.sin(angle);
      const ny = Math.cos(angle);
      const dx_norm = Math.cos(angle);
      const dy_norm = Math.sin(angle);

      const EXT = 5000;
      const topRangePts = [
        sX + nx * r - dx_norm * EXT,
        sY + ny * r - dy_norm * EXT,
        eX + nx * r + dx_norm * EXT,
        eY + ny * r + dy_norm * EXT,
      ];
      const botRangePts = [
        sX - nx * r - dx_norm * EXT,
        sY - ny * r - dy_norm * EXT,
        eX - nx * r + dx_norm * EXT,
        eY - ny * r + dy_norm * EXT,
      ];

      const lineProps = {
        ...commonProps,
        strokeWidth: isSelected ? 2.5 : 2,
        dash: [6, 6],
        hitStrokeWidth: 40,
      };

      const showFeatherLines = isSelected && (!isToolActive || p.isInitialDraw);

      return (
        <Group>
          <Group
            x={centerX}
            y={centerY}
            rotation={angleDeg}
            draggable={isSelected && !isToolActive}
            dragBoundFunc={lockDragBoundFunc}
            onDragStart={handleLinearGroupDragStart}
            onDragMove={handleLinearGroupDragMove}
            onDragEnd={handleLinearGroupDragEnd}
            onClick={handleSelect}
            onTap={handleSelect}
            onTouchEnd={handleMaskTouchEnd}
            onTouchStart={handleMaskTouchStart}
            onMouseEnter={(e: any) => {
              onMaskMouseEnter();
              if (!isToolActive) e.target.getStage().container().style.cursor = 'move';
            }}
            onMouseLeave={(e: any) => {
              onMaskMouseLeave();
              e.target.getStage().container().style.cursor = '';
            }}
          >
            <Line points={[-5000, 0, 5000, 0]} {...lineProps} dash={[2, 3]} />
          </Group>

          {showFeatherLines && (
            <>
              <Line
                points={topRangePts}
                {...lineProps}
                draggable={!isToolActive}
                dragBoundFunc={lockDragBoundFunc}
                onDragStart={handleLinearPointDragStart}
                onDragMove={handleLinearRangeDragMove}
                onDragEnd={handleLinearPointDragEnd}
                onTouchEnd={handleMaskTouchEnd}
                onTouchStart={handleMaskTouchStart}
                onMouseEnter={(e: any) => {
                  onMaskMouseEnter();
                  if (!isToolActive) e.target.getStage().container().style.cursor = 'row-resize';
                }}
                onMouseLeave={(e: any) => {
                  onMaskMouseLeave();
                  e.target.getStage().container().style.cursor = '';
                }}
              />
              <Line
                points={botRangePts}
                {...lineProps}
                draggable={!isToolActive}
                dragBoundFunc={lockDragBoundFunc}
                onDragStart={handleLinearPointDragStart}
                onDragMove={handleLinearRangeDragMove}
                onDragEnd={handleLinearPointDragEnd}
                onTouchEnd={handleMaskTouchEnd}
                onTouchStart={handleMaskTouchStart}
                onMouseEnter={(e: any) => {
                  onMaskMouseEnter();
                  if (!isToolActive) e.target.getStage().container().style.cursor = 'row-resize';
                }}
                onMouseLeave={(e: any) => {
                  onMaskMouseLeave();
                  e.target.getStage().container().style.cursor = '';
                }}
              />
            </>
          )}

          {isSelected && !isToolActive && (
            <>
              <Circle
                x={sX}
                y={sY}
                radius={8 / stageScale}
                fill="#0ea5e9"
                stroke="white"
                strokeWidth={2 / stageScale}
                draggable
                dragBoundFunc={lockDragBoundFunc}
                onDragStart={handleLinearPointDragStart}
                onDragMove={(e) => handleLinearPointDragMove(e, 'start')}
                onDragEnd={handleLinearPointDragEnd}
                onTouchEnd={handleMaskTouchEnd}
                onTouchStart={handleMaskTouchStart}
                onMouseEnter={(e: any) => {
                  onMaskMouseEnter();
                  e.target.getStage().container().style.cursor = 'grab';
                }}
                onMouseLeave={(e: any) => {
                  onMaskMouseLeave();
                  e.target.getStage().container().style.cursor = '';
                }}
              />
              <Circle
                x={eX}
                y={eY}
                radius={8 / stageScale}
                fill="#0ea5e9"
                stroke="white"
                strokeWidth={2 / stageScale}
                draggable
                dragBoundFunc={lockDragBoundFunc}
                onDragStart={handleLinearPointDragStart}
                onDragMove={(e) => handleLinearPointDragMove(e, 'end')}
                onDragEnd={handleLinearPointDragEnd}
                onTouchEnd={handleMaskTouchEnd}
                onTouchStart={handleMaskTouchStart}
                onMouseEnter={(e: any) => {
                  onMaskMouseEnter();
                  e.target.getStage().container().style.cursor = 'grab';
                }}
                onMouseLeave={(e: any) => {
                  onMaskMouseLeave();
                  e.target.getStage().container().style.cursor = '';
                }}
              />
            </>
          )}

          {!isSelected && (
            <>
              <Line
                points={topRangePts}
                {...lineProps}
                opacity={0.7}
                stroke="white"
                listening={true}
                onClick={handleSelect}
                onTap={handleSelect}
                onTouchEnd={handleMaskTouchEnd}
                onTouchStart={handleMaskTouchStart}
                onMouseEnter={(e: any) => {
                  onMaskMouseEnter();
                  if (!isToolActive) e.target.getStage().container().style.cursor = 'row-resize';
                }}
                onMouseLeave={(e: any) => {
                  onMaskMouseLeave();
                  e.target.getStage().container().style.cursor = '';
                }}
              />
              <Line
                points={botRangePts}
                {...lineProps}
                opacity={0.7}
                stroke="white"
                listening={true}
                onClick={handleSelect}
                onTap={handleSelect}
                onTouchEnd={handleMaskTouchEnd}
                onTouchStart={handleMaskTouchStart}
                onMouseEnter={(e: any) => {
                  onMaskMouseEnter();
                  if (!isToolActive) e.target.getStage().container().style.cursor = 'row-resize';
                }}
                onMouseLeave={(e: any) => {
                  onMaskMouseLeave();
                  e.target.getStage().container().style.cursor = '';
                }}
              />
            </>
          )}
        </Group>
      );
    }

    if (subMask.type === Mask.Color && Array.isArray(p.samples) && p.samples.length > 0) {
      return (
        <>
          {p.samples.map((sp: ColorSample, i: number) => (
            <Circle
              key={i}
              x={(sp.x - cropX) * scale}
              y={(sp.y - cropY) * scale}
              radius={5}
              // A subtract (Option-click) sample is drawn dashed in red.
              stroke={sp.subtract ? '#f87171' : isSelected ? '#0ea5e9' : 'white'}
              dash={sp.subtract ? [3, 2] : undefined}
              strokeWidth={2}
              listening={false}
              shadowColor="black"
              shadowBlur={2}
              shadowOpacity={0.8}
            />
          ))}
        </>
      );
    }
    if (subMask.type === Mask.Color || subMask.type === Mask.Luminance) {
      const { targetX, targetY } = p;
      if (targetX !== undefined && targetX >= 0 && targetY !== undefined && targetY >= 0) {
        return (
          <Circle
            x={(targetX - cropX) * scale}
            y={(targetY - cropY) * scale}
            radius={5}
            stroke={isSelected ? '#0ea5e9' : 'white'}
            strokeWidth={2}
            listening={false}
            onTouchEnd={handleMaskTouchEnd}
            onTouchStart={handleMaskTouchStart}
            shadowColor="black"
            shadowBlur={2}
            shadowOpacity={0.8}
          />
        );
      }
      return null;
    }
    return null;
  },
);

/**
 * The brush's reach, drawn as Lightroom does: the outer ring is the brush's
 * full size (nothing is painted beyond it), the inner ring is where its
 * feather starts (full strength inside). Dark and light strokes so the rings
 * read on any photo; widths stay one screen pixel at any zoom.
 */
const BrushCursorRings = ({
  x,
  y,
  radius,
  feather,
  zoom,
}: {
  x: number;
  y: number;
  radius: number;
  feather: number;
  zoom: number;
}) => {
  const px = 1 / Math.max(zoom, 1e-3);
  const ring = (r: number, dash?: number[]) => (
    <>
      <Circle x={x} y={y} radius={r} stroke="rgba(0,0,0,0.55)" strokeWidth={2.5 * px} listening={false} />
      <Circle
        x={x}
        y={y}
        radius={r}
        stroke="rgba(255,255,255,0.95)"
        strokeWidth={1.2 * px}
        dash={dash?.map((d) => d * px)}
        listening={false}
      />
    </>
  );
  const inner = radius * (1 - feather);
  return (
    <>
      {ring(radius)}
      {feather > 0.02 && inner > 1.5 * px && ring(inner, [3, 3])}
    </>
  );
};

const ImageCanvas = memo(
  ({
    appSettings,
    activeAiPatchContainerId,
    activeAiSubMaskId,
    activeMaskContainerId,
    activeMaskId,
    adjustments,
    brushSettings,
    crop,
    finalPreviewUrl,
    handleCropComplete,
    imageRenderSize,
    interactivePatch,
    zoomTile,
    isAiEditing,
    isCropping,
    isMaskHighlightHidden,
    isMasking,
    isSliderDragging,
    isStraightenActive,
    isRotationActive,
    isSkyEditing = false,
    skyDrag = null,
    skyBrush = null,
    maskOverlayUrl,
    onGenerateAiMask,
    onGenerateAiPaintMask,
    onLiveMaskPreview,
    onQuickErase,
    onSelectAiSubMask,
    onSelectMask,
    onStraighten,
    selectedImage,
    setCrop,
    setIsMaskHovered,
    setIsMaskTouchInteracting,
    showOriginal,
    transformedOriginalUrl,
    uncroppedAdjustedPreviewUrl,
    updateSubMask,
    isWbPickerActive = false,
    onWbPicked,
    isMixerPickerActive = false,
    onMixerBandPicked,
    setAdjustments,
    overlayRotation,
    overlayMode,
    cursorStyle,
    isMaxZoom,
    liveRotation,
    transformState,
    hasRenderedFirstFrame,
  }: ImageCanvasProps) => {
    const [isCropViewVisible, setIsCropViewVisible] = useState(false);
    const cropImageRef = useRef<HTMLImageElement>(null);
    const [displayedMaskUrl, setDisplayedMaskUrl] = useState<string | null>(null);
    const skyDragLast = useRef<{ x: number; y: number } | null>(null);
    const [originalLoaded, setOriginalLoaded] = useState<boolean>(false);
    const [localInitialDrawParams, setLocalInitialDrawParams] = useState<any>(null);
    const isDrawing = useRef(false);
    const drawingStageRef = useRef<any>(null);
    const dragStartPointer = useRef<Coord | null>(null);
    const lastBrushPoint = useRef<Coord | null>(null);
    const currentLine = useRef<DrawnLine | null>(null);
    const previewBoxRef = useRef<{ start: Coord; end: Coord } | null>(null);
    const subjectExcludeRef = useRef(false);
    const [previewBox, setPreviewBox] = useState<{ start: Coord; end: Coord } | null>(null);

    const [cursorPreview, setCursorPreview] = useState<CursorPreview>({ x: 0, y: 0, visible: false });
    const [straightenLine, setStraightenLine] = useState<any>(null);
    const isStraightening = useRef(false);

    const [displayState, setDisplayState] = useState({
      base: finalPreviewUrl || selectedImage.thumbnailUrl,
      fade: null as string | null,
    });
    const [isFadingIn, setIsFadingIn] = useState(false);
    const prevImageIdentityRef = useRef(selectedImage.thumbnailUrl);

    const [baseTool, setBaseTool] = useState<ToolType>(brushSettings?.tool ?? ToolType.Brush);
    const [isAltPressed, setIsAltPressed] = useState(false);
    const retainedPatchRef = useRef<typeof interactivePatch>(null);

    const isWgpuActive = appSettings?.useWgpuRenderer !== false && selectedImage?.isReady && hasRenderedFirstFrame;

    const paddingX = imageRenderSize.width * 0.5;
    const paddingY = imageRenderSize.height * 0.5;

    const stageLeft = imageRenderSize.offsetX - paddingX;
    const stageTop = imageRenderSize.offsetY - paddingY;
    const stageWidth = imageRenderSize.width > 0 ? imageRenderSize.width + paddingX * 2 : 0;
    const stageHeight = imageRenderSize.height > 0 ? imageRenderSize.height + paddingY * 2 : 0;

    const groupOffsetX = paddingX;
    const groupOffsetY = paddingY;

    const [settledScale, setSettledScale] = useState(transformState.scale);
    useEffect(() => {
      const timer = setTimeout(() => {
        setSettledScale(transformState.scale);
      }, 150);
      return () => clearTimeout(timer);
    }, [transformState.scale]);

    const maxDimension = Math.max(stageWidth, stageHeight, 1);
    const maxSafeScale = Math.max(1, Math.min(settledScale, 4092 / maxDimension));

    // Where the eyedropper is hovering, for the magnifier: screen position
    // to place the loupe, image position to sample from.
    const [pickerHover, setPickerHover] = useState<{
      screen: { x: number; y: number };
      image: { x: number; y: number };
    } | null>(null);
    const canvasHostRef = useRef<HTMLDivElement | null>(null);

    const getCanvasPointer = useCallback(
      (stage: any) => {
        const pos = stage.getPointerPosition();
        if (!pos) return null;
        return {
          x: pos.x / maxSafeScale - groupOffsetX,
          y: pos.y / maxSafeScale - groupOffsetY,
        };
      },
      [groupOffsetX, groupOffsetY, maxSafeScale],
    );

    useEffect(() => {
      if (interactivePatch) {
        retainedPatchRef.current = interactivePatch;
      }
    }, [interactivePatch]);

    useEffect(() => {
      const newSrc = finalPreviewUrl || selectedImage.thumbnailUrl;
      const isNewImage = prevImageIdentityRef.current !== selectedImage.thumbnailUrl;

      if (isNewImage) {
        prevImageIdentityRef.current = selectedImage.thumbnailUrl;
        setDisplayState({ base: newSrc, fade: null });
        setIsFadingIn(false);
        return;
      }

      if (isSliderDragging) {
        setDisplayState({ base: newSrc, fade: null });
        setIsFadingIn(false);
      } else {
        if (displayState.base !== newSrc && displayState.base) {
          setDisplayState((prev) => ({ base: prev.base, fade: newSrc }));
          setIsFadingIn(false);

          let frame1: number;
          let frame2: number;

          frame1 = requestAnimationFrame(() => {
            frame2 = requestAnimationFrame(() => {
              setIsFadingIn(true);
            });
          });

          const timer = setTimeout(() => {
            setDisplayState({ base: newSrc, fade: null });
            setIsFadingIn(false);
          }, 150);

          return () => {
            cancelAnimationFrame(frame1);
            cancelAnimationFrame(frame2);
            clearTimeout(timer);
          };
        } else {
          setDisplayState({ base: newSrc, fade: null });
          setIsFadingIn(false);
        }
      }
    }, [finalPreviewUrl, selectedImage.thumbnailUrl, isSliderDragging]);

    useEffect(() => {
      setBaseTool(brushSettings?.tool ?? ToolType.Brush);
    }, [brushSettings?.tool]);

    useEffect(() => {
      const handleKeyDown = (e: KeyboardEvent) => {
        if (e.key === 'Alt') {
          e.preventDefault();
          (window as any).altKeyDown = true;
          setIsAltPressed(true);
        }
      };
      const handleKeyUp = (e: KeyboardEvent) => {
        if (e.key === 'Alt') {
          e.preventDefault();
          (window as any).altKeyDown = false;
          setIsAltPressed(false);
        }
      };
      const handleBlur = () => {
        (window as any).altKeyDown = false;
        setIsAltPressed(false);
      };

      window.addEventListener('keydown', handleKeyDown);
      window.addEventListener('keyup', handleKeyUp);
      window.addEventListener('blur', handleBlur);

      return () => {
        window.removeEventListener('keydown', handleKeyDown);
        window.removeEventListener('keyup', handleKeyUp);
        window.removeEventListener('blur', handleBlur);
        delete (window as any).altKeyDown;
      };
    }, []);

    const activeContainer = useMemo(() => {
      if (isMasking) {
        return adjustments.masks.find((c: MaskContainer) => c.id === activeMaskContainerId);
      }
      if (isAiEditing) {
        return adjustments.aiPatches.find((p: AiPatch) => p.id === activeAiPatchContainerId);
      }
      return null;
    }, [
      adjustments.masks,
      adjustments.aiPatches,
      activeMaskContainerId,
      activeAiPatchContainerId,
      isMasking,
      isAiEditing,
    ]);

    // Heal overlay geometry: the painted strokes define the target box,
    // and the patch's own cloneOffset places the source box. Both are
    // drawn in image coordinates like every other mask overlay.
    const activeSubMask = useMemo(() => {
      if (!activeContainer) {
        return null;
      }
      if (isMasking) {
        return activeContainer.subMasks.find((m: SubMask) => m.id === activeMaskId);
      }
      if (isAiEditing) {
        return activeContainer.subMasks.find((m: SubMask) => m.id === activeAiSubMaskId);
      }
      return null;
    }, [activeContainer, activeMaskId, activeAiSubMaskId, isMasking, isAiEditing]);

    const effectiveImageDimensions = useMemo(() => {
      const steps = adjustments.orientationSteps || 0;
      const w = selectedImage.width || 0;
      const h = selectedImage.height || 0;
      if (steps === 1 || steps === 3) {
        return { width: h, height: w };
      }
      return { width: w, height: h };
    }, [selectedImage.width, selectedImage.height, adjustments.orientationSteps]);

    const selectedHeal = useHealSelection((s) => s.selected);
    const selectHeal = useHealSelection((s) => s.select);
    const healAction = useHealSelection((s) => s.action);
    const selectedHealKey = selectedHeal?.key ?? null;
    // What the pointer is over: a spot's pin, or the selected spot's
    // stroke, source or delete badge. Pins are found by distance, not
    // Konva's topmost shape, so the nearest wins where spots overlap.
    const [healHover, setHealHover] = useState<{ key: string; part: HealPart } | null>(null);
    const hoveredHealKey = healHover?.part === 'pin' ? healHover.key : null;
    // A spot being dragged, by how far: its outline, pin and the line to
    // the source follow the pointer instead of jumping when it is let go.
    const [healDrag, setHealDrag] = useState<{ key: string; part: 'spot' | 'source'; dx: number; dy: number } | null>(
      null,
    );
    const healOverlayMode = useHealSelection((s) => s.overlayMode);
    const healOverlaysHidden = useHealSelection((s) => s.overlaysHidden);
    const [isPointerOverCanvas, setIsPointerOverCanvas] = useState(false);
    // A heal stroke being painted: the red mask shows only then (and over
    // a hovered pin), never sitting over the result.
    const [isHealPainting, setIsHealPainting] = useState(false);
    const isHealEditing =
      isAiEditing &&
      ((activeContainer as any)?.patchType === 'heal' || (activeContainer as any)?.patchType === 'clone');

    // Every brush stroke is its own heal spot pulling from its own source,
    // the way Lightroom models them: each shows as a small pin, clicking
    // one selects it and reveals the stroke and where it pulls from, and
    // either can then be dragged. A stroke that has never had its source
    // moved falls back to the container's offset. Eraser strokes take away
    // from the others and are not spots.
    const healSpots = useMemo(() => {
      const container: any = activeContainer;
      if (!isAiEditing || !container || (container.patchType !== 'heal' && container.patchType !== 'clone')) {
        return [] as Array<HealSpot>;
      }
      // Image space -> display space, matching how brush strokes are drawn.
      const crop = adjustments.crop;
      const isPercent = crop?.unit === '%';
      const cropX = crop
        ? isPercent
          ? (crop.x / 100) * effectiveImageDimensions.width
          : crop.x
        : 0;
      const cropY = crop
        ? isPercent
          ? (crop.y / 100) * effectiveImageDimensions.height
          : crop.y
        : 0;
      const scale = imageRenderSize.scale;
      const fallback = container.cloneOffset || { x: 0, y: -220 };
      const spots: Array<HealSpot> = [];
      for (const sm of container.subMasks || []) {
        const lines = (sm.parameters as any)?.lines || [];
        lines.forEach((line: any, lineIndex: number) => {
          if (line.tool === ToolType.Eraser) {
            return;
          }
          const pts = (line.points || []).filter(
            (p: any) => typeof p?.x === 'number' && typeof p?.y === 'number',
          );
          if (pts.length === 0) {
            return;
          }
          // The pin goes on the stroke itself, at its point nearest the
          // centroid, so a curved stroke's pin never floats off it.
          const mx = pts.reduce((sum: number, p: any) => sum + p.x, 0) / pts.length;
          const my = pts.reduce((sum: number, p: any) => sum + p.y, 0) / pts.length;
          let pin = pts[0];
          let best = Infinity;
          for (const p of pts) {
            const d = (p.x - mx) ** 2 + (p.y - my) ** 2;
            if (d < best) {
              best = d;
              pin = p;
            }
          }
          const points: number[] = [];
          for (const p of pts) {
            points.push((p.x - cropX) * scale, (p.y - cropY) * scale);
          }
          // A click is one point; a hair of length lets the round cap draw.
          if (points.length === 2) {
            points.push(points[0] + 0.01, points[1]);
          }
          // The source the stroke was given by hand, else the one the heal
          // chose for it (reported back after each run).
          const offset = line.cloneOffset || line.autoOffset || fallback;
          spots.push({
            key: `${sm.id}:${lineIndex}`,
            subMaskId: sm.id,
            lineIndex,
            patchId: container.id,
            cx: (pin.x - cropX) * scale,
            cy: (pin.y - cropY) * scale,
            points,
            width: Math.max(line.brushSize || 20, 1) * scale,
            offset: { x: offset.x * scale, y: offset.y * scale },
            imageOffset: { x: offset.x, y: offset.y },
            painted: !line.cloneOffset && !!line.autoOffset?.painted,
            scale,
          });
        });
      }
      return spots;
    }, [activeContainer, isAiEditing, adjustments.crop, effectiveImageDimensions, imageRenderSize.scale]);

    const updateHealLine = useCallback(
      (spot: HealSpot, updater: (line: HealLine) => HealLine) => {
        setAdjustments((prev: Adjustments) => ({
          ...prev,
          aiPatches: prev.aiPatches.map((patch: AiPatch) => {
            if (patch.id !== spot.patchId) return patch;
            return {
              ...patch,
              subMasks: patch.subMasks.map((sm: SubMask) => {
                if (sm.id !== spot.subMaskId) return sm;
                const lines = healLines(sm.parameters);
                if (!lines) return sm;
                return {
                  ...sm,
                  parameters: {
                    ...sm.parameters,
                    lines: lines.map((line, i) =>
                      i === spot.lineIndex ? updater(line) : line,
                    ),
                  },
                } as SubMask;
              }),
            } as AiPatch;
          }),
        }));
      },
      [setAdjustments],
    );

    // The source is stored as an offset from the spot, so it travels with
    // the spot and keeps sampling the same relative place.
    const moveHealSpot = useCallback(
      (spot: HealSpot, displayDx: number, displayDy: number) => {
        if (displayDx === 0 && displayDy === 0) return;
        const scale = spot.scale || 1;
        const dx = displayDx / scale;
        const dy = displayDy / scale;
        updateHealLine(spot, (line) => ({
          ...line,
          points: (line.points || []).map((point) => ({
            ...point,
            x: point.x + dx,
            y: point.y + dy,
          })),
        }));
      },
      [updateHealLine],
    );

    const setHealSpotSource = useCallback(
      (spot: HealSpot, displayOffset: Offset) => {
        const scale = spot.scale || 1;
        updateHealLine(spot, (line) => ({
          ...line,
          cloneOffset: {
            x: Math.round(displayOffset.x / scale),
            y: Math.round(displayOffset.y / scale),
          },
        }));
      },
      [updateHealLine],
    );

    const deleteHealSpot = useCallback(
      (spot: HealSpot) => {
        setAdjustments((prev: Adjustments) => ({
          ...prev,
          aiPatches: prev.aiPatches.map((patch: AiPatch) => {
            if (patch.id !== spot.patchId) return patch;
            const subMasks = patch.subMasks.map((sm: SubMask) => {
              if (sm.id !== spot.subMaskId) return sm;
              const lines = (sm.parameters as any)?.lines;
              if (!Array.isArray(lines)) return sm;
              return {
                ...sm,
                parameters: {
                  ...(sm.parameters as any),
                  lines: lines.filter((_: any, i: number) => i !== spot.lineIndex),
                },
              } as SubMask;
            });
            // patchData is deliberately left alone, even when this was the
            // last spot. Clearing it here looks like instant feedback but
            // silences the re-run — the auto-apply effect skips a patch with
            // no strokes AND no data — and only that round trip evicts the
            // backend's cached bitmap, which hydrate_adjustments would
            // otherwise paint straight back. The backend decides when the
            // repair is gone; this just removes the stroke.
            return { ...patch, subMasks } as AiPatch;
          }),
        }));
      },
      [setAdjustments],
    );

    // Refresh source: turn down the current source and let the heal choose
    // another (it keeps clear of every one turned down). A painted spot has
    // none to turn down: it is copied from the photo from then on.
    const refreshHealSource = useCallback(
      (spot: HealSpot) => {
        updateHealLine(spot, (line) => {
          const { cloneOffset: _manual, autoOffset: _auto, ...rest } = line;
          if (spot.painted) return { ...rest, copied: true };
          return {
            ...rest,
            rejectedSources: [...(line.rejectedSources || []), spot.imageOffset],
          };
        });
      },
      [updateHealLine],
    );

    // The selection is only meaningful while its spot exists on screen.
    useEffect(() => {
      if (selectedHeal && !healSpots.some((spot) => spot.key === selectedHeal.key)) {
        selectHeal(null);
      }
    }, [healSpots, selectedHeal, selectHeal]);

    // Asked for by the panel's buttons or a key.
    const handledHealAction = useRef(0);
    useEffect(() => {
      if (!healAction || healAction.id === handledHealAction.current) return;
      handledHealAction.current = healAction.id;
      const spot = healSpots.find((s) => s.key === selectedHealKey);
      if (!spot) return;
      if (healAction.kind === 'refresh') {
        refreshHealSource(spot);
      } else {
        deleteHealSpot(spot);
        selectHeal(null);
      }
    }, [healAction, healSpots, selectedHealKey, refreshHealSource, deleteHealSpot, selectHeal]);

    // Lightroom's keys while a spot is selected: / for another source,
    // Delete or Backspace to remove it. They win over the same keys'
    // everyday meanings (/ is the filmstrip) only while a spot is selected.
    useEffect(() => {
      if (!selectedHealKey) return;
      const onKey = (e: KeyboardEvent) => {
        const target = e.target as HTMLElement | null;
        if (target && (target.isContentEditable || ['INPUT', 'TEXTAREA', 'SELECT'].includes(target.tagName))) return;
        if (e.metaKey || e.ctrlKey || e.altKey) return;
        const kind = e.key === '/' ? 'refresh' : e.key === 'Delete' || e.key === 'Backspace' ? 'delete' : null;
        if (!kind) return;
        e.preventDefault();
        e.stopImmediatePropagation();
        useHealSelection.getState().request(kind);
      };
      window.addEventListener('keydown', onKey, true);
      return () => window.removeEventListener('keydown', onKey, true);
    }, [selectedHealKey]);

    // O hides every heal overlay (pins, outlines, the red mask) to look at
    // the result, and brings them back. O cycles the crop guides only in
    // the Crop panel, so it is free here. Leaving the patch shows them again.
    useEffect(() => {
      if (!isHealEditing) return;
      const onKey = (e: KeyboardEvent) => {
        if (e.code !== 'KeyO' || e.repeat) return;
        const target = e.target as HTMLElement | null;
        if (target && (target.isContentEditable || ['INPUT', 'TEXTAREA', 'SELECT'].includes(target.tagName))) return;
        if (e.metaKey || e.ctrlKey || e.altKey || e.shiftKey) return;
        e.preventDefault();
        const state = useHealSelection.getState();
        state.setOverlaysHidden(!state.overlaysHidden);
      };
      window.addEventListener('keydown', onKey, true);
      return () => {
        window.removeEventListener('keydown', onKey, true);
        useHealSelection.getState().setOverlaysHidden(false);
      };
    }, [isHealEditing, activeAiPatchContainerId]);

    const effectiveZoomScale = transformState.scale > 0 ? transformState.scale : 1;
    // One screen pixel in the overlay's units, for marks that keep their
    // size on screen at any zoom.
    const healPx = 1 / effectiveZoomScale;
    const selectedHealSpot = useMemo(
      () => healSpots.find((spot) => spot.key === selectedHealKey) ?? null,
      [healSpots, selectedHealKey],
    );
    // Lightroom's Tool Overlay: Auto shows the pins while the pointer is
    // over the photo, Always keeps them, Never hides them.
    const healPinsVisible =
      isHealEditing &&
      !healOverlaysHidden &&
      (healOverlayMode === 'always' || (healOverlayMode === 'auto' && (isPointerOverCanvas || !!healDrag)));
    const showSelectedHealOutline =
      !!selectedHealSpot &&
      !healOverlaysHidden &&
      (healPinsVisible || healDrag?.key === selectedHealSpot.key || healHover?.key === selectedHealSpot.key);
    // The red mask over a heal patch shows only while painting or over a
    // pin, never sitting over the result.
    const hideHealMask =
      isHealEditing && (healOverlaysHidden || !!healDrag || (!isHealPainting && !hoveredHealKey));

    // Over a pin, the red mask shows just that spot (less what was erased
    // from it after); leaving puts the whole patch back for the next time
    // it shows, so painting never opens on a single spot's mask.
    useEffect(() => {
      if (!hoveredHealKey || !isHealEditing || !onLiveMaskPreview || !activeContainer) return;
      const spot = healSpots.find((s) => s.key === hoveredHealKey);
      const container = activeContainer as AiPatch;
      const subMask = spot ? container.subMasks.find((sm: SubMask) => sm.id === spot.subMaskId) : null;
      const lines = healLines(subMask?.parameters);
      if (!spot || !subMask || !lines) return;
      const own = lines.filter(
        (line, i) => i === spot.lineIndex || (i > spot.lineIndex && line.tool === ToolType.Eraser),
      );
      onLiveMaskPreview({
        ...container,
        adjustments: {},
        opacity: 100,
        subMasks: [{ ...subMask, parameters: { ...subMask.parameters, lines: own } }],
      });
      return () => onLiveMaskPreview({ ...container, adjustments: {}, opacity: 100 });
    }, [hoveredHealKey, isHealEditing, onLiveMaskPreview, activeContainer, healSpots]);

    // What a press at `pos` lands on. The nearest pin within reach wins,
    // wherever spots overlap; then the selected spot's stroke or source
    // (Konva's hit on their invisible copies). Anything else paints.
    const pickHealTarget = useCallback(
      (target: KonvaNode | null | undefined, pos: Coord | null): { spot: HealSpot; part: HealPart } | null => {
        if (!pos || !isHealEditing || healOverlaysHidden) return null;
        const name = target?.name() ?? '';
        if (name === 'heal-delete' && selectedHealSpot) {
          return { spot: selectedHealSpot, part: 'delete' };
        }
        if (healPinsVisible) {
          let nearest: HealSpot | null = null;
          let best = (HEAL_PIN_REACH * healPx) ** 2;
          for (const spot of healSpots) {
            const d = (spot.cx - pos.x) ** 2 + (spot.cy - pos.y) ** 2;
            if (d < best || (d === best && spot.key === selectedHealKey)) {
              best = d;
              nearest = spot;
            }
          }
          if (nearest) return { spot: nearest, part: 'pin' };
        }
        if ((name === 'heal-spot' || name === 'heal-source') && selectedHealSpot) {
          return { spot: selectedHealSpot, part: name === 'heal-spot' ? 'spot' : 'source' };
        }
        return null;
      },
      [isHealEditing, healOverlaysHidden, selectedHealSpot, healPinsVisible, healPx, healSpots, selectedHealKey],
    );

    const healHoverRef = useRef<typeof healHover>(null);
    const updateHealHover = useCallback(
      (target: KonvaNode | null | undefined, pos: Coord | null) => {
        const hit = pickHealTarget(target, pos);
        const next = hit ? { key: hit.spot.key, part: hit.part } : null;
        const prev = healHoverRef.current;
        if (prev?.key === next?.key && prev?.part === next?.part) return;
        healHoverRef.current = next;
        setHealHover(next);
        // Over a pin or the selected spot the photo must not pan: the
        // editor otherwise captures the pointer on press.
        if (!!prev !== !!next) setIsMaskHovered(!!next);
        const stage = target?.getStage();
        if (stage) {
          stage.container().style.cursor = next
            ? next.part === 'spot' || next.part === 'source'
              ? 'move'
              : 'pointer'
            : '';
        }
      },
      [pickHealTarget, setIsMaskHovered],
    );

    useEffect(() => {
      if (isHealEditing || !healHoverRef.current) return;
      healHoverRef.current = null;
      setHealHover(null);
      setIsMaskHovered(false);
    }, [isHealEditing, setIsMaskHovered]);

    // A press on a pin or the selected spot: it selects at once, and if
    // the pointer then moves, drags the spot (or its source) until release.
    // Followed on the window so a drag can leave the canvas.
    const healPressCleanup = useRef<(() => void) | null>(null);
    const beginHealPress = useCallback(
      (stage: KonvaStage, spot: HealSpot, part: 'spot' | 'source', start: Coord) => {
        healPressCleanup.current?.();
        let delta: Offset | null = null;
        const onMove = (ev: MouseEvent | TouchEvent) => {
          stage.setPointersPositions(ev);
          const p = getCanvasPointer(stage);
          if (!p) return;
          const dx = p.x - start.x;
          const dy = p.y - start.y;
          // A press that barely moves is a click: it selects, nothing more.
          if (!delta && dx * dx + dy * dy < (3 * healPx) ** 2) return;
          delta = { x: dx, y: dy };
          setHealDrag({ key: spot.key, part, dx, dy });
          if (ev.cancelable) ev.preventDefault();
        };
        const cleanup = () => {
          window.removeEventListener('mousemove', onMove);
          window.removeEventListener('touchmove', onMove);
          window.removeEventListener('mouseup', onUp);
          window.removeEventListener('touchend', onUp);
          window.removeEventListener('touchcancel', onUp);
          healPressCleanup.current = null;
        };
        const onUp = () => {
          cleanup();
          setHealDrag(null);
          const moved = delta as Offset | null;
          if (!moved) return;
          if (part === 'spot') {
            moveHealSpot(spot, Math.round(moved.x), Math.round(moved.y));
          } else {
            setHealSpotSource(spot, { x: spot.offset.x + moved.x, y: spot.offset.y + moved.y });
          }
        };
        window.addEventListener('mousemove', onMove);
        window.addEventListener('touchmove', onMove, { passive: false });
        window.addEventListener('mouseup', onUp);
        window.addEventListener('touchend', onUp);
        window.addEventListener('touchcancel', onUp);
        healPressCleanup.current = cleanup;
      },
      [getCanvasPointer, healPx, moveHealSpot, setHealSpotSource],
    );
    useEffect(() => () => healPressCleanup.current?.(), []);
    const brushStageSize = (brushSettings?.size ?? 0) / effectiveZoomScale;
    const brushImageSpaceSize = brushStageSize / (imageRenderSize.scale || 1);

    const isBrushActive =
      (isMasking || isAiEditing) &&
      (activeSubMask?.type === Mask.Brush ||
        activeSubMask?.type === Mask.Flow ||
        activeSubMask?.type === Mask.AiPaint ||
        // Clipped has no click interaction of its own, so the brush is
        // always live on it: refine strokes add/erase from the selection.
        activeSubMask?.type === Mask.Clipped);
    const activeLineFlow = activeSubMask?.type === Mask.Flow ? (activeSubMask?.parameters?.flow ?? 10) : undefined;
    const brushCursorPreview = useMemo(() => {
      const radius = Math.max(0.1, brushStageSize / 2);
      const feather = Math.max(0, Math.min(1, (brushSettings?.feather ?? 0) / 100));
      const subMaskOpacity = Math.max(0, Math.min(1, (activeSubMask?.opacity ?? 100) / 100));
      const containerOpacity =
        activeContainer && 'opacity' in activeContainer && typeof activeContainer.opacity === 'number'
          ? Math.max(0, Math.min(1, activeContainer.opacity / 100))
          : 1;
      const flowOpacity =
        activeSubMask?.type === Mask.Flow ? Math.max(0, Math.min(1, (activeSubMask.parameters?.flow ?? 10) / 100)) : 1;
      const alpha = Math.max(0, Math.min(0.5, 0.5 * subMaskOpacity * containerOpacity * flowOpacity));

      const isEraser = isAltPressed ? baseTool !== ToolType.Eraser : baseTool === ToolType.Eraser;

      const strokeColor = isEraser
        ? (a: number) => `rgba(244, 63, 94, ${a.toFixed(3)})`
        : (a: number) => `rgba(14, 165, 233, ${a.toFixed(3)})`;

      if (feather <= 0.001) {
        return {
          fill: strokeColor(alpha),
          radius,
        };
      }

      const innerStop = 1 - feather;
      const colorStops: Array<number | string> = [0, strokeColor(alpha)];

      if (innerStop > 0.001) {
        colorStops.push(innerStop, strokeColor(alpha));
      }

      for (const t of [0.25, 0.5, 0.75, 1]) {
        const smoothstep = t * t * (3 - 2 * t);
        const intensity = 1 - smoothstep;
        colorStops.push(Math.min(1, innerStop + feather * t), strokeColor(alpha * intensity));
      }

      return {
        colorStops,
        radius,
      };
    }, [
      activeContainer,
      activeSubMask?.opacity,
      activeSubMask?.parameters?.flow,
      activeSubMask?.type,
      brushSettings?.feather,
      brushStageSize,
      baseTool,
      isAltPressed,
    ]);
    const isAiSubjectActive =
      (isMasking || isAiEditing) &&
      (activeSubMask?.type === Mask.AiSubject || activeSubMask?.type === Mask.QuickEraser);
    const isParametricActive =
      (isMasking || isAiEditing) && (activeSubMask?.type === Mask.Color || activeSubMask?.type === Mask.Luminance);
    const isInitialDrawing = (isMasking || isAiEditing) && activeSubMask?.parameters?.isInitialDraw === true;

    const isToolActive = isBrushActive || isAiSubjectActive || isInitialDrawing || isParametricActive;

    useEffect(() => {
      if (maskOverlayUrl && (isMasking || isAiEditing || isSkyEditing)) {
        setDisplayedMaskUrl(maskOverlayUrl);
      } else {
        setDisplayedMaskUrl(null);
      }
    }, [maskOverlayUrl, isMasking, isAiEditing, isSkyEditing]);

    useEffect(() => {
      if (isToolActive) {
        return;
      }
      isDrawing.current = false;
      drawingStageRef.current = null;
      dragStartPointer.current = null;
      currentLine.current = null;
      lastBrushPoint.current = null;
      setIsHealPainting(false);
      setPreviewBox(null);
      previewBoxRef.current = null;
      setLocalInitialDrawParams(null);
    }, [isToolActive]);

    useEffect(() => {
      if (!isMasking && !isAiEditing) {
      }
    }, [isMasking, isAiEditing]);

    useEffect(() => {
      const clearTouchInteraction = () => {
        setIsMaskTouchInteracting(false);
      };

      window.addEventListener('touchend', clearTouchInteraction);
      window.addEventListener('touchcancel', clearTouchInteraction);

      return () => {
        window.removeEventListener('touchend', clearTouchInteraction);
        window.removeEventListener('touchcancel', clearTouchInteraction);
      };
    }, [setIsMaskTouchInteracting]);

    const sortedSubMasks = useMemo(() => {
      if (!activeContainer) {
        return [];
      }
      const activeId = isMasking ? activeMaskId : activeAiSubMaskId;
      const selectedMask = activeContainer.subMasks.find((m: SubMask) => m.id === activeId);
      const otherMasks = activeContainer.subMasks.filter((m: SubMask) => m.id !== activeId);
      return selectedMask ? [...otherMasks, selectedMask] : activeContainer.subMasks;
    }, [activeContainer, activeMaskId, activeAiSubMaskId, isMasking, isAiEditing]);

    useEffect(() => {
      if (isCropping && uncroppedAdjustedPreviewUrl) {
        const timer = setTimeout(() => setIsCropViewVisible(true), 10);
        return () => clearTimeout(timer);
      } else {
        setIsCropViewVisible(false);
      }
    }, [isCropping, uncroppedAdjustedPreviewUrl]);

    const handleWbClick = useCallback(
      (e: any) => {
        if (!isWbPickerActive || !finalPreviewUrl || !onWbPicked) return;

        const stage = e.target.getStage();
        const pointerPos = getCanvasPointer(stage);
        if (!pointerPos) return;

        const x = pointerPos.x / imageRenderSize.scale;
        const y = pointerPos.y / imageRenderSize.scale;

        const imgLogicalWidth = imageRenderSize.width / imageRenderSize.scale;
        const imgLogicalHeight = imageRenderSize.height / imageRenderSize.scale;

        if (x < 0 || x > imgLogicalWidth || y < 0 || y > imgLogicalHeight) return;

        const img = new Image();
        img.crossOrigin = 'Anonymous';
        img.src = finalPreviewUrl;

        img.onload = () => {
          const radius = 5;
          const side = radius * 2 + 1;

          const canvas = document.createElement('canvas');
          canvas.width = side;
          canvas.height = side;
          const ctx = canvas.getContext('2d', { willReadFrequently: true });
          if (!ctx) return;

          const scaleX = img.width / imgLogicalWidth;
          const scaleY = img.height / imgLogicalHeight;
          const srcX = Math.floor(x * scaleX);
          const srcY = Math.floor(y * scaleY);

          const startX = Math.max(0, srcX - radius);
          const startY = Math.max(0, srcY - radius);
          const endX = Math.min(img.width, srcX + radius + 1);
          const endY = Math.min(img.height, srcY + radius + 1);
          const sw = endX - startX;
          const sh = endY - startY;

          if (sw <= 0 || sh <= 0) return;

          ctx.drawImage(img, startX, startY, sw, sh, 0, 0, sw, sh);

          const imageData = ctx.getImageData(0, 0, sw, sh);
          const data = imageData.data;

          let rTotal = 0,
            gTotal = 0,
            bTotal = 0;
          let count = 0;

          for (let i = 0; i < data.length; i += 4) {
            rTotal += data[i];
            gTotal += data[i + 1];
            bTotal += data[i + 2];
            count++;
          }

          if (count === 0) return;

          const avgR = rTotal / count;
          const avgG = gTotal / count;
          const avgB = bTotal / count;

          const linR = Math.pow(avgR / 255.0, 2.2);
          const linG = Math.pow(avgG / 255.0, 2.2);
          const linB = Math.pow(avgB / 255.0, 2.2);

          const sumRB = linR + linB;
          const deltaTemp = sumRB > 0.0001 ? ((linB - linR) / sumRB) * 125.0 : 0;

          const linM = sumRB / 2.0;
          const sumGM = linG + linM;
          const deltaTint = sumGM > 0.0001 ? ((linG - linM) / sumGM) * 400.0 : 0;

          const clamp = (v: number) => Math.max(-100, Math.min(100, v));
          setAdjustments((prev: Adjustments) => {
            if (prev.processVersion === 3) {
              // V3's warmth and tint are gains in cone space: warmth moves
              // log2(R/B) by 0.012 per step, tint moves log2(G/sqrt(RB)) by
              // -0.006. Solve for the neutral directly. The rendering between
              // here and the screen compresses ratios, so this undershoots
              // slightly and a second click refines it.
              const floor = 1e-4;
              const [r, g, b] = [linR, linG, linB].map((v) => Math.max(v, floor));
              const v3 = { ...(prev.v3 || {}) } as any;
              v3.temperature = clamp((v3.temperature || 0) - Math.log2(r / b) / 0.012);
              v3.tint = clamp((v3.tint || 0) + Math.log2(g / Math.sqrt(r * b)) / 0.006);
              return { ...prev, v3 };
            }
            return {
              ...prev,
              temperature: clamp((prev.temperature || 0) + deltaTemp),
              tint: clamp((prev.tint || 0) + deltaTint),
            };
          });

          onWbPicked();
        };
      },
      [isWbPickerActive, finalPreviewUrl, imageRenderSize, onWbPicked, setAdjustments, getCanvasPointer],
    );

    // Color Mixer eyedropper: sample the photo BACKEND-side at the click.
    // The frontend preview is stale or empty under the WGPU renderer, so
    // reading its pixels silently sampled garbage (everything keyed red).
    const handleMixerClick = useCallback(
      (e: any) => {
        if (!isMixerPickerActive || !onMixerBandPicked) return;

        const stage = e.target.getStage();
        const pointerPos = getCanvasPointer(stage);
        if (!pointerPos) return;

        const { scale } = imageRenderSize;
        const crop = adjustments.crop;
        const isPercent = crop?.unit === '%';
        const cropX = crop ? (isPercent ? (crop.x / 100) * effectiveImageDimensions.width : crop.x) : 0;
        const cropY = crop ? (isPercent ? (crop.y / 100) * effectiveImageDimensions.height : crop.y) : 0;
        const x = pointerPos.x / scale + cropX;
        const y = pointerPos.y / scale + cropY;

        import('@tauri-apps/api/core').then(({ invoke }) =>
          invoke('sample_image_color', { x, y, jsAdjustments: adjustments })
            .then((hsv: any) => {
              console.error('[mixer-debug] sampled', hsv);
              onMixerBandPicked(hsv as [number, number, number]);
            })
            .catch((err) => console.error('[mixer] sample failed:', err)),
        );
      },
      [
        isMixerPickerActive,
        imageRenderSize,
        adjustments,
        effectiveImageDimensions,
        onMixerBandPicked,
        getCanvasPointer,
      ],
    );

    const handleStart = useCallback(
      (e: any) => {
        if (e.evt && typeof e.evt.button === 'number' && e.evt.button !== 0) {
          return;
        }

        if (e.evt && e.evt.cancelable) e.evt.preventDefault();

        if (isWbPickerActive) {
          handleWbClick(e);
          return;
        }

        if (isMixerPickerActive) {
          handleMixerClick(e);
          return;
        }

        if (isHealEditing) {
          const stage = e.target.getStage();
          const pos = stage ? getCanvasPointer(stage) : null;
          const hit = pickHealTarget(e.target, pos);
          if (hit && pos && hit.part !== 'delete') {
            selectHeal({
              key: hit.spot.key,
              patchId: hit.spot.patchId,
              subMaskId: hit.spot.subMaskId,
              lineIndex: hit.spot.lineIndex,
            });
            beginHealPress(stage, hit.spot, hit.part === 'source' ? 'source' : 'spot', pos);
            return;
          }
          // Painting a new spot, or pressing off the spots, lets the
          // selected one go.
          selectHeal(null);
        }

        if (isParametricActive && activeSubMask) {
          const pos = getCanvasPointer(e.target.getStage());
          if (!pos) return;

          const { scale } = imageRenderSize;
          const crop = adjustments.crop;
          const isPercent = crop?.unit === '%';
          const cropX = crop ? (isPercent ? (crop.x / 100) * effectiveImageDimensions.width : crop.x) : 0;
          const cropY = crop ? (isPercent ? (crop.y / 100) * effectiveImageDimensions.height : crop.y) : 0;

          const x = pos.x / scale + cropX;
          const y = pos.y / scale + cropY;

          let newParams = { ...activeSubMask.parameters };
          if (activeSubMask.type === Mask.Color) {
            let prior: Array<ColorSample> = Array.isArray(newParams.samples) ? newParams.samples : [];
            // A mask from before multi-sample keeps its one click as
            // targetX/Y; count it, so Option-click subtracts from it.
            if (prior.length === 0 && newParams.swatchHue === undefined && (newParams.targetX ?? -10000) > -1000) {
              prior = [{ x: newParams.targetX, y: newParams.targetY }];
            }
            const shift = !!(e.evt && (e.evt as MouseEvent).shiftKey);
            const option = !!(e.evt && (e.evt as MouseEvent).altKey);
            // Photoshop's clicks: Shift-click adds a sample (an area, when
            // contiguous), Option-click takes one away, a plain click starts
            // a fresh selection. Sampling a color also leaves swatch mode.
            newParams.samples =
              shift || (option && prior.length > 0)
                ? addColorSample(prior, option ? { x, y, subtract: true } : { x, y })
                : [{ x, y }];
            delete newParams.swatchHue;
            delete newParams.swatchWidth;
          }
          // The point a selection falls back to with no samples left: never
          // one that was clicked to take a colour away.
          const subtracting = activeSubMask.type === Mask.Color && newParams.samples.at(-1)?.subtract;
          if (!subtracting) {
            newParams.targetX = x;
            newParams.targetY = y;
          }
          // The orientation these points were clicked under, which the backend
          // needs to find them on the photo. The mask itself is placed with the
          // photo's current orientation, so it follows later turns and flips.
          newParams.rotation = adjustments.rotation || 0;
          newParams.flipHorizontal = adjustments.flipHorizontal || false;
          newParams.flipVertical = adjustments.flipVertical || false;
          newParams.orientationSteps = adjustments.orientationSteps || 0;
          delete newParams.isInitialDraw;

          const activeId = isMasking ? activeMaskId : activeAiSubMaskId;
          // Diagnostic (reaches app.log): proves the click registered and
          // which sub-mask received the sample.
          console.error('[ai-debug] parametric sample registered', {
            type: activeSubMask.type,
            id: activeId,
            x: Math.round(x),
            y: Math.round(y),
          });
          updateSubMask(activeId, { parameters: newParams });
          return;
        }

        if (isInitialDrawing && activeSubMask) {
          isDrawing.current = true;
          drawingStageRef.current = e.target.getStage();
          const pos = getCanvasPointer(e.target.getStage());
          if (!pos) return;

          const { scale } = imageRenderSize;
          const crop = adjustments.crop;
          const isPercent = crop?.unit === '%';
          const cropX = crop ? (isPercent ? (crop.x / 100) * effectiveImageDimensions.width : crop.x) : 0;
          const cropY = crop ? (isPercent ? (crop.y / 100) * effectiveImageDimensions.height : crop.y) : 0;

          const x = pos.x / scale + cropX;
          const y = pos.y / scale + cropY;

          dragStartPointer.current = { x, y };

          let initialParams = { ...activeSubMask.parameters };

          if (activeSubMask.type === Mask.Radial) {
            initialParams = {
              ...initialParams,
              centerX: x,
              centerY: y,
              radiusX: 0,
              radiusY: 0,
              rotation: 0,
            };
          } else if (activeSubMask.type === Mask.Linear) {
            initialParams = {
              ...initialParams,
              startX: x,
              startY: y,
              endX: x,
              endY: y,
              range: 0,
            };
          }

          setLocalInitialDrawParams(initialParams);
          return;
        }

        if (isToolActive) {
          const stage = e.target.getStage();
          const pos = getCanvasPointer(stage);
          if (!pos) {
            isDrawing.current = false;
            currentLine.current = null;
            setPreviewBox(null);
            previewBoxRef.current = null;
            return;
          }

          if (isAiSubjectActive) {
            subjectExcludeRef.current = !!(e.evt.shiftKey || e.evt.altKey || activeSubMask?.parameters.selectionMode === 'exclude');
            isDrawing.current = true;
            drawingStageRef.current = stage;
            const newBox = { start: pos, end: pos };
            previewBoxRef.current = newBox;
            setPreviewBox(newBox);
            return;
          }

          const isAltPressed = e.evt.altKey;
          let effectiveTool;

          if (isAiSubjectActive) {
            effectiveTool = ToolType.AiSeletor;
          } else if (isAltPressed) {
            effectiveTool = baseTool === ToolType.Brush ? ToolType.Eraser : ToolType.Brush;
          } else {
            effectiveTool = baseTool;
          }
          const isShiftClick = isBrushActive && e.evt.shiftKey && lastBrushPoint.current;

          if (isShiftClick) {
            const { scale } = imageRenderSize;
            const crop = adjustments.crop;
            const isPercent = crop?.unit === '%';
            const cropX = crop ? (isPercent ? (crop.x / 100) * effectiveImageDimensions.width : crop.x) : 0;
            const cropY = crop ? (isPercent ? (crop.y / 100) * effectiveImageDimensions.height : crop.y) : 0;

            const startImageSpace = lastBrushPoint.current!;
            const endImageSpace = {
              x: pos.x / scale + cropX,
              y: pos.y / scale + cropY,
            };

            const dx = endImageSpace.x - startImageSpace.x;
            const dy = endImageSpace.y - startImageSpace.y;
            const distance = Math.sqrt(dx * dx + dy * dy);
            const steps = Math.max(Math.ceil(distance), 2);
            const interpolatedPoints: Coord[] = [];
            for (let i = 0; i <= steps; i++) {
              const t = i / steps;
              interpolatedPoints.push({
                x: startImageSpace.x + dx * t,
                y: startImageSpace.y + dy * t,
              });
            }

            const imageSpaceLine: DrawnLine = {
              brushSize: brushImageSpaceSize,
              feather: brushSettings?.feather ? brushSettings?.feather / 100 : 0,
              flow: activeLineFlow,
              points: interpolatedPoints,
              tool: effectiveTool,
            };

            const activeId = isMasking ? activeMaskId : activeAiSubMaskId;
            const existingLines = activeSubMask?.parameters?.lines || [];

            updateSubMask(activeId, {
              parameters: {
                ...activeSubMask?.parameters,
                lines: [...existingLines, imageSpaceLine],
              },
            });

            lastBrushPoint.current = endImageSpace;
            isDrawing.current = false;
            currentLine.current = null;
            return;
          }

          isDrawing.current = true;
          drawingStageRef.current = stage;
          if (isHealEditing && isBrushActive) setIsHealPainting(true);

          const newLine: DrawnLine = {
            brushSize: isBrushActive && brushSettings?.size ? brushStageSize : 2,
            points: [pos],
            tool: effectiveTool,
          };
          currentLine.current = newLine;
        } else {
          if (e.target === e.target.getStage()) {
            if (isMasking) {
              onSelectMask(null);
            }
            if (isAiEditing) {
              onSelectAiSubMask(null);
            }
          }
        }
      },
      [
        isWbPickerActive,
        handleWbClick,
        isMixerPickerActive,
        handleMixerClick,
        isInitialDrawing,
        isBrushActive,
        activeLineFlow,
        isAiSubjectActive,
        isParametricActive,
        brushSettings,
        onSelectMask,
        onSelectAiSubMask,
        isMasking,
        isAiEditing,
        imageRenderSize,
        adjustments,
        activeMaskId,
        activeAiSubMaskId,
        activeSubMask,
        updateSubMask,
        effectiveImageDimensions,
        isToolActive,
        brushImageSpaceSize,
        brushStageSize,
        baseTool,
        getCanvasPointer,
        isHealEditing,
        pickHealTarget,
        selectHeal,
        beginHealPress,
      ],
    );

    const handleMove = useCallback(
      (e: any) => {
        if (isWbPickerActive || isMixerPickerActive) {
          const stage = e.target?.getStage?.();
          const pointer = stage ? getCanvasPointer(stage) : null;
          const rect = canvasHostRef.current?.getBoundingClientRect();
          const native = e.evt as MouseEvent | TouchEvent | undefined;
          const client =
            native && 'clientX' in native
              ? { x: (native as MouseEvent).clientX, y: (native as MouseEvent).clientY }
              : null;
          if (pointer && rect && client && imageRenderSize.scale > 0) {
            setPickerHover({
              screen: { x: client.x - rect.left, y: client.y - rect.top },
              image: { x: pointer.x / imageRenderSize.scale, y: pointer.y / imageRenderSize.scale },
            });
          }
          return;
        }

        let pos;
        if (e && typeof e.target?.getStage === 'function') {
          const stage = e.target.getStage();
          pos = getCanvasPointer(stage);
        } else if (e && (e.clientX != null || (e.touches && e.touches[0]))) {
          const stage = drawingStageRef.current;
          if (stage) {
            stage.setPointersPositions(e);
            pos = getCanvasPointer(stage);
          }
        }

        if (
          isHealEditing &&
          typeof e?.target?.getStage === 'function' &&
          !isDrawing.current &&
          !healPressCleanup.current
        ) {
          updateHealHover(e.target, pos ?? null);
        }

        if (isToolActive) {
          if (pos) {
            setCursorPreview({ x: pos.x, y: pos.y, visible: true });
          } else {
            setCursorPreview((p: CursorPreview) => ({ ...p, visible: false }));
          }
        }

        if (!isDrawing.current || !isToolActive) {
          return;
        }

        if (isAiSubjectActive && previewBoxRef.current) {
          const updatedBox = { ...previewBoxRef.current, end: pos };
          previewBoxRef.current = updatedBox;
          setPreviewBox(updatedBox);
          if (e.evt && e.evt.cancelable) e.evt.preventDefault();
          return;
        }

        if (isInitialDrawing && dragStartPointer.current && activeSubMask && localInitialDrawParams) {
          const stage =
            drawingStageRef.current || (e && typeof e.target?.getStage === 'function' ? e.target.getStage() : null);
          if (!stage) return;
          const pointerPos = getCanvasPointer(stage);
          if (!pointerPos) return;

          const { scale } = imageRenderSize;
          const crop = adjustments.crop;
          const isPercent = crop?.unit === '%';
          const cropX = crop ? (isPercent ? (crop.x / 100) * effectiveImageDimensions.width : crop.x) : 0;
          const cropY = crop ? (isPercent ? (crop.y / 100) * effectiveImageDimensions.height : crop.y) : 0;

          const x = pointerPos.x / scale + cropX;
          const y = pointerPos.y / scale + cropY;

          const distX = x - dragStartPointer.current.x;
          const distY = y - dragStartPointer.current.y;
          const screenThreshold = 15;
          if (Math.sqrt(distX * distX + distY * distY) < screenThreshold / scale) {
            return;
          }

          let updatedParams = { ...localInitialDrawParams };

          if (activeSubMask.type === Mask.Radial) {
            updatedParams.radiusX = Math.max(1, Math.abs(x - dragStartPointer.current.x));
            updatedParams.radiusY = Math.max(1, Math.abs(y - dragStartPointer.current.y));
          } else if (activeSubMask.type === Mask.Linear) {
            const dx = x - dragStartPointer.current.x;
            const dy = y - dragStartPointer.current.y;
            const R = Math.max(1, Math.sqrt(dx * dx + dy * dy));

            const px = -dy / R;
            const py = dx / R;
            const handleDist = Math.min(effectiveImageDimensions.width, effectiveImageDimensions.height) * 0.2;

            updatedParams.startX = dragStartPointer.current.x + px * handleDist;
            updatedParams.startY = dragStartPointer.current.y + py * handleDist;
            updatedParams.endX = dragStartPointer.current.x - px * handleDist;
            updatedParams.endY = dragStartPointer.current.y - py * handleDist;
            updatedParams.range = R;
          }

          setLocalInitialDrawParams(updatedParams);

          if (onLiveMaskPreview && activeContainer && activeSubMask) {
            const previewSubMask = {
              ...activeSubMask,
              parameters: updatedParams,
            };
            const previewContainer = {
              ...activeContainer,
              subMasks: activeContainer.subMasks.map((sm: SubMask) =>
                sm.id === activeSubMask.id ? previewSubMask : sm,
              ),
            };
            onLiveMaskPreview(previewContainer);
          }

          const activeId = isMasking ? activeMaskId : activeAiSubMaskId;
          if (activeId) {
            updateSubMask(activeId, { parameters: updatedParams });
          }

          if (e.evt && e.evt.cancelable) e.evt.preventDefault();
          return;
        }

        if (!pos) {
          return;
        }

        if (currentLine.current) {
          const lastPoint = currentLine.current.points[currentLine.current.points.length - 1];
          if (lastPoint) {
            const dx = pos.x - lastPoint.x;
            const dy = pos.y - lastPoint.y;
            if (dx * dx + dy * dy < 4) {
              if (e.evt && e.evt.cancelable) e.evt.preventDefault();
              return;
            }
          }

          const updatedLine = {
            ...currentLine.current,
            points: [...currentLine.current.points, pos],
          };
          currentLine.current = updatedLine;

          if (onLiveMaskPreview && activeContainer && activeSubMask && isBrushActive) {
            const { scale } = imageRenderSize;
            const crop = adjustments.crop;
            const isPercent = crop?.unit === '%';
            const cropX = crop ? (isPercent ? (crop.x / 100) * effectiveImageDimensions.width : crop.x) : 0;
            const cropY = crop ? (isPercent ? (crop.y / 100) * effectiveImageDimensions.height : crop.y) : 0;

            const isAltPressedDuringMove = (window as any).altKeyDown || false;
            let effectiveToolForPreview;

            if (isAltPressedDuringMove) {
              effectiveToolForPreview = baseTool === ToolType.Brush ? ToolType.Eraser : ToolType.Brush;
            } else {
              effectiveToolForPreview = baseTool;
            }

            const imageSpaceLine: DrawnLine = {
              brushSize: brushImageSpaceSize,
              feather: brushSettings?.feather ? brushSettings?.feather / 100 : 0,
              flow: activeLineFlow,
              points: updatedLine.points.map((p: Coord) => ({
                x: p.x / scale + cropX,
                y: p.y / scale + cropY,
              })),
              tool: effectiveToolForPreview,
            };

            const existingLines = activeSubMask.parameters?.lines || [];
            const previewSubMask = {
              ...activeSubMask,
              parameters: {
                ...activeSubMask.parameters,
                lines: [...existingLines, imageSpaceLine],
              },
            };

            const previewContainer = {
              ...activeContainer,
              subMasks: activeContainer.subMasks.map((sm: SubMask) =>
                sm.id === activeSubMask.id ? previewSubMask : sm,
              ),
            };

            onLiveMaskPreview(previewContainer);
          }
          if (e.evt && e.evt.cancelable) e.evt.preventDefault();
        }
      },
      [
        isToolActive,
        isWbPickerActive,
        isInitialDrawing,
        activeMaskId,
        activeAiSubMaskId,
        updateSubMask,
        onLiveMaskPreview,
        activeContainer,
        activeSubMask,
        isBrushActive,
        activeLineFlow,
        isAiSubjectActive,
        imageRenderSize,
        adjustments.crop,
        effectiveImageDimensions,
        brushSettings,
        isMasking,
        localInitialDrawParams,
        brushImageSpaceSize,
        baseTool,
        getCanvasPointer,
        isHealEditing,
        updateHealHover,
      ],
    );

    const handleUp = useCallback(() => {
      setIsHealPainting(false);
      if (!isDrawing.current) {
        return;
      }

      if (isInitialDrawing && activeSubMask) {
        isDrawing.current = false;
        const activeId = isMasking ? activeMaskId : activeAiSubMaskId;

        const newParams = { ...localInitialDrawParams };
        delete newParams.isInitialDraw;

        if (activeSubMask.type === Mask.Radial && newParams.radiusX < 10 && newParams.radiusY < 10) {
          newParams.radiusX = 100;
          newParams.radiusY = 100;
        } else if (activeSubMask.type === Mask.Linear) {
          if (!newParams.range || newParams.range < 10) {
            const handleDist = Math.min(effectiveImageDimensions.width, effectiveImageDimensions.height) * 0.2;
            newParams.startX = dragStartPointer.current!.x + handleDist;
            newParams.startY = dragStartPointer.current!.y;
            newParams.endX = dragStartPointer.current!.x - handleDist;
            newParams.endY = dragStartPointer.current!.y;
            newParams.range = 100;
          }
        }

        updateSubMask(activeId, { parameters: newParams });
        setLocalInitialDrawParams(null);
        dragStartPointer.current = null;
        return;
      }

      if (!currentLine.current && !(isAiSubjectActive && previewBoxRef.current)) {
        return;
      }

      if (isAiSubjectActive && previewBoxRef.current) {
        const wasDrawing = isDrawing.current;
        isDrawing.current = false;
        const box = previewBoxRef.current;
        previewBoxRef.current = null;
        setPreviewBox(null);
        drawingStageRef.current = null;

        if (!wasDrawing || !box) {
          return;
        }

        const { scale } = imageRenderSize;
        const crop = adjustments.crop;
        const isPercent = crop?.unit === '%';
        const cropX = crop ? (isPercent ? (crop.x / 100) * effectiveImageDimensions.width : crop.x) : 0;
        const cropY = crop ? (isPercent ? (crop.y / 100) * effectiveImageDimensions.height : crop.y) : 0;

        const activeId = isMasking ? activeMaskId : activeAiSubMaskId;

        let startPoint = { x: box.start.x / scale + cropX, y: box.start.y / scale + cropY };
        let endPoint = { x: box.end.x / scale + cropX, y: box.end.y / scale + cropY };

        const dx = box.end.x - box.start.x;
        const dy = box.end.y - box.start.y;
        if (Math.sqrt(dx * dx + dy * dy) < 5) {
          endPoint = { x: startPoint.x, y: startPoint.y };
        }

        if (activeId) {
          if (activeSubMask?.type !== Mask.AiSubject) updateSubMask(activeId, {
            parameters: {
              ...activeSubMask?.parameters,
              startX: startPoint.x,
              startY: startPoint.y,
              endX: endPoint.x,
              endY: endPoint.y,
            },
          });
        }

        if (activeSubMask?.type === Mask.QuickEraser && onQuickErase) {
          onQuickErase(activeId, startPoint, endPoint);
        } else if (activeSubMask?.type === Mask.AiSubject && onGenerateAiMask) {
          onGenerateAiMask(activeId, startPoint, endPoint, subjectExcludeRef.current);
        }
        return;
      }

      const wasDrawing = isDrawing.current;
      isDrawing.current = false;
      const line = currentLine.current;
      currentLine.current = null;
      drawingStageRef.current = null;

      if (!wasDrawing || !line) {
        return;
      }

      const { scale } = imageRenderSize;
      const crop = adjustments.crop;
      const isPercent = crop?.unit === '%';
      const cropX = crop ? (isPercent ? (crop.x / 100) * effectiveImageDimensions.width : crop.x) : 0;
      const cropY = crop ? (isPercent ? (crop.y / 100) * effectiveImageDimensions.height : crop.y) : 0;

      const activeId = isMasking ? activeMaskId : activeAiSubMaskId;

      if (isBrushActive) {
        const wasAltPressed = (window as any).altKeyDown || false;
        const effectiveToolForFinal = wasAltPressed
          ? baseTool === ToolType.Brush
            ? ToolType.Eraser
            : ToolType.Brush
          : baseTool;

        const imageSpaceLine: DrawnLine = {
          brushSize: brushImageSpaceSize,
          feather: brushSettings?.feather ? brushSettings?.feather / 100 : 0,
          flow: activeLineFlow,
          points: line.points.map((p: Coord) => ({
            x: p.x / scale + cropX,
            y: p.y / scale + cropY,
          })),
          tool: effectiveToolForFinal,
        };

        const existingLines = activeSubMask?.parameters.lines || [];
        const allLines = [...existingLines, imageSpaceLine];

        updateSubMask(activeId, {
          parameters: {
            ...activeSubMask?.parameters,
            lines: allLines,
          },
        });

        // AI Paint: the rough strokes become a SAM prompt on release.
        if (activeSubMask?.type === Mask.AiPaint && onGenerateAiPaintMask) {
          onGenerateAiPaintMask(activeId, allLines);
        }

        const lastPoint = line.points[line.points.length - 1];
        if (lastPoint) {
          lastBrushPoint.current = {
            x: lastPoint.x / scale + cropX,
            y: lastPoint.y / scale + cropY,
          };
        }
      }
    }, [
      isInitialDrawing,
      activeAiSubMaskId,
      activeMaskId,
      activeSubMask,
      adjustments.crop,
      brushSettings,
      imageRenderSize.scale,
      isAiEditing,
      isBrushActive,
      activeLineFlow,
      isMasking,
      onGenerateAiMask,
      onGenerateAiPaintMask,
      onQuickErase,
      updateSubMask,
      effectiveImageDimensions,
      localInitialDrawParams,
      brushImageSpaceSize,
      brushStageSize,
      baseTool,
    ]);

    const handleMouseEnter = useCallback(() => {
      setIsPointerOverCanvas(true);
      if (isToolActive) {
        setCursorPreview((p: CursorPreview) => ({ ...p, visible: true }));
      }
    }, [isToolActive]);

    const handleMouseLeave = useCallback(
      (e: KonvaEventObject<MouseEvent>) => {
        setIsPointerOverCanvas(false);
        setCursorPreview((p: CursorPreview) => ({ ...p, visible: false }));
        setPickerHover(null);
        if (healHoverRef.current && !healPressCleanup.current) updateHealHover(e?.target, null);
      },
      [updateHealHover],
    );

    useEffect(() => {
      if (!isToolActive) return;

      function onGlobalMove(e: MouseEvent | TouchEvent) {
        if (!isDrawing.current) return;
        // A move over the stage reaches handleMove through the stage's own
        // handler; this one takes only a drag that has left it, so no move
        // is handled (and no sub-mask updated) twice.
        const host = drawingStageRef.current?.container?.();
        if (host && e.target instanceof Node && host.contains(e.target)) return;
        handleMove(e);
      }

      function onGlobalUp() {
        if (!isDrawing.current) return;
        handleUp();
      }

      window.addEventListener('mousemove', onGlobalMove, { passive: false });
      window.addEventListener('mouseup', onGlobalUp);
      window.addEventListener('touchmove', onGlobalMove, { passive: false });
      window.addEventListener('touchcancel', onGlobalUp);
      return () => {
        window.removeEventListener('mousemove', onGlobalMove);
        window.removeEventListener('mouseup', onGlobalUp);
        window.removeEventListener('touchmove', onGlobalMove);
        window.removeEventListener('touchcancel', onGlobalUp);
      };
    }, [isToolActive, handleMove, handleUp]);

    const handleStraightenMouseDown = (e: any) => {
      if (e.evt.button !== 0 && !e.evt.touches) {
        return;
      }

      isStraightening.current = true;
      const pos = e.target.getStage().getPointerPosition();
      setStraightenLine({ start: pos, end: pos });
    };

    const handleStraightenMouseMove = (e: any) => {
      if (!isStraightening.current) {
        return;
      }

      const pos = e.target.getStage().getPointerPosition();
      setStraightenLine((prev: any) => ({ ...prev, end: pos }));
      if (e.evt && e.evt.cancelable) e.evt.preventDefault();
    };

    const handleStraightenMouseUp = () => {
      if (!isStraightening.current) {
        return;
      }
      isStraightening.current = false;
      if (
        !straightenLine ||
        (straightenLine.start.x === straightenLine.end.x && straightenLine.start.y === straightenLine.start.y)
      ) {
        setStraightenLine(null);
        return;
      }

      const { start, end } = straightenLine;
      const { rotation = 0 } = adjustments;
      const theta_rad = (rotation * Math.PI) / 180;
      const cos_t = Math.cos(theta_rad);
      const sin_t = Math.sin(theta_rad);
      const width = uncroppedImageRenderSize?.width ?? 0;
      const height = uncroppedImageRenderSize?.height ?? 0;
      const cx = width / 2;
      const cy = height / 2;

      const unrotate = (p: Coord) => {
        const x = p.x - cx;
        const y = p.y - cy;
        return {
          x: cx + x * cos_t + y * sin_t,
          y: cy - x * sin_t + y * cos_t,
        };
      };

      const start_unrotated = unrotate(start);
      const end_unrotated = unrotate(end);
      const dx = end_unrotated.x - start_unrotated.x;
      const dy = end_unrotated.y - start_unrotated.y;
      const angle = Math.atan2(dy, dx) * (180 / Math.PI);
      let targetAngle;

      if (angle > -45 && angle <= 45) {
        targetAngle = 0;
      } else if (angle > 45 && angle <= 135) {
        targetAngle = 90;
      } else if (angle > 135 || angle <= -135) {
        targetAngle = 180;
      } else {
        targetAngle = -90;
      }

      let correction = targetAngle - angle;
      if (correction > 180) {
        correction -= 360;
      }
      if (correction < -180) {
        correction += 360;
      }

      onStraighten(correction);
      setStraightenLine(null);
    };

    const handleStraightenMouseLeave = () => {
      if (isStraightening.current) {
        isStraightening.current = false;
        setStraightenLine(null);
      }
    };

    const cropPreviewUrl = uncroppedAdjustedPreviewUrl || selectedImage.thumbnailUrl;
    const originalSrc = transformedOriginalUrl;
    const isShowingOriginal = showOriginal && !!originalSrc;

    useEffect(() => {
      if (!originalSrc) {
        setOriginalLoaded(false);
        return;
      }

      const img = new Image();
      img.src = originalSrc;

      if (img.complete) {
        setOriginalLoaded(true);
      } else {
        setOriginalLoaded(false);
        img.onload = () => setOriginalLoaded(true);
      }

      return () => {
        img.onload = null;
      };
    }, [originalSrc]);

    const currentTarget = finalPreviewUrl || selectedImage.thumbnailUrl;
    const baseIsReady = displayState.base === currentTarget && !displayState.fade;

    const visiblePatch = interactivePatch ?? (baseIsReady ? null : retainedPatchRef.current);

    // Zoomed in, the full-detail tile is drawn by the editor under this
    // layer, at its size on screen; the picture here leaves a hole for it,
    // half a pixel smaller than the tile so no seam shows.
    const tileHole = useMemo(() => {
      if (!zoomTile || interactivePatch || isWgpuActive || !imageRenderSize.width || !imageRenderSize.height) return null;
      const ix = 0.5 / imageRenderSize.width;
      const iy = 0.5 / imageRenderSize.height;
      const x0 = zoomTile.normX + ix;
      const y0 = zoomTile.normY + iy;
      const x1 = zoomTile.normX + zoomTile.normW - ix;
      const y1 = zoomTile.normY + zoomTile.normH - iy;
      if (x1 <= x0 || y1 <= y0) return null;
      return `M0,0 H1 V1 H0 Z M${x0},${y0} V${y1} H${x1} V${y0} Z`;
    }, [zoomTile, interactivePatch, isWgpuActive, imageRenderSize.width, imageRenderSize.height]);
    useEffect(() => {
      if (baseIsReady && !interactivePatch) {
        retainedPatchRef.current = null;
      }
    }, [baseIsReady, interactivePatch]);

    const uncroppedImageRenderSize = useMemo<Partial<RenderSize> | null>(() => {
      if (!selectedImage?.width || !selectedImage?.height || !imageRenderSize?.width || !imageRenderSize?.height) {
        return null;
      }

      const viewportWidth = imageRenderSize.width + 2 * imageRenderSize.offsetX;
      const viewportHeight = imageRenderSize.height + 2 * imageRenderSize.offsetY;

      let uncroppedEffectiveWidth = selectedImage.width;
      let uncroppedEffectiveHeight = selectedImage.height;
      const orientationSteps = adjustments.orientationSteps || 0;
      if (orientationSteps === 1 || orientationSteps === 3) {
        [uncroppedEffectiveWidth, uncroppedEffectiveHeight] = [uncroppedEffectiveHeight, uncroppedEffectiveWidth];
      }

      if (uncroppedEffectiveWidth <= 0 || uncroppedEffectiveHeight <= 0 || viewportWidth <= 0 || viewportHeight <= 0) {
        return null;
      }

      const scale = Math.min(viewportWidth / uncroppedEffectiveWidth, viewportHeight / uncroppedEffectiveHeight);

      const renderWidth = uncroppedEffectiveWidth * scale;
      const renderHeight = uncroppedEffectiveHeight * scale;

      return { width: renderWidth, height: renderHeight };
    }, [selectedImage?.width, selectedImage?.height, imageRenderSize, adjustments.orientationSteps]);

    const cropImageTransforms = useMemo(() => {
      const rotation = liveRotation !== null && liveRotation !== undefined ? liveRotation : adjustments.rotation || 0;
      return `rotate(${rotation}deg)`;
    }, [adjustments.rotation, liveRotation]);

    const getCropDimensions = () => {
      if (!crop || !uncroppedImageRenderSize?.width || !uncroppedImageRenderSize?.height) {
        return { width: 0, height: 0 };
      }

      const width = crop.unit === '%' ? uncroppedImageRenderSize.width * (crop.width / 100) : crop.width;
      const height = crop.unit === '%' ? uncroppedImageRenderSize.height * (crop.height / 100) : crop.height;

      return { width, height };
    };

    const effectiveCursor = useMemo(() => {
      if (isWbPickerActive || isMixerPickerActive) return 'crosshair';
      if (isParametricActive) return 'crosshair';
      if (isInitialDrawing) return 'crosshair';
      if (isBrushActive) return 'none';
      if (isAiSubjectActive) return 'crosshair';
      return cursorStyle;
    }, [isWbPickerActive, isMixerPickerActive, isInitialDrawing, isBrushActive, isAiSubjectActive, isParametricActive, cursorStyle]);

    const handlePreviewUpdate = useCallback(
      (id: string, subMaskPreview: Partial<SubMask>) => {
        if (!activeContainer || !onLiveMaskPreview) return;
        const previewContainer = {
          ...activeContainer,
          subMasks: activeContainer.subMasks.map((sm: SubMask) => (sm.id === id ? { ...sm, ...subMaskPreview } : sm)),
        };
        onLiveMaskPreview(previewContainer);
      },
      [activeContainer, onLiveMaskPreview],
    );

    const handleMaskInteractionStart = useCallback(
      (e?: any) => {
        const eventType = e?.evt?.type;
        if (eventType === 'touchstart') {
          setIsMaskTouchInteracting(true);
        }
      },
      [setIsMaskTouchInteracting],
    );

    const handleMaskInteractionEnd = useCallback(() => {
      setIsMaskTouchInteracting(false);
    }, [setIsMaskTouchInteracting]);

    return (
      <div ref={canvasHostRef} className="relative" style={{ width: '100%', height: '100%', cursor: effectiveCursor }}>
        {(isWbPickerActive || isMixerPickerActive) && (
          <PickerLoupe
            previewUrl={finalPreviewUrl}
            screen={pickerHover?.screen ?? null}
            image={pickerHover?.image ?? null}
            logicalSize={{
              width: imageRenderSize.width / (imageRenderSize.scale || 1),
              height: imageRenderSize.height / (imageRenderSize.scale || 1),
            }}
            label={isWbPickerActive ? 'white balance' : 'colour band'}
          />
        )}
        <div
          className="absolute inset-0 w-full h-full transition-opacity duration-200 flex items-center justify-center"
          style={{
            opacity: isCropViewVisible ? 0 : 1,
            pointerEvents: isCropViewVisible ? 'none' : 'auto',
          }}
        >
          <div
            className="opacity-100"
            style={{
              height: '100%',
              position: 'relative',
              width: '100%',
            }}
          >
            <div className="absolute inset-0 w-full h-full">
              <svg
                className="pointer-events-none"
                style={
                  imageRenderSize.width > 0 && imageRenderSize.height > 0
                    ? {
                        position: 'absolute',
                        left: `${imageRenderSize.offsetX}px`,
                        top: `${imageRenderSize.offsetY}px`,
                        width: `${imageRenderSize.width}px`,
                        height: `${imageRenderSize.height}px`,
                        overflow: 'visible',
                      }
                    : {
                        position: 'absolute',
                        inset: '0px',
                        width: '100%',
                        height: '100%',
                        overflow: 'visible',
                      }
                }
                preserveAspectRatio={imageRenderSize.width > 0 && imageRenderSize.height > 0 ? 'none' : 'xMidYMid meet'}
              >
                {tileHole && (
                  <defs>
                    <clipPath id="zoom-tile-hole" clipPathUnits="objectBoundingBox">
                      <path d={tileHole} clipRule="evenodd" />
                    </clipPath>
                  </defs>
                )}
                {displayState.base && !isWgpuActive && (
                  <image
                    clipPath={tileHole ? 'url(#zoom-tile-hole)' : undefined}
                    href={displayState.base}
                    x="0"
                    y="0"
                    width="100%"
                    height="100%"
                    style={{ imageRendering: isMaxZoom ? 'pixelated' : 'auto' }}
                  />
                )}

                {displayState.fade && !isWgpuActive && (
                  <image
                    clipPath={tileHole ? 'url(#zoom-tile-hole)' : undefined}
                    href={displayState.fade}
                    x="0"
                    y="0"
                    width="100%"
                    height="100%"
                    style={{
                      imageRendering: isMaxZoom ? 'pixelated' : 'auto',
                      opacity: isFadingIn ? 1 : 0,
                      transition: 'opacity 150ms ease-in-out',
                    }}
                  />
                )}

                {visiblePatch && !isWgpuActive && (
                  <image
                    href={visiblePatch.url}
                    x={`${visiblePatch.normX * 100}%`}
                    y={`${visiblePatch.normY * 100}%`}
                    width={`${visiblePatch.normW * 100}%`}
                    height={`${visiblePatch.normH * 100}%`}
                    preserveAspectRatio="none"
                    style={{ imageRendering: isMaxZoom ? 'pixelated' : 'auto' }}
                  />
                )}
              </svg>

              {originalSrc && (
                <img
                  alt="Original"
                  className={
                    imageRenderSize.width > 0 && imageRenderSize.height > 0
                      ? 'pointer-events-none'
                      : 'absolute inset-0 w-full h-full object-contain pointer-events-none'
                  }
                  src={originalSrc}
                  style={
                    imageRenderSize.width > 0 && imageRenderSize.height > 0
                      ? {
                          position: 'absolute',
                          left: `${imageRenderSize.offsetX}px`,
                          top: `${imageRenderSize.offsetY}px`,
                          width: `${imageRenderSize.width}px`,
                          height: `${imageRenderSize.height}px`,
                          imageRendering: isMaxZoom ? 'pixelated' : 'auto',
                          opacity: isShowingOriginal && originalLoaded ? 1 : 0,
                          transition: originalLoaded ? 'opacity 150ms ease-in-out' : 'none',
                          zIndex: 2,
                        }
                      : {
                          imageRendering: isMaxZoom ? 'pixelated' : 'auto',
                          opacity: isShowingOriginal && originalLoaded ? 1 : 0,
                          transition: originalLoaded ? 'opacity 150ms ease-in-out' : 'none',
                          zIndex: 2,
                        }
                  }
                />
              )}
              {displayedMaskUrl && (
                <img
                  alt="Mask Overlay"
                  className={`absolute object-contain pointer-events-none ${
                    activeSubMask?.type === Mask.Clipped ? 'animate-pulse' : ''
                  }`}
                  src={displayedMaskUrl}
                  style={{
                    height: `${imageRenderSize.height}px`,
                    left: `${imageRenderSize.offsetX}px`,
                    opacity:
                      isShowingOriginal ||
                      isMaskHighlightHidden ||
                      isSliderDragging ||
                      hideHealMask
                        ? 0
                        : 1,
                    top: `${imageRenderSize.offsetY}px`,
                    transition: 'opacity 300ms ease-in-out',
                    width: `${imageRenderSize.width}px`,
                    imageRendering: isMaxZoom ? 'pixelated' : 'auto',
                    zIndex: 3,
                  }}
                />
              )}
              {skyBrush && !isShowingOriginal && imageRenderSize.width > 0 && (
                <SkyBrushLayer
                  brush={skyBrush}
                  left={imageRenderSize.offsetX}
                  top={imageRenderSize.offsetY}
                  width={imageRenderSize.width}
                  height={imageRenderSize.height}
                  diameter={
                    skyBrush.size *
                    Math.max(effectiveImageDimensions.width, effectiveImageDimensions.height) *
                    (imageRenderSize.scale || 1)
                  }
                  toPhoto={(p) => {
                    // As the Masks brush records it: the picture's pixels,
                    // plus the crop, as a share of the photo as shown.
                    const s = imageRenderSize.scale || 1;
                    const crop = adjustments.crop;
                    const isPercent = crop?.unit === '%';
                    const cropX = crop ? (isPercent ? (crop.x / 100) * effectiveImageDimensions.width : crop.x) : 0;
                    const cropY = crop ? (isPercent ? (crop.y / 100) * effectiveImageDimensions.height : crop.y) : 0;
                    return {
                      x: (p.x / s + cropX) / Math.max(1, effectiveImageDimensions.width),
                      y: (p.y / s + cropY) / Math.max(1, effectiveImageDimensions.height),
                    };
                  }}
                />
              )}
              {!skyBrush && skyDrag && !isShowingOriginal && imageRenderSize.width > 0 && (
                <div
                  title="Drag to place the sky"
                  style={{
                    position: 'absolute',
                    left: `${imageRenderSize.offsetX}px`,
                    top: `${imageRenderSize.offsetY}px`,
                    width: `${imageRenderSize.width}px`,
                    height: `${imageRenderSize.height}px`,
                    cursor: 'move',
                    touchAction: 'none',
                    zIndex: 4,
                  }}
                  onPointerDown={(e) => {
                    if (e.button !== 0) return;
                    e.stopPropagation();
                    e.currentTarget.setPointerCapture(e.pointerId);
                    skyDragLast.current = { x: e.clientX, y: e.clientY };
                  }}
                  onPointerMove={(e) => {
                    const last = skyDragLast.current;
                    if (!last) return;
                    // On screen, as zoomed, to a fraction of the whole photo:
                    // the element is the (cropped) picture, `scale` is screen
                    // pixels per photo pixel before zoom.
                    const rect = e.currentTarget.getBoundingClientRect();
                    const perPixel = rect.width / imageRenderSize.width;
                    const s = imageRenderSize.scale || 1;
                    const dx = (e.clientX - last.x) / perPixel / s / Math.max(1, effectiveImageDimensions.width);
                    const dy = (e.clientY - last.y) / perPixel / s / Math.max(1, effectiveImageDimensions.height);
                    skyDragLast.current = { x: e.clientX, y: e.clientY };
                    if (dx || dy) skyDrag(dx, dy, false);
                  }}
                  onPointerUp={(e) => {
                    if (!skyDragLast.current) return;
                    skyDragLast.current = null;
                    e.currentTarget.releasePointerCapture(e.pointerId);
                    skyDrag(0, 0, true);
                  }}
                  onPointerCancel={() => {
                    if (!skyDragLast.current) return;
                    skyDragLast.current = null;
                    skyDrag(0, 0, true);
                  }}
                />
              )}
            </div>
          </div>

          {(isMasking || isAiEditing || isWbPickerActive || isMixerPickerActive) && (
            <div
              style={{
                position: 'absolute',
                top: stageTop,
                left: stageLeft,
                transformOrigin: '0 0',
                transform: `scale(${1 / maxSafeScale})`,
                width: stageWidth * maxSafeScale,
                height: stageHeight * maxSafeScale,
                zIndex: 4,
                touchAction: 'none',
                userSelect: 'none',
                opacity: isShowingOriginal ? 0 : 1,
                transition: 'opacity 150ms ease-in-out',
                ...getEdgeFadeStyle(128),
              }}
            >
              <Stage
                width={stageWidth * maxSafeScale}
                height={stageHeight * maxSafeScale}
                onMouseDown={handleStart}
                onTouchStart={handleStart}
                onMouseEnter={handleMouseEnter}
                onMouseLeave={handleMouseLeave}
                onMouseMove={handleMove}
                onTouchMove={handleMove}
                onMouseUp={handleUp}
                onTouchEnd={handleUp}
              >
                <Layer listening={!showOriginal}>
                  <Group scaleX={maxSafeScale} scaleY={maxSafeScale}>
                    <Group x={groupOffsetX} y={groupOffsetY}>
                      {(isMasking || isAiEditing) &&
                        activeContainer &&
                        sortedSubMasks.map((subMask: SubMask) => {
                          const activeId = isMasking ? activeMaskId : activeAiSubMaskId;
                          const renderSubMask =
                            subMask.id === activeId && localInitialDrawParams
                              ? { ...subMask, parameters: localInitialDrawParams }
                              : subMask;

                          return (
                            <MaskOverlay
                              adjustments={adjustments}
                              imageHeight={effectiveImageDimensions.height}
                              imageWidth={effectiveImageDimensions.width}
                              isSelected={renderSubMask.id === activeId}
                              isToolActive={isToolActive}
                              key={renderSubMask.id}
                              onMaskInteractionEnd={handleMaskInteractionEnd}
                              onMaskInteractionStart={handleMaskInteractionStart}
                              onMaskMouseEnter={() => !isToolActive && setIsMaskHovered(true)}
                              onMaskMouseLeave={() => !isToolActive && setIsMaskHovered(false)}
                              onPreviewUpdate={handlePreviewUpdate}
                              onSelect={() =>
                                isMasking ? onSelectMask(renderSubMask.id) : onSelectAiSubMask(renderSubMask.id)
                              }
                              onUpdate={updateSubMask}
                              scale={imageRenderSize.scale}
                              subMask={renderSubMask}
                              offsetX={groupOffsetX}
                              offsetY={groupOffsetY}
                              stageScale={maxSafeScale}
                            />
                          );
                        })}

                      {/* Heal and clone spots, Lightroom's way: a small pin
                          each, and for the selected one its stroke and
                          source as outlines, drawn last so it sits on top. */}
                      {isHealEditing && !healOverlaysHidden && (
                        <Group>
                          {healPinsVisible &&
                            healSpots.map((spot) =>
                              spot.key === selectedHealKey ? null : (
                                <HealPin
                                  key={spot.key}
                                  x={spot.cx}
                                  y={spot.cy}
                                  px={healPx}
                                  state={hoveredHealKey === spot.key ? 'hover' : 'idle'}
                                />
                              ),
                            )}
                          {selectedHealSpot && (
                            <HealSelectedSpot
                              spot={selectedHealSpot}
                              drag={healDrag?.key === selectedHealSpot.key ? healDrag : null}
                              px={healPx}
                              showOutline={showSelectedHealOutline}
                              onDelete={() => {
                                deleteHealSpot(selectedHealSpot);
                                selectHeal(null);
                                healHoverRef.current = null;
                                setHealHover(null);
                                setIsMaskHovered(false);
                              }}
                            />
                          )}
                        </Group>
                      )}

                      {previewBox && (
                        <Rect
                          x={Math.min(previewBox.start.x, previewBox.end.x)}
                          y={Math.min(previewBox.start.y, previewBox.end.y)}
                          width={Math.max(0.1, Math.abs(previewBox.end.x - previewBox.start.x))}
                          height={Math.max(0.1, Math.abs(previewBox.end.y - previewBox.start.y))}
                          stroke="#0ea5e9"
                          strokeWidth={2}
                          dash={[4, 4]}
                          listening={false}
                        />
                      )}
                      {isBrushActive && cursorPreview.visible && !healHover && (
                        <BrushCursorRings
                          x={cursorPreview.x}
                          y={cursorPreview.y}
                          radius={brushCursorPreview.radius}
                          feather={Math.max(0, Math.min(1, (brushSettings?.feather ?? 0) / 100))}
                          zoom={effectiveZoomScale}
                        />
                      )}
                      {isBrushActive && cursorPreview.visible && !healHover && (
                        <Circle
                          {...(brushCursorPreview.colorStops
                            ? {
                                fillRadialGradientColorStops: brushCursorPreview.colorStops,
                                fillRadialGradientEndPoint: { x: 0, y: 0 },
                                fillRadialGradientEndRadius: brushCursorPreview.radius,
                                fillRadialGradientStartPoint: { x: 0, y: 0 },
                                fillRadialGradientStartRadius: 0,
                              }
                            : { fill: brushCursorPreview.fill })}
                          listening={false}
                          perfectDrawEnabled={false}
                          radius={brushCursorPreview.radius}
                          x={cursorPreview.x}
                          y={cursorPreview.y}
                        />
                      )}
                    </Group>
                  </Group>
                </Layer>
              </Stage>
            </div>
          )}
        </div>

        <div
          className="absolute inset-0 w-full h-full flex items-center justify-center transition-opacity duration-200"
          style={{
            opacity: isCropViewVisible ? 1 : 0,
            pointerEvents: isCropViewVisible ? 'auto' : 'none',
          }}
        >
          {cropPreviewUrl && uncroppedImageRenderSize && (
            <div
              style={{
                height: uncroppedImageRenderSize.height,
                position: 'relative',
                width: uncroppedImageRenderSize.width,
              }}
            >
              <ReactCrop
                aspect={adjustments.aspectRatio}
                crop={crop}
                onChange={setCrop}
                onComplete={handleCropComplete}
                ruleOfThirds={false}
                renderSelectionAddon={() => {
                  const { width, height } = getCropDimensions();
                  if (width <= 0 || height <= 0) {
                    return null;
                  }
                  const showDenseGrid = isRotationActive && !isStraightenActive;
                  const currentOverlayMode = isRotationActive || isStraightenActive ? 'none' : overlayMode || 'none';
                  return (
                    <CompositionOverlays
                      width={width}
                      height={height}
                      mode={currentOverlayMode}
                      rotation={overlayRotation || 0}
                      denseVisible={showDenseGrid}
                    />
                  );
                }}
              >
                <img
                  alt="Crop preview"
                  ref={cropImageRef}
                  src={cropPreviewUrl}
                  style={{
                    display: 'block',
                    width: `${uncroppedImageRenderSize.width}px`,
                    height: `${uncroppedImageRenderSize.height}px`,
                    objectFit: 'contain',
                    transform: cropImageTransforms,
                    imageRendering: isMaxZoom ? 'pixelated' : 'auto',
                  }}
                />
              </ReactCrop>

              {isStraightenActive && (
                <Stage
                  height={uncroppedImageRenderSize.height}
                  onMouseDown={handleStraightenMouseDown}
                  onTouchStart={handleStraightenMouseDown}
                  onMouseLeave={handleStraightenMouseLeave}
                  onMouseMove={handleStraightenMouseMove}
                  onTouchMove={handleStraightenMouseMove}
                  onMouseUp={handleStraightenMouseUp}
                  onTouchEnd={handleStraightenMouseUp}
                  style={{
                    position: 'absolute',
                    top: 0,
                    left: 0,
                    zIndex: 10,
                    cursor: 'crosshair',
                    touchAction: 'none',
                  }}
                  width={uncroppedImageRenderSize.width}
                >
                  <Layer>
                    {straightenLine && (
                      <Line
                        dash={[4, 4]}
                        listening={false}
                        points={[
                          straightenLine.start.x,
                          straightenLine.start.y,
                          straightenLine.end.x,
                          straightenLine.end.y,
                        ]}
                        stroke="#0ea5e9"
                        strokeWidth={2}
                      />
                    )}
                  </Layer>
                </Stage>
              )}
            </div>
          )}
        </div>
      </div>
    );
  },
);

export default ImageCanvas;
