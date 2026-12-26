import { invoke } from '@tauri-apps/api/core';
import type { Adjustments, AiPatch, MaskContainer } from './adjustments';
import { carryFillSelections } from './fillSelections';

/** How a photo sits in its frame: quarter turns, then flips, then the fine
 *  angle about the centre, the order the engine applies them in. */
type Orientation = Pick<Adjustments, 'orientationSteps' | 'flipHorizontal' | 'flipVertical' | 'rotation'>;
interface Size {
  width: number;
  height: number;
}
interface Point {
  x: number;
  y: number;
}
type Move = (p: Point) => Point;

const steps = (o: Partial<Orientation>) => (((o.orientationSteps || 0) % 4) + 4) % 4;

const sameOrientation = (a: Partial<Orientation>, b: Partial<Orientation>) =>
  steps(a) === steps(b) &&
  !!a.flipHorizontal === !!b.flipHorizontal &&
  !!a.flipVertical === !!b.flipVertical &&
  (a.rotation || 0) === (b.rotation || 0);

/** From the frame to the photo as decoded (the engine's SourceMap). */
function toSource(o: Partial<Orientation>, photo: Size): Move {
  const turned = steps(o) % 2 === 1;
  const w = turned ? photo.height : photo.width;
  const h = turned ? photo.width : photo.height;
  const angle = ((o.rotation || 0) * Math.PI) / 180;
  const [cos, sin] = [Math.cos(angle), Math.sin(angle)];
  return ({ x, y }) => {
    const [dx, dy] = [x - w / 2, y - h / 2];
    let fx = dx * cos + dy * sin + w / 2;
    let fy = -dx * sin + dy * cos + h / 2;
    if (o.flipHorizontal) fx = w - fx;
    if (o.flipVertical) fy = h - fy;
    switch (steps(o)) {
      case 1:
        return { x: fy, y: w - fx };
      case 2:
        return { x: w - fx, y: h - fy };
      case 3:
        return { x: h - fy, y: fx };
      default:
        return { x: fx, y: fy };
    }
  };
}

/** From the photo as decoded to the frame: `toSource` the other way. */
function fromSource(o: Partial<Orientation>, photo: Size): Move {
  const turned = steps(o) % 2 === 1;
  const w = turned ? photo.height : photo.width;
  const h = turned ? photo.width : photo.height;
  const angle = ((o.rotation || 0) * Math.PI) / 180;
  const [cos, sin] = [Math.cos(angle), Math.sin(angle)];
  return ({ x, y }) => {
    let fx = x;
    let fy = y;
    if (steps(o) === 1) [fx, fy] = [w - y, x];
    else if (steps(o) === 2) [fx, fy] = [w - x, h - y];
    else if (steps(o) === 3) [fx, fy] = [y, h - x];
    if (o.flipHorizontal) fx = w - fx;
    if (o.flipVertical) fy = h - fy;
    const [dx, dy] = [fx - w / 2, fy - h / 2];
    return { x: dx * cos - dy * sin + w / 2, y: dx * sin + dy * cos + h / 2 };
  };
}

/** Whether a photo is turned or mirrored in the one and not in the other. */
export const isTurned = (a: Partial<Orientation>, b: Partial<Orientation>) =>
  steps(a) !== steps(b) || !!a.flipHorizontal !== !!b.flipHorizontal || !!a.flipVertical !== !!b.flipVertical;

const isPoint = (p: any): p is Point => typeof p?.x === 'number' && typeof p?.y === 'number';

/** Moves a distance measured from a point of the photo. */
const moveOffset = (move: Move, from: any) => (v: any) => {
  if (!isPoint(v)) return v;
  const start = isPoint(from) ? from : { x: 0, y: 0 };
  const [a, b] = [move(start), move({ x: start.x + v.x, y: start.y + v.y })];
  return { ...v, x: b.x - a.x, y: b.y - a.y };
};

/** The shapes drawn by hand, whose points are in the frame. AI, colour and
 *  luminance masks remember the orientation they were made under, and the
 *  engine carries those itself. */
function moveShape(type: string, p: any, move: Move, mirrored: boolean, warped = false): any {
  if (!p) return p;
  // How much larger the photo is at a point than it was. Turns and flips
  // change no size.
  const growth = (at: Point) => {
    if (!warped) return 1;
    const c = move(at);
    const [a, b] = [move({ x: at.x + 50, y: at.y }), move({ x: at.x, y: at.y + 50 })];
    return Math.sqrt(Math.abs((a.x - c.x) * (b.y - c.y) - (a.y - c.y) * (b.x - c.x))) / 50;
  };
  if (type === 'radial' && typeof p.centerX === 'number' && p.centerX > -9999) {
    const centre = { x: p.centerX, y: p.centerY };
    const angle = ((p.rotation || 0) * Math.PI) / 180;
    const c = move(centre);
    const along = move({ x: centre.x + 1000 * Math.cos(angle), y: centre.y + 1000 * Math.sin(angle) });
    const turned = (Math.atan2(along.y - c.y, along.x - c.x) * 180) / Math.PI;
    const moved = { ...p, centerX: c.x, centerY: c.y, rotation: turned };
    if (!warped) return moved;
    // Each half axis as long as the photo there makes it.
    const reach = (radius: number, x: number, y: number) => {
      const [a, b] = [1, -1].map((s) => move({ x: centre.x + s * radius * x, y: centre.y + s * radius * y }));
      return Math.hypot(a.x - b.x, a.y - b.y) / 2;
    };
    const [cos, sin] = [Math.cos(angle), Math.sin(angle)];
    return { ...moved, radiusX: reach(p.radiusX || 0, cos, sin), radiusY: reach(p.radiusY || 0, -sin, cos) };
  }
  if (type === 'linear' && typeof p.startX === 'number' && p.startX > -9999) {
    const a = move({ x: p.startX, y: p.startY });
    const b = move({ x: p.endX, y: p.endY });
    // A gradient falls off to one side of the line from its start to its
    // end, so in a mirror those change places.
    const [start, end] = mirrored ? [b, a] : [a, b];
    const wider = growth({ x: (p.startX + p.endX) / 2, y: (p.startY + p.endY) / 2 });
    return {
      ...p,
      startX: start.x,
      startY: start.y,
      endX: end.x,
      endY: end.y,
      ...(warped && typeof p.range === 'number' ? { range: p.range * wider } : {}),
    };
  }
  if (Array.isArray(p.lines)) {
    return {
      ...p,
      lines: p.lines.map((line: any) => {
        const offset = moveOffset(move, line.points?.[0]);
        const wider = isPoint(line.points?.[0]) ? growth(line.points[0]) : 1;
        return {
          ...line,
          points: (line.points || []).map((q: any) => (isPoint(q) ? { ...q, ...move(q) } : q)),
          ...(warped && typeof line.brushSize === 'number' ? { brushSize: line.brushSize * wider } : {}),
          // Where a heal's stroke copies from, relative to the stroke.
          ...(line.cloneOffset ? { cloneOffset: offset(line.cloneOffset) } : {}),
          ...(line.autoOffset ? { autoOffset: offset(line.autoOffset) } : {}),
          ...(Array.isArray(line.rejectedSources) ? { rejectedSources: line.rejectedSources.map(offset) } : {}),
        };
      }),
    };
  }
  return p;
}

const firstPoint = (patch: AiPatch) =>
  patch.subMasks.flatMap((sm) => ((sm.parameters as any)?.lines ?? []).map((l: any) => l.points?.[0])).find(isPoint);

/**
 * Masks and retouching drawn before the photo was turned, flipped or
 * straightened stay on what they were drawn on. Left alone when the change
 * brought its own masks (another photo's settings, an undo).
 */
export function carryShapes(prev: Adjustments, next: Adjustments, photo: Size | null | undefined): Adjustments {
  if (!photo?.width || !photo?.height || sameOrientation(prev, next)) return next;
  const back = toSource(prev, photo);
  const forth = fromSource(next, photo);
  const move: Move = (p) => forth(back(p));
  const mirrored = (!!prev.flipHorizontal !== !!prev.flipVertical) !== (!!next.flipHorizontal !== !!next.flipVertical);
  const carry = <T extends MaskContainer | AiPatch>(group: T): T => ({
    ...group,
    subMasks: group.subMasks.map((sm) => {
      const parameters = moveShape(sm.type, sm.parameters, move, mirrored);
      return parameters === sm.parameters ? sm : { ...sm, parameters };
    }),
  });
  const carried = {
    ...next,
    masks: next.masks === prev.masks ? next.masks?.map(carry) : next.masks,
    aiPatches:
      next.aiPatches === prev.aiPatches
        ? next.aiPatches?.map((patch) => {
            const moved = carry(patch);
            return isPoint(patch.cloneOffset)
              ? { ...moved, cloneOffset: moveOffset(move, firstPoint(patch))(patch.cloneOffset) }
              : moved;
          })
        : next.aiPatches,
  };
  if (next.aiPatches === prev.aiPatches) carryFillSelections(prev.aiPatches, carried.aiPatches);
  return carried;
}

/** The crop, on the same part of the photo in its new orientation. Only for
 *  turns and flips: they leave its sides upright. */
export function carryCrop(prev: Adjustments, next: Adjustments, photo: Size | null | undefined): Adjustments {
  const crop = prev.crop;
  if (!crop || !photo?.width || !photo?.height) return next;
  const centre = fromSource(
    next,
    photo,
  )(toSource(prev, photo)({ x: crop.x + crop.width / 2, y: crop.y + crop.height / 2 }));
  const swapped = steps(prev) % 2 !== steps(next) % 2;
  const width = swapped ? crop.height : crop.width;
  const height = swapped ? crop.width : crop.height;
  return {
    ...next,
    // Its shape turns with it, or the crop tool would fit it to the old one.
    aspectRatio: swapped && prev.aspectRatio ? 1 / prev.aspectRatio : next.aspectRatio,
    crop: {
      ...crop,
      x: Math.max(0, Math.round(centre.x - width / 2)),
      y: Math.max(0, Math.round(centre.y - height / 2)),
      width,
      height,
    },
  };
}

/** A quarter turn of the photo as shown, with its crop and straightening. */
export function turnPhoto(prev: Adjustments, clockwise: boolean, photo: Size | null | undefined): Adjustments {
  // The turns come before the flips, so in a mirrored photo they go the
  // other way round.
  const mirrored = !!prev.flipHorizontal !== !!prev.flipVertical;
  const next = {
    ...prev,
    aspectRatio: prev.aspectRatio ? 1 / prev.aspectRatio : null,
    orientationSteps: (steps(prev) + (clockwise !== mirrored ? 1 : 3)) % 4,
  };
  return carryCrop(prev, next, photo);
}

/** Mirrors the photo as shown, its crop and straightening with it. */
export function flipPhoto(
  prev: Adjustments,
  side: 'flipHorizontal' | 'flipVertical',
  photo: Size | null | undefined,
): Adjustments {
  const next = { ...prev, [side]: !prev[side], rotation: -(prev.rotation || 0) || 0 };
  return carryCrop(prev, next, photo);
}

const isMatte = (p: any) => typeof p?.maskDataBase64 === 'string' && p.maskDataBase64.length > 0;

/**
 * Transform or lens correction changed (`change`): what was placed on the
 * photo before stays on what it was placed on, AI masks included. The engine
 * does the moving, as it alone knows its warps.
 */
export async function carryThroughWarp(
  prev: Adjustments,
  change: Partial<Adjustments>,
  photo: Size | null | undefined,
): Promise<Adjustments> {
  const next = { ...prev, ...change };
  if (!photo?.width || !photo?.height || !(prev.masks?.length || prev.aiPatches?.length)) return next;

  // Everything is moved twice: once to list its points, then with where the
  // engine says each has gone.
  const all = (move: (o: Partial<Orientation>) => Move, matte: (data: string) => string): Adjustments => {
    const shown = move(prev);
    const group = <T extends MaskContainer | AiPatch>(g: T, fill: boolean): T => ({
      ...g,
      subMasks: g.subMasks.map((sm) => {
        const p = sm.parameters as any;
        if (!p) return sm;
        let parameters = moveShape(sm.type, p, shown, false, true);
        // Clicks are kept with the orientation they were made under.
        if (typeof p.targetX === 'number' && p.targetX > -9999) {
          const clicked = move(p);
          const target = clicked({ x: p.targetX, y: p.targetY });
          parameters = {
            ...parameters,
            targetX: target.x,
            targetY: target.y,
            ...(Array.isArray(p.samples) ? { samples: p.samples.map((s: any) => ({ ...s, ...clicked(s) })) } : {}),
          };
        }
        // A fill's own area is kept in the photo as decoded.
        const linked = !fill && sm.id === (g as MaskContainer).sourceAiSubMaskId;
        if (isMatte(p) && !linked) parameters = { ...parameters, maskDataBase64: matte(p.maskDataBase64) };
        return { ...sm, parameters };
      }),
    });
    return {
      ...next,
      masks: prev.masks?.map((m) => group(m, false)),
      aiPatches: prev.aiPatches?.map((patch) => {
        const moved = group(patch, true);
        return isPoint(patch.cloneOffset)
          ? { ...moved, cloneOffset: moveOffset(shown, firstPoint(patch))(patch.cloneOffset) }
          : moved;
      }),
    };
  };

  const points: Array<[number, number]> = [];
  const mattes: string[] = [];
  all(
    (o) => (p) => {
      const at = toSource(o, photo)(p);
      points.push([at.x, at.y]);
      return p;
    },
    (data) => (mattes.push(data), data),
  );
  const moved = await invoke<{ points: Array<[number, number]>; mattes: string[] }>('carry_through_warp', {
    placed: { points, mattes },
    from: warpOf(prev),
    to: warpOf(next),
    width: photo.width,
    height: photo.height,
  });
  let [i, j] = [0, 0];
  const carried = all(
    (o) => () => {
      const [x, y] = moved.points[i++];
      return fromSource(o, photo)({ x, y });
    },
    () => moved.mattes[j++],
  );
  carryFillSelections(prev.aiPatches, carried.aiPatches);
  return carried;
}

/** The settings that warp the photo. */
export const warpOf = (a: Partial<Adjustments>): Partial<Adjustments> =>
  Object.fromEntries(Object.entries(a).filter(([key]) => /^(transform|lens)[A-Z]/.test(key)));
