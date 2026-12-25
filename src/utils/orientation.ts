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

const isPoint = (p: any): p is Point => typeof p?.x === 'number' && typeof p?.y === 'number';

/** The shapes drawn by hand, whose points are in the frame. AI, colour and
 *  luminance masks remember the orientation they were made under, and the
 *  engine carries those itself. */
function moveShape(type: string, p: any, move: Move, mirrored: boolean): any {
  if (!p) return p;
  const zero = move({ x: 0, y: 0 });
  const offset = (v: any) => {
    if (!isPoint(v)) return v;
    const end = move(v);
    return { ...v, x: end.x - zero.x, y: end.y - zero.y };
  };
  if (type === 'radial' && typeof p.centerX === 'number' && p.centerX > -9999) {
    const centre = { x: p.centerX, y: p.centerY };
    const angle = ((p.rotation || 0) * Math.PI) / 180;
    const c = move(centre);
    const along = move({ x: centre.x + 1000 * Math.cos(angle), y: centre.y + 1000 * Math.sin(angle) });
    const turned = (Math.atan2(along.y - c.y, along.x - c.x) * 180) / Math.PI;
    return { ...p, centerX: c.x, centerY: c.y, rotation: turned };
  }
  if (type === 'linear' && typeof p.startX === 'number' && p.startX > -9999) {
    const a = move({ x: p.startX, y: p.startY });
    const b = move({ x: p.endX, y: p.endY });
    // A gradient falls off to one side of the line from its start to its
    // end, so in a mirror those change places.
    const [start, end] = mirrored ? [b, a] : [a, b];
    return { ...p, startX: start.x, startY: start.y, endX: end.x, endY: end.y };
  }
  if (Array.isArray(p.lines)) {
    return {
      ...p,
      lines: p.lines.map((line: any) => ({
        ...line,
        points: (line.points || []).map((q: any) => (isPoint(q) ? { ...q, ...move(q) } : q)),
        // Where a heal's stroke copies from, relative to the stroke.
        ...(line.cloneOffset ? { cloneOffset: offset(line.cloneOffset) } : {}),
        ...(line.autoOffset ? { autoOffset: offset(line.autoOffset) } : {}),
        ...(Array.isArray(line.rejectedSources) ? { rejectedSources: line.rejectedSources.map(offset) } : {}),
      })),
    };
  }
  return p;
}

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
  const zero = move({ x: 0, y: 0 });
  const carried = {
    ...next,
    masks: next.masks === prev.masks ? next.masks?.map(carry) : next.masks,
    aiPatches:
      next.aiPatches === prev.aiPatches
        ? next.aiPatches?.map((patch) => {
            const moved = carry(patch);
            if (!isPoint(patch.cloneOffset)) return moved;
            const end = move(patch.cloneOffset);
            return { ...moved, cloneOffset: { x: end.x - zero.x, y: end.y - zero.y } };
          })
        : next.aiPatches,
  };
  if (next.aiPatches === prev.aiPatches) carryFillSelections(prev.aiPatches, carried.aiPatches);
  return carried;
}

/** The crop, on the same part of the photo in its new orientation. Only for
 *  turns and flips: they leave its sides upright. */
function carryCrop(prev: Adjustments, next: Adjustments, photo: Size | null | undefined): Adjustments {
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
