import { invoke } from '@tauri-apps/api/core';
import { Invokes } from '../components/ui/AppProperties';
import { INITIAL_ADJUSTMENTS } from './adjustments';
import type { Adjustments } from './adjustments';
import { carryCrop, carryShapes, carryThroughWarp, isTurned, warpOf } from './orientation';

const TURNS = ['orientationSteps', 'flipHorizontal', 'flipVertical', 'rotation'];
const movesAPhoto = (change: Partial<Adjustments>) =>
  Object.keys(change).some((key) => TURNS.includes(key)) || Object.keys(warpOf(change)).length > 0;

/** Whether `change` turns, straightens or warps the photo edited as `own`. */
function movesThis(own: Adjustments, change: Partial<Adjustments>): boolean {
  const value = (of: Partial<Adjustments>, key: string) =>
    JSON.stringify((of as any)[key] ?? (INITIAL_ADJUSTMENTS as any)[key] ?? null);
  return [...TURNS, ...Object.keys(warpOf(change))].some(
    (key) => key in change && value(change, key) !== value(own, key),
  );
}

const editOf = async (path: string): Promise<Adjustments | null> => {
  const own = (await invoke<{ adjustments?: Adjustments } | null>(Invokes.LoadMetadata, { path }))?.adjustments;
  return own && (own.masks?.length || own.aiPatches?.length || own.crop) ? own : null;
};

/** A photo's own masks, retouching and crop, moved with it from one edit to another. */
async function carryOwn(
  before: Adjustments,
  after: Adjustments,
  [width, height]: [number, number],
): Promise<Partial<Adjustments>> {
  const photo = { width, height };
  const warped = await carryThroughWarp(before, warpOf(after), photo);
  const turned = { ...warped } as Adjustments;
  for (const key of TURNS) (turned as any)[key] = after[key as keyof Adjustments];
  const carried = carryShapes(warped, turned, photo);
  const { crop, aspectRatio } = isTurned(before, turned) ? carryCrop(before, carried, photo) : before;
  return {
    ...(before.masks?.length ? { masks: carried.masks } : {}),
    ...(before.aiPatches?.length ? { aiPatches: carried.aiPatches } : {}),
    ...(before.crop ? { crop, aspectRatio } : {}),
  };
}

const lay = (paths: string[], adjustments: Partial<Adjustments>, sourcePath: string | null) =>
  invoke(Invokes.ApplyAdjustmentsToPaths, { paths, adjustments, sourcePath });

/** Lays `adjustments` over one photo, whose masks, retouching and crop they move. */
async function layAndCarry(path: string, adjustments: Partial<Adjustments>, sourcePath: string | null) {
  // Reading the size can take a second: first, so that nothing else can
  // change the edit between the two times it is written below.
  const size = await invoke<[number, number]>('decoded_size', { path });
  const before = await editOf(path);
  await lay([path], adjustments, sourcePath);
  const after = before && (await editOf(path));
  if (!after) return;
  const own = await carryOwn(before, after, size);
  // What was pasted along replaced the photo's own.
  for (const key of ['masks', 'aiPatches', 'crop'] as const) if (key in adjustments) delete own[key];
  if ('crop' in adjustments || 'aspectRatio' in adjustments) delete own.aspectRatio;
  if (Object.keys(own).length > 0) await lay([path], own, path);
}

// One paste at a time: a second turn must find the masks where the first
// one put them.
let last: Promise<unknown> = Promise.resolve();

/**
 * Lays `adjustments` over the edits of `paths`, from the photo `sourcePath`.
 * When they turn, straighten or warp a photo, its own masks, retouching and
 * crop stay on what they were placed on. One photo that fails does not stop
 * the others. The photo in the editor moves its own: `layOnOpenPhoto`.
 */
export function applyToPhotos(paths: string[], adjustments: Partial<Adjustments>, sourcePath: string | null) {
  const run = last.then(async () => {
    const carried: string[] = [];
    if (movesAPhoto(adjustments)) {
      for (const path of paths) {
        const own = await editOf(path).catch(() => null);
        if (own && movesThis(own, adjustments)) carried.push(path);
      }
    }
    const plain = paths.filter((path) => !carried.includes(path));
    if (plain.length > 0) await lay(plain, adjustments, sourcePath);
    const failed: unknown[] = [];
    for (const path of carried) await layAndCarry(path, adjustments, sourcePath).catch((err) => failed.push(err));
    if (failed.length > 0) {
      throw new Error(`${failed.length} of ${paths.length} photos could not be changed: ${failed[0]}`);
    }
  });
  last = run.catch(() => undefined);
  return run;
}

/** The same for the photo in the editor, at once: its masks, retouching and
 *  crop are carried there. */
export const layOnOpenPhoto = (path: string, adjustments: Partial<Adjustments>, sourcePath: string | null) =>
  lay([path], adjustments, sourcePath);
