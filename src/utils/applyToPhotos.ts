import { invoke } from '@tauri-apps/api/core';
import { Invokes } from '../components/ui/AppProperties';
import type { Adjustments } from './adjustments';
import { carryCrop, carryShapes, carryThroughWarp, isTurned, warpOf } from './orientation';

const TURNS = ['orientationSteps', 'flipHorizontal', 'flipVertical', 'rotation'];
const movesThePhoto = (change: Partial<Adjustments>) =>
  Object.keys(change).some((key) => TURNS.includes(key)) || Object.keys(warpOf(change)).length > 0;

const editOf = async (path: string): Promise<Adjustments | null> =>
  (await invoke<{ adjustments?: Adjustments } | null>(Invokes.LoadMetadata, { path }))?.adjustments ?? null;

/** A photo's own masks, retouching and crop, moved with it from one edit to another. */
async function carryOwn(before: Adjustments, after: Adjustments, path: string): Promise<Partial<Adjustments>> {
  const [width, height] = await invoke<[number, number]>('decoded_size', { path });
  const photo = { width, height };
  const warped = await carryThroughWarp(before, warpOf(after), photo);
  const turned = { ...warped } as Adjustments;
  for (const key of TURNS) (turned as any)[key] = after[key as keyof Adjustments];
  const carried = carryShapes(warped, turned, photo);
  const { crop } = isTurned(before, turned) ? carryCrop(before, carried, photo) : before;
  return {
    ...(before.masks?.length ? { masks: carried.masks } : {}),
    ...(before.aiPatches?.length ? { aiPatches: carried.aiPatches } : {}),
    ...(before.crop ? { crop } : {}),
  };
}

/**
 * Lays `adjustments` over the edits of `paths`, from the photo `sourcePath`.
 * When they turn, straighten or warp a photo, its own masks, retouching and
 * crop stay on what they were placed on. The photo in the editor (`open`)
 * moves its own.
 */
export async function applyToPhotos(
  paths: string[],
  adjustments: Partial<Adjustments>,
  sourcePath: string | null,
  open?: string | null,
) {
  const placed = new Map<string, Adjustments>();
  if (movesThePhoto(adjustments)) {
    for (const path of paths) {
      if (path === open) continue;
      const own = await editOf(path);
      if (own && (own.masks?.length || own.aiPatches?.length || own.crop)) placed.set(path, own);
    }
  }
  await invoke(Invokes.ApplyAdjustmentsToPaths, { paths, adjustments, sourcePath });
  for (const [path, before] of placed) {
    const after = await editOf(path);
    if (!after) continue;
    const own = await carryOwn(before, after, path);
    // What was pasted along replaced the photo's own.
    for (const key of ['masks', 'aiPatches', 'crop'] as const) if (key in adjustments) delete own[key];
    if (Object.keys(own).length > 0) {
      await invoke(Invokes.ApplyAdjustmentsToPaths, { paths: [path], adjustments: own, sourcePath: path });
    }
  }
}
