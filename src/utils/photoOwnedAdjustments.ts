// Interpretation belongs to a photograph, not to a transferable look.
export const PHOTO_OWNED_ADJUSTMENTS = [
  'v3Input',
  'v3Pipeline',
  'v3RawRecovery',
  'v3RawProfile',
  'v3LightFrom',
] as const;

/**
 * A look with how its Brightness is read spelled out: one saved before there
 * were two readings has the earlier, whatever the photo it is laid on has.
 */
export function withOwnReading<T extends object>(look: T): T {
  return 'brightness' in look && !('brightnessShown' in look) ? { ...look, brightnessShown: false } : look;
}

export function transferableAdjustments<T extends object>(adjustments: T): Partial<T> {
  const result = { ...withOwnReading(adjustments) };
  // A preset cannot select a retired renderer or restore switch-back metadata.
  delete (result as Record<string, unknown>).processVersion;
  delete (result as Record<string, unknown>).v3PreviousVersion;
  delete (result as Record<string, unknown>).v3PreviousToneMapper;
  for (const key of PHOTO_OWNED_ADJUSTMENTS) delete (result as Record<string, unknown>)[key];
  return result;
}

export function photoOwnedAdjustments(adjustments: object): Record<string, unknown> {
  return Object.fromEntries(
    PHOTO_OWNED_ADJUSTMENTS.filter((key) => Object.prototype.hasOwnProperty.call(adjustments, key)).map((key) => [
      key,
      (adjustments as Record<string, unknown>)[key],
    ]),
  );
}
