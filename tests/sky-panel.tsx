// Standalone QA fixture: the real Sky Replace panel and editor store on a
// pretend backend, put through what a person does. Loads no photographs,
// sidecars or Tauri. Open /tests/sky-panel.html; every line should say ok.
import { createRoot } from 'react-dom/client';
import i18next from 'i18next';
import { initReactI18next } from 'react-i18next';
import SkyPanel from '../src/components/panel/right/SkyPanel';
import { useEditorStore } from '../src/store/useEditorStore';
import { INITIAL_ADJUSTMENTS } from '../src/utils/adjustments';
import '../src/styles.css';

await i18next.use(initReactI18next).init({ lng: 'en', fallbackLng: 'en', resources: { en: { translation: {} } } });

type Call = { command: string; args: any; at: number; done?: boolean };
const calls: Call[] = [];
const delay: Record<string, number> = {};
let failPreview = false;
let session: string | null = null;
const wait = (ms: number) => new Promise((resolve) => setTimeout(resolve, ms));
const MASK =
  'data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAAAAAA6fptVAAAACklEQVR4nGP4DwABAQEAG7buVgAAAABJRU5ErkJggg==';
const plate = (n: number) => ({
  file: `sky${n}.jpg`,
  look: 'sunset',
  title: `Sky ${n}`,
  author: 'A',
  licence: 'L',
  source: '',
  thumbnail: `sky${n}`,
});
Object.assign(window, {
  __TAURI_INTERNALS__: {
    convertFileSrc: () => MASK,
    transformCallback: () => 0,
    invoke: async (command: string, args: any) => {
      const call: Call = { command, args: structuredClone(args ?? {}), at: performance.now() };
      calls.push(call);
      await wait(delay[command] ?? 20);
      call.done = true;
      if (command === 'list_sky_plates') return [plate(1), plate(2), plate(3)];
      if (command === 'prepare_sky_replacement') {
        if (args.cachedOnly && session !== args.path) return null;
        session = args.path;
        return { coverage: 0.4, raw: false, mask: MASK };
      }
      if (command === 'refine_sky_mask') return { coverage: 0.3, raw: false, mask: MASK };
      if (command === 'preview_sky_on_photo') {
        if (failPreview) throw new Error('Simulated failure');
        return { color: 'c', mask: 'm', slide: 0.9, plate: args.plate };
      }
      if (command === 'apply_sky_replacement') return { color: 'c', mask: 'm', slide: 0.9, full: true };
      if (command === 'preview_sky_replacement') return MASK;
      return null;
    },
  },
});

const store = () => useEditorStore.getState();
const open = async (path: string, adjustments: any = {}) => {
  // As the editor does it: the photo first, its own edit a little later.
  store().setEditor({ selectedImage: { path, isReady: false, width: 0, height: 0 } as any });
  await wait(30);
  const edit = { ...INITIAL_ADJUSTMENTS, ...adjustments };
  store().setEditor({ selectedImage: { path, isReady: true, width: 6000, height: 4000 } as any });
  await wait(10);
  store().setEditor({ adjustments: edit });
  store().resetHistory(edit);
  await wait(80);
};
const button = (text: string) =>
  [...document.querySelectorAll('button')].find(
    (b) => b.textContent?.trim().startsWith(text) || b.title.startsWith(text),
  ) as HTMLButtonElement | undefined;
const press = async (text: string, then = 80) => {
  const b = button(text);
  if (!b || b.disabled) throw new Error(`no button to press: ${text}`);
  b.click();
  await wait(then);
};
const pick = async (n: number, then = 450) => {
  (document.querySelector(`button[title="Sky ${n}"]`) as HTMLButtonElement).click();
  await wait(then);
};
const onPhoto = () => (store().previewOverride?.aiPatches ?? []).find((p: any) => p.patchType === 'sky') as any;
const inEdit = () => (store().adjustments.aiPatches ?? []).find((p: any) => p.patchType === 'sky') as any;
const chosen = () => document.querySelector('button[aria-pressed="true"][title^="Sky "]')?.getAttribute('title');
const of = (command: string) => calls.filter((c) => c.command === command);
const near = (a: number, b: number) => Math.abs(a - b) < 1e-6;

const results = document.createElement('pre');
const failures: string[] = [];
const say = (ok: boolean, what: string) => {
  if (!ok) failures.push(what);
  results.textContent += `${ok ? 'ok    ' : 'FAILED'} ${what}\n`;
};
const step = async (what: string, run: () => Promise<unknown> | unknown) => {
  try {
    say(!!(await run()), what);
  } catch (e) {
    say(false, `${what} (${e})`);
  }
};

const root = document.getElementById('root')!;
root.style.cssText = 'display:flex;gap:16px;height:100vh;color:#ddd;background:#222';
const panel = document.createElement('div');
panel.style.cssText = 'width:340px;height:100%';
results.style.cssText = 'padding:16px;font:13px monospace;white-space:pre-wrap;overflow:auto';
root.append(panel, results);
createRoot(panel).render(<SkyPanel />);

const run = async () => {
  await open('/a.raw');
  await step('nothing is looked for until Detect sky is pressed', () =>
    of('prepare_sky_replacement').every((c) => c.args.cachedOnly),
  );
  await press('Detect sky');
  await step('a chosen sky shows on the photo, and not in the edit', async () => {
    await pick(1);
    return onPhoto()?.sky.plate === 'sky1.jpg' && !inEdit();
  });
  await step('choosing quickly ends on the last one', async () => {
    await pick(2, 230);
    await pick(3, 5);
    await pick(1, 5);
    await pick(3, 500);
    return onPhoto()?.sky.plate === 'sky3.jpg';
  });
  await step('dragging by a tenth of the photo slides the sky by as much', async () => {
    const before = onPhoto().sky.options.pan;
    for (let i = 0; i < 10; i += 1) store().skyDrag!(0.01, 0, false);
    await wait(60);
    store().skyDrag!(0, 0, true);
    await wait(400);
    return near(onPhoto().sky.options.pan, before - 0.1 * 0.9);
  });
  await step('dragging goes the same way on a flipped photo', async () => {
    store().setEditor({ adjustments: { ...store().adjustments, flipHorizontal: true } });
    await wait(500);
    const before = onPhoto().sky.options.pan;
    store().skyDrag!(0.05, 0.02, false);
    store().skyDrag!(0, 0, true);
    await wait(400);
    const o = onPhoto().sky.options;
    store().setEditor({ adjustments: { ...store().adjustments, flipHorizontal: false } });
    await wait(500);
    return near(o.pan, before - 0.05 * 0.9) && near(o.horizonOffset, 0.02);
  });
  await step('while dragged, one quick picture at a time; a sharp one after', async () => {
    delay.preview_sky_on_photo = 60;
    const from = calls.length;
    let most = 0;
    for (let i = 0; i < 25; i += 1) {
      store().skyDrag!(0.004, 0, false);
      await wait(12);
      most = Math.max(most, calls.slice(from).filter((c) => c.command === 'preview_sky_on_photo' && !c.done).length);
    }
    store().skyDrag!(0, 0, true);
    await wait(500);
    delay.preview_sky_on_photo = 20;
    const made = calls.slice(from).filter((c) => c.command === 'preview_sky_on_photo');
    return most <= 1 && made.length >= 3 && made[0].args.quick && !made[made.length - 1].args.quick;
  });
  await step('a slider moves the sky while it is dragged', async () => {
    const from = calls.length;
    const range = [...document.querySelectorAll('input[type=range]')][0] as HTMLInputElement;
    range.scrollIntoView();
    const box = range.getBoundingClientRect();
    const at = (type: string, x: number, on: EventTarget) =>
      on.dispatchEvent(
        new MouseEvent(type, { bubbles: true, clientX: box.left + x, clientY: box.top + box.height / 2, buttons: 1 }),
      );
    at('mousedown', box.width / 2, range);
    for (let i = 1; i <= 10; i += 1) {
      at('mousemove', box.width / 2 + i * 4, window);
      await wait(20);
    }
    const during = calls.slice(from).filter((c) => c.command === 'preview_sky_on_photo').length;
    at('mouseup', box.width / 2 + 40, window);
    await wait(450);
    return during > 1 && !store().isSliderDragging;
  });
  await step('a failed preview says so, and the next good one clears it', async () => {
    failPreview = true;
    await pick(2);
    const said = !!document.querySelector('[role=alert]')?.textContent;
    failPreview = false;
    await pick(1);
    return said && !document.querySelector('[role=alert]')?.textContent;
  });
  await step('Apply puts it into the edit with nothing in between', async () => {
    const seen = new Set<string>();
    const stop = useEditorStore.subscribe(() => {
      // What is on screen once these changes are in, as React draws them.
      queueMicrotask(() => {
        const now = store().previewOverride ?? store().adjustments;
        seen.add((now.aiPatches as any[])?.find((p) => p.patchType === 'sky')?.sky.plate ?? 'none');
      });
    });
    await press('Apply sky', 300);
    stop();
    return (
      [...seen].join() === 'sky1.jpg' &&
      inEdit()?.sky.plate === 'sky1.jpg' &&
      !store().previewOverride &&
      chosen() === 'Sky 1'
    );
  });
  await step('replacing it keeps the opacity it was given', async () => {
    const a = store().adjustments;
    store().setEditor({
      adjustments: { ...a, aiPatches: a.aiPatches.map((p: any) => ({ ...p, opacity: 40 })) } as any,
    });
    await pick(2);
    const shown = onPhoto()?.opacity;
    await press('Replace sky', 700);
    return shown === 40 && inEdit()?.sky.plate === 'sky2.jpg' && inEdit()?.opacity === 40;
  });
  await step('undo brings the earlier sky back, on the photo and in the panel', async () => {
    store().undo();
    await wait(500);
    return inEdit()?.sky.plate !== 'sky2.jpg' && !store().previewOverride && chosen() !== 'Sky 2';
  });
  await step('redo too', async () => {
    store().redo();
    await wait(500);
    return inEdit()?.sky.plate === 'sky2.jpg' && !store().previewOverride && chosen() === 'Sky 2';
  });
  await step('a deleted sky stays gone', async () => {
    await press('Remove the sky', 600);
    return !inEdit() && !store().previewOverride;
  });
  await step('a repair made meanwhile goes under the sky', async () => {
    await pick(1);
    const from = calls.length;
    const a = store().adjustments;
    const heal = { id: 'heal', patchData: { color: 'x', mask: 'y' }, visible: true, opacity: 100, patchType: 'heal' };
    store().setEditor({ adjustments: { ...a, aiPatches: [heal] } as any });
    await wait(1000);
    const since = calls.slice(from);
    const told = since.find((c) => c.command === 'prepare_sky_replacement');
    return (
      told?.args.edits?.aiPatches?.[0]?.id === 'heal' &&
      since.some((c) => c.command === 'preview_sky_on_photo' && c.at > told!.at)
    );
  });
  await step('another photo opens with its own sky, not the last one', async () => {
    const sky = { plate: 'sky3.jpg', options: { ...onPhoto().sky.options, pan: 0.3 }, strokes: [] };
    await open('/b.raw', {
      aiPatches: [{ id: 'b', patchType: 'sky', visible: true, opacity: 100, sky, patchData: {} }],
    });
    await wait(300);
    return chosen() === 'Sky 3' && !store().previewOverride;
  });
  await step('and one without a sky opens with none chosen', async () => {
    await open('/c.raw');
    await wait(300);
    return !chosen() && !store().previewOverride && !!button('Detect sky');
  });
  await step('a sky still being applied when the photo changes is not put on the next', async () => {
    await press('Detect sky');
    await pick(1);
    delay.apply_sky_replacement = 400;
    await press('Apply sky', 60);
    await open('/d.raw');
    await wait(700);
    delay.apply_sky_replacement = 20;
    return !inEdit() && !store().previewOverride;
  });
  await step('a sky still being looked for when the photo changes is not used', async () => {
    delay.prepare_sky_replacement = 300;
    await press('Detect sky', 40);
    await open('/e.raw');
    await wait(700);
    delay.prepare_sky_replacement = 20;
    return !!button('Detect sky') && !store().skyMaskOverlay;
  });
  results.textContent += failures.length ? `\n${failures.length} FAILED` : '\nALL OK';
  (window as any).skyChecks = { failures, text: results.textContent };
};
run();
