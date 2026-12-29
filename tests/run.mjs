// Runs every tests/*.test.* file: `npm test`, or `npm test -- readings` for the ones so named.
import { spawnSync } from 'node:child_process';
import { mkdtempSync, readdirSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { build } from 'esbuild';

const here = dirname(fileURLToPath(import.meta.url));
const wanted = process.argv.slice(2);
const files = readdirSync(here).filter(
  (f) => /\.test\.(ts|mjs)$/.test(f) && (!wanted.length || wanted.some((w) => f.includes(w))),
);
if (!files.length) {
  console.error('No test files match.');
  process.exit(1);
}
const out = mkdtempSync(join(tmpdir(), 'frontend-tests-'));
try {
  await build({
    entryPoints: files.map((f) => join(here, f)),
    outdir: out,
    outExtension: { '.js': '.mjs' },
    bundle: true,
    platform: 'node',
    format: 'esm',
    // Some packages are CommonJS and ask for `require` at run time.
    banner: { js: "import { createRequire as __cr } from 'node:module'; const require = __cr(import.meta.url);" },
    logLevel: 'error',
  });
  const built = files.map((f) => join(out, f.replace(/\.(ts|mjs)$/, '.mjs')));
  process.exitCode = spawnSync(process.execPath, ['--test', ...built], { stdio: 'inherit' }).status ?? 1;
} finally {
  rmSync(out, { recursive: true, force: true });
}
