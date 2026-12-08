#!/usr/bin/env node
/**
 * Copy the canonical data files into the installable package.
 *
 * `data/*.json` at the repository root are the files humans edit and review.
 * `plugin/data/*.json` is what the bundle reads at runtime. Two copies means
 * they can drift, so `scripts/validate-data.mjs` and the test suite fail when
 * they differ, and this script is the only supported way to move one to the
 * other.
 *
 *   node scripts/sync-data.mjs
 */
import { copyFile, readFile } from 'node:fs/promises'
import { fileURLToPath } from 'node:url'
import { dirname, join } from 'node:path'

const here = dirname(fileURLToPath(import.meta.url))
const root = join(here, '..')

/** Files that ship beside the code and must stay byte-identical. */
export const SYNCED = ['models.json', 'datasets.json']

for (const name of SYNCED) {
  const source = join(root, 'data', name)
  const target = join(root, 'plugin', 'data', name)
  await copyFile(source, target)
  const [a, b] = await Promise.all([readFile(source, 'utf8'), readFile(target, 'utf8')])
  if (a !== b) {
    console.error(`sync failed: ${name} copies differ after copy`)
    process.exit(1)
  }
  console.log(`synced data/${name} -> plugin/data/${name} (${(a.length / 1024).toFixed(1)} KiB)`)
}
