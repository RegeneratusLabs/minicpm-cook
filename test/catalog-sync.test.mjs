/**
 * The catalog ships twice: once at the repository root for humans and review,
 * once inside `plugin/data/` because the bundle reads it relative to itself.
 *
 * The two must be byte-identical, and `npm run validate` checks that. Validate
 * is not part of `npm test` in every workflow, so the check is repeated here:
 * a stale copy is a silent wrong answer, not a packaging detail.
 */
import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { fileURLToPath } from 'node:url'
import { test } from 'node:test'

const root = new URL('../data/models.json', import.meta.url)
const bundled = new URL('../plugin/data/models.json', import.meta.url)
const datasetsRoot = new URL('../data/datasets.json', import.meta.url)
const datasetsBundled = new URL('../plugin/data/datasets.json', import.meta.url)

test('the bundled catalog is byte-identical to the reviewed one', () => {
  const canonical = readFileSync(root, 'utf8')
  const copy = readFileSync(bundled, 'utf8')
  if (canonical !== copy) {
    assert.fail(
      'plugin/data/models.json is stale. Run `npm run sync` and commit the result ' +
      `(root ${canonical.length} bytes, bundle ${copy.length} bytes).`,
    )
  }
  assert.equal(canonical, copy)
})

test('the bundled dataset catalog is byte-identical to the reviewed one', () => {
  const canonical = readFileSync(datasetsRoot, 'utf8')
  const copy = readFileSync(datasetsBundled, 'utf8')
  if (canonical !== copy) {
    assert.fail('plugin/data/datasets.json is stale. Run `npm run sync` and commit the result.')
  }
  assert.equal(canonical, copy)
})

test('both catalog copies parse and describe the same models', () => {
  const canonical = JSON.parse(readFileSync(root, 'utf8'))
  const copy = JSON.parse(readFileSync(bundled, 'utf8'))
  assert.equal(copy.schemaVersion, canonical.schemaVersion)
  assert.deepEqual(
    copy.models.map((model) => model.id),
    canonical.models.map((model) => model.id),
  )
})
