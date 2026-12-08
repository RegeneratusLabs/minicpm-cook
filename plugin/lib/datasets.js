/**
 * Curated training-data sources.
 *
 * The model catalog answers "which MiniCPM". This answers the question that
 * follows it: "on what data". It is deliberately small — a dataset earns an
 * entry only when a fine-tuner could realistically use it, and the entry says
 * whether it is SFT-shaped rather than implying that a high tier means so.
 *
 * Loaded once and frozen, like the model catalog.
 */
import { readFileSync } from 'node:fs'

/** Path of the bundled dataset catalog, resolved relative to this module. */
export const DATASETS_URL = new URL('../data/datasets.json', import.meta.url)

/**
 * Load and freeze the dataset catalog.
 * @param url override, used by tests.
 * @returns the frozen catalog object.
 */
export function loadDatasets(url = DATASETS_URL) {
  const raw = readFileSync(url, 'utf8')
  return deepFreeze(JSON.parse(raw))
}

/**
 * Filter the curated list.
 *
 * @param catalog loaded dataset catalog.
 * @param filter.stage 'sft' | 'sft-agent' | 'preference' | 'rl' | 'pretrain'.
 * @param filter.sftReady only datasets that are already SFT-shaped.
 * @param filter.redistributable only datasets that permit re-hosting.
 * @param filter.query free-text match on name, id, why and languages.
 * @returns matching datasets.
 */
export function queryDatasets(catalog, filter = {}) {
  const { stage, sftReady, redistributable, query } = filter
  const needle = typeof query === 'string' ? query.trim().toLowerCase() : ''

  return (catalog.datasets ?? []).filter((dataset) => {
    if (stage !== undefined && dataset.stage !== stage) return false
    if (sftReady === true && dataset.sftReady !== true) return false
    if (redistributable === true && dataset.redistributable !== true) return false
    if (needle.length > 0) {
      const haystack = [
        dataset.id,
        dataset.name,
        dataset.stage,
        dataset.tier,
        dataset.why,
        ...(dataset.languages ?? []),
      ].join(' ').toLowerCase()
      if (!haystack.includes(needle)) return false
    }
    return true
  })
}

/**
 * The upstream data-processing tools, filtered by tier or role.
 *
 * Recorded for a negative reason as much as a positive one: four of the five
 * target math or web pre-training corpora, so the honest answer to "do I need
 * these for a fine-tune" is usually "no". The catalog says that explicitly
 * instead of leaving a user to discover it.
 *
 * @param catalog loaded dataset catalog.
 * @param filter.tier 'L0' | 'L1' | 'L2' | 'L3' | 'L4'.
 * @param filter.query free-text match on name, role and what.
 * @returns matching tools.
 */
export function queryTools(catalog, filter = {}) {
  const { tier, query } = filter
  const needle = typeof query === 'string' ? query.trim().toLowerCase() : ''
  return (catalog.tools ?? []).filter((tool) => {
    if (tier !== undefined && tool.tier !== tier) return false
    if (needle.length > 0) {
      const haystack = [tool.id, tool.name, tool.tier, tool.role, tool.what, tool.relevance].join(' ').toLowerCase()
      if (!haystack.includes(needle)) return false
    }
    return true
  })
}

/**
 * Resolve a dataset by id or repository, tolerating the spellings people type.
 * @param catalog loaded dataset catalog.
 * @param name id, name, or Hugging Face repository.
 * @returns the dataset, or undefined.
 */
export function getDataset(catalog, name) {
  if (typeof name !== 'string' || name === '') return undefined
  const needle = name.trim().toLowerCase()
  return (catalog.datasets ?? []).find((dataset) =>
    dataset.id === needle ||
    dataset.name.toLowerCase() === needle ||
    dataset.repository?.toLowerCase() === needle)
}

/** One-line guidance for a dataset, in the voice the tools use. */
export function datasetCaveats(dataset) {
  if (dataset === undefined) return []
  const notes = []
  if (dataset.sftReady !== true) {
    notes.push(
      `${dataset.name} is ${dataset.tier} ${dataset.stage} data whose records are not in chat-message shape: ` +
      'convert it before training, or the validator will reject every record.',
    )
  }
  if (dataset.licenceVerified !== true) {
    notes.push(`${dataset.name}'s licence is not verified; treat redistribution as blocked until a human confirms it.`)
  } else if (dataset.redistributable !== true) {
    notes.push(
      `${dataset.name} is ${dataset.licence} but the publisher forbids re-hosting it: use it locally, cite the source.`,
    )
  }
  if (dataset.recordSchema?.includes('not stated') || dataset.recordSchema?.includes('not verified')) {
    notes.push(`Record shape for ${dataset.name} is documented loosely; inspect one split before a full run.`)
  }
  return notes
}

/** Recursively freeze an object graph. */
function deepFreeze(value) {
  if (value === null || typeof value !== 'object' || Object.isFrozen(value)) return value
  Object.freeze(value)
  for (const child of Object.values(value)) deepFreeze(child)
  return value
}
