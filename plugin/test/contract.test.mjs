/**
 * Host-contract tests.
 *
 * The tool unit tests call `execute()` directly, so they never see the gate a
 * real host puts in front of a result: DSH rejects any value that is not
 * lossless JSON (`INVALID_TOOL_OUTPUT`), and an MCP client only ever sees what
 * `render()` returns. Both are asserted here, for every tool, so a result shape
 * that only works in-process cannot pass.
 */
import assert from 'node:assert/strict'
import { test } from 'node:test'

import { createToolkit, neutralTool } from '../lib/instance.js'
import { GOALS } from '../lib/plan.js'
import { BACKENDS } from '../lib/serve.js'
import { lossless } from '../lib/toolkit.js'

const toolkit = createToolkit({ getShell: () => null })

/** Models that exercise the edge cases the renderers branch on. */
const MODELS = [
  'minicpm5-2b',     // text, fully verified
  'minicpm-ocr-1.0', // unverified licence: publishing must be blocked
  'minicpm-v-4.6',   // vision, zero variants
]

/** Walk a value and collect every path that is not lossless JSON. */
function violations(value, path = '$') {
  if (value === undefined) return [`${path} is undefined`]
  if (typeof value === 'number' && (!Number.isFinite(value) || Object.is(value, -0))) {
    return [`${path} is not a JSON number`]
  }
  if (typeof value === 'function') return [`${path} is a function`]
  if (value === null || typeof value !== 'object') return []
  const out = []
  for (const [key, child] of Object.entries(value)) {
    out.push(...violations(child, Array.isArray(value) ? `${path}[${key}]` : `${path}.${key}`))
  }
  return out
}

/** Calls that exercise each tool's main path. */
const CALLS = [
  ['minicpm_catalog', {}],
  ['minicpm_catalog', { detail: 'full' }],
  ['minicpm_plan', { modelId: 'minicpm5-2b', goal: 'lora' }],
  ['minicpm_recipe', { modelId: 'minicpm5-2b', toolchain: 'trl' }],
  ['minicpm_check_dataset', { records: [{ messages: [{ role: 'user', content: 'hi' }] }] }],
  ['minicpm_doctor', {}],
  ['minicpm_publish', { modelId: 'minicpm5-2b' }],
  ['minicpm_publish', { modelId: 'minicpm-ocr-1.0' }],
  ['minicpm_serve', { modelId: 'minicpm5-2b', backend: 'vllm' }],
  ['minicpm_serve', { modelId: 'minicpm-v-4.6', backend: 'transformers' }],
]

test('every tool value is lossless JSON', async () => {
  for (const [name, args] of CALLS) {
    const value = await toolkit.tool(name).execute(args, {})
    assert.deepEqual(violations(value), [], `${name} returned a non-lossless value`)
    // A lossless value must survive a JSON round trip unchanged.
    assert.deepEqual(JSON.parse(JSON.stringify(value)), value, `${name} lost data in a JSON round trip`)
  }
})

test('every tool value satisfies the required fields of its own output schema', async () => {
  for (const [name, args] of CALLS) {
    const tool = toolkit.tool(name)
    const value = await tool.execute(args, {})
    for (const key of tool.output.schema.required ?? []) {
      assert.ok(key in value, `${name} is missing required output field "${key}"`)
    }
    for (const [key, schema] of Object.entries(tool.output.schema.properties ?? {})) {
      if (!(key in value)) continue
      if (schema.type === 'array') assert.ok(Array.isArray(value[key]), `${name}.${key} should be an array`)
      if (schema.type === 'object') assert.equal(typeof value[key], 'object', `${name}.${key} should be an object`)
    }
  }
})

test('every plan goal satisfies the plan schema, for every edge-case model', async () => {
  const tool = toolkit.tool('minicpm_plan')
  for (const modelId of MODELS) {
    for (const goal of GOALS) {
      const value = await tool.execute({ modelId, goal }, {})
      // The schema is per-tool, not per-goal: publication and evaluation used to
      // omit `recommendation` while the schema required it, and this is the
      // assertion that pins that for every goal rather than only the sampled one.
      for (const key of tool.output.schema.required ?? []) {
        assert.ok(key in value, `${modelId}/${goal} is missing required output field "${key}"`)
      }
      assert.ok(Array.isArray(value.steps), `${modelId}/${goal} has no steps array`)
    }
  }
})

test('every plan goal renders without throwing and names its subject', async () => {
  const tool = toolkit.tool('minicpm_plan')
  for (const modelId of MODELS) {
    for (const goal of GOALS) {
      const value = await tool.execute({ modelId, goal }, {})
      const text = tool.output.render({ goal }, value).map((block) => block.text).join('\n')
      assert.ok(text.length > 0, `${modelId}/${goal} rendered nothing`)
      assert.ok(!text.includes('undefined'), `${modelId}/${goal} rendered a literal "undefined"`)
      assert.match(text, /goal: /, `${modelId}/${goal} did not state its goal`)
    }
  }
})

test('every serve backend renders without throwing', async () => {
  const tool = toolkit.tool('minicpm_serve')
  for (const backend of BACKENDS) {
    const value = await tool.execute({ modelId: 'minicpm5-2b', backend }, {})
    const text = tool.output.render({ backend }, value).map((block) => block.text).join('\n')
    assert.ok(!text.includes('undefined'), `backend ${backend} rendered a literal "undefined"`)
  }
})

test('neutralTool keeps the lossless execute and the renderer', async () => {
  // bin/ and mcp/ call tools through this projection; if it ever re-derived the
  // raw execute, the host-contract guarantee would silently disappear there.
  const tool = toolkit.tool('minicpm_plan')
  const neutral = neutralTool(tool)
  assert.equal(neutral.execute, tool.execute)
  assert.equal(neutral.render, tool.output.render)

  const value = await neutral.execute({ modelId: 'minicpm5-2b', goal: 'publish' }, {})
  assert.deepEqual(violations(value), [])
  assert.ok('recommendation' in value)
  assert.ok('compliance' in value)
})

test('lossless handles the values JSON.stringify would silently change', () => {
  assert.deepEqual(lossless({ a: undefined, b: 1 }), { b: 1 })
  assert.deepEqual(lossless([1, undefined, 3]), [1, null, 3])
  assert.equal(lossless(-0), 0)
  assert.equal(lossless(NaN), null)
  assert.equal(lossless(Infinity), null)
  assert.equal(lossless(new Date(0)), new Date(0).toISOString())
  // Nested structures are cleaned, not just the top level.
  assert.deepEqual(lossless({ a: [{ b: undefined, c: 2 }] }), { a: [{ c: 2 }] })
})
