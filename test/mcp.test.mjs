/**
 * MCP protocol tests.
 *
 * The server is spawned the way a harness spawns it — one process, JSON-RPC on
 * stdin/stdout — because the wire format is the contract these tests care about.
 * Nothing here imports the server's internals except the error helper.
 */
import { test } from 'node:test'
import assert from 'node:assert/strict'
import { spawnSync } from 'node:child_process'
import { readFileSync } from 'node:fs'
import { fileURLToPath } from 'node:url'

const SERVER = fileURLToPath(new URL('../mcp/server.mjs', import.meta.url))
const VERSION = JSON.parse(readFileSync(new URL('../package.json', import.meta.url), 'utf8')).version

/** Send a batch of messages, return responses indexed by id. */
function exchange(messages) {
  const child = spawnSync(process.execPath, [SERVER], {
    input: `${messages.map((message) => JSON.stringify(message)).join('\n')}\n`,
    encoding: 'utf8',
    timeout: 30_000,
  })
  assert.equal(child.error, undefined, `server failed: ${child.error?.message}`)

  const lines = child.stdout.split('\n').filter((line) => line.trim() !== '')
  const responses = lines.map((line) => {
    try {
      return JSON.parse(line)
    } catch (error) {
      assert.fail(`stdout was not JSON-RPC: ${line}\n${error.message}`)
    }
  })
  const byId = new Map(responses.map((response) => [response.id, response]))
  return { responses, byId, stderr: child.stderr }
}

const INITIALIZE = {
  jsonrpc: '2.0',
  id: 1,
  method: 'initialize',
  params: {
    protocolVersion: '2025-06-18',
    capabilities: {},
    clientInfo: { name: 'test-harness', version: '0.0.0' },
  },
}

test('initialize advertises tools and prompts, and echoes a supported version', () => {
  const { byId } = exchange([INITIALIZE])
  const result = byId.get(1).result
  assert.equal(result.protocolVersion, '2025-06-18')
  assert.equal(result.serverInfo.name, 'minicpm-cook')
  assert.equal(result.serverInfo.version, VERSION)
  assert.equal(result.capabilities.tools !== undefined, true)
  assert.equal(result.capabilities.prompts !== undefined, true)
  assert.match(result.instructions, /minicpm_catalog/u)
})

test('an unsupported protocol version falls back to the newest one', () => {
  const { byId } = exchange([{ ...INITIALIZE, params: { ...INITIALIZE.params, protocolVersion: '1999-01-01' } }])
  assert.equal(byId.get(1).result.protocolVersion, '2025-06-18')
})

test('tools/list returns all seven tools with JSON Schema inputs', () => {
  const { byId } = exchange([INITIALIZE, { jsonrpc: '2.0', id: 2, method: 'tools/list' }])
  const { tools } = byId.get(2).result
  assert.equal(tools.length, 7)
  assert.deepEqual(
    tools.map((tool) => tool.name).sort(),
    [
      'minicpm_catalog',
      'minicpm_check_dataset',
      'minicpm_doctor',
      'minicpm_plan',
      'minicpm_publish',
      'minicpm_recipe',
      'minicpm_serve',
    ],
  )
  for (const tool of tools) {
    assert.equal(tool.inputSchema.type, 'object', `${tool.name} inputSchema`)
    assert.equal(typeof tool.inputSchema.properties, 'object')
    assert.equal(tool.annotations.readOnlyHint, true, `${tool.name} should be read-only`)
    assert.ok(tool.description.length > 40)
    assert.ok(tool.title.length > 0)
  }
})

test('tools/call returns rendered content plus the structured value', () => {
  const { byId } = exchange([
    INITIALIZE,
    {
      jsonrpc: '2.0',
      id: 2,
      method: 'tools/call',
      params: { name: 'minicpm_catalog', arguments: { maxParamsB: 2 } },
    },
  ])
  const result = byId.get(2).result
  assert.equal(result.isError, false)
  assert.equal(result.content[0].type, 'text')
  assert.match(result.content[0].text, /model\(s\)/u)
  assert.equal(result.structuredContent.matched, result.structuredContent.models.length)
  assert.ok(result.structuredContent.matched > 0)
  assert.ok(result.structuredContent.models.every((model) => model.paramsB <= 2))
})

test('a tool error is content with isError, not a broken transport', () => {
  const { byId } = exchange([
    INITIALIZE,
    {
      jsonrpc: '2.0',
      id: 2,
      method: 'tools/call',
      params: { name: 'minicpm_check_dataset', arguments: {} },
    },
  ])
  const result = byId.get(2).result
  assert.equal(result.isError, true)
  assert.match(result.content[0].text, /path|records/u)
})

test('an unknown tool is an invalid-params error that lists the alternatives', () => {
  const { byId } = exchange([
    INITIALIZE,
    { jsonrpc: '2.0', id: 2, method: 'tools/call', params: { name: 'minicpm_nope', arguments: {} } },
  ])
  const response = byId.get(2)
  assert.equal(response.error.code, -32602)
  assert.equal(response.error.data.available.length, 7)
})

test('prompts expose the four skills, and prompts/get returns the body', () => {
  const { byId } = exchange([
    INITIALIZE,
    { jsonrpc: '2.0', id: 2, method: 'prompts/list' },
    { jsonrpc: '2.0', id: 3, method: 'prompts/get', params: { name: 'minicpm-family' } },
  ])
  const prompts = byId.get(2).result.prompts
  assert.deepEqual(
    prompts.map((prompt) => prompt.name).sort(),
    ['minicpm-family', 'minicpm-finetune', 'minicpm-publish', 'minicpm-serve'],
  )
  const got = byId.get(3).result
  assert.equal(got.messages[0].role, 'user')
  assert.match(got.messages[0].content.text, /MiniCPM/u)
  assert.ok(got.messages[0].content.text.length > 500)
})

test('notifications get no reply, malformed input gets a parse error', () => {
  const child = spawnSync(process.execPath, [SERVER], {
    input: `${JSON.stringify(INITIALIZE)}\n{"jsonrpc":"2.0","method":"notifications/initialized"}\nnot json\n`,
    encoding: 'utf8',
    timeout: 30_000,
  })
  const responses = child.stdout.split('\n').filter(Boolean).map((line) => JSON.parse(line))
  assert.equal(responses.length, 2, `expected init + parse error, got ${JSON.stringify(responses)}`)
  assert.equal(responses[1].error.code, -32700)
})

test('an unknown method is method-not-found, not a crash', () => {
  const { byId } = exchange([INITIALIZE, { jsonrpc: '2.0', id: 9, method: 'nope/nope' }])
  assert.equal(byId.get(9).error.code, -32601)
})
