/**
 * The Node shell adapter and the shared toolkit factory.
 *
 * The adapter exists so `minicpm_doctor` works outside DSH; these tests pin the
 * three things it must not get wrong: timeouts, output bounds, and exit codes.
 */
import { test } from 'node:test'
import assert from 'node:assert/strict'

import { createNodeShell } from '../plugin/lib/shell.js'
import { createToolkit, neutralTool } from '../plugin/lib/instance.js'

test('resolve fills defaults and clamps the timeout', () => {
  const shell = createNodeShell()
  const spec = shell.resolve({ command: 'true' })
  assert.equal(spec.command, 'true')
  assert.equal(spec.workdir, process.cwd())
  assert.equal(spec.timeoutMs, 20_000)
  assert.equal(spec.stdoutMaxBytes, 256 * 1024)

  assert.equal(shell.resolve({ command: 'true', timeoutMs: 1 }).timeoutMs, 1_000)
  assert.equal(shell.resolve({ command: 'true', timeoutMs: 10_000_000 }).timeoutMs, 600_000)
})

test('resolve rejects an empty command', () => {
  const shell = createNodeShell()
  assert.throws(() => shell.resolve({ command: '' }), TypeError)
  assert.throws(() => shell.resolve({}), TypeError)
})

test('execute reports stdout, stderr and exit code', async () => {
  const shell = createNodeShell()
  const execution = await shell.execute(shell.resolve({ command: 'echo out; echo err >&2' }))
  const result = await execution.result()
  assert.equal(result.stdout.text.trim(), 'out')
  assert.equal(result.stderr.text.trim(), 'err')
  assert.equal(result.exitCode, 0)
  assert.equal(result.timedOut, false)
})

test('execute passes through a non-zero exit code', async () => {
  const shell = createNodeShell()
  const result = await (await shell.execute(shell.resolve({ command: 'exit 3' }))).result()
  assert.equal(result.exitCode, 3)
})

test('output is bounded and the truncation is visible', async () => {
  const shell = createNodeShell()
  const spec = shell.resolve({ command: "printf 'abcdefghij'", stdoutMaxBytes: 4 })
  const result = await (await shell.execute(spec)).result()
  assert.equal(result.stdout.text, 'abcd')
  assert.equal(result.stdout.truncated, true)
  assert.equal(result.stdout.droppedBytes, 6)
})

test('a command that overruns its timeout is killed and reported', async () => {
  const shell = createNodeShell()
  const spec = shell.resolve({ command: 'sleep 5', timeoutMs: 1_000 })
  const result = await (await shell.execute(spec)).result()
  assert.equal(result.timedOut, true)
  assert.equal(result.timeoutMs, 1_000)
})

test('the toolkit exposes seven tools and four skills without a harness', () => {
  const toolkit = createToolkit()
  assert.equal(toolkit.tools.length, 7)
  assert.equal(toolkit.skills.length, 4)
  assert.equal(toolkit.tool('minicpm_plan').name, 'minicpm_plan')
  assert.equal(toolkit.tool('nope'), undefined)
  assert.equal(toolkit.skill('minicpm-serve').name, 'minicpm-serve')
})

test('a neutral tool is MCP-shaped', () => {
  const toolkit = createToolkit()
  const tool = neutralTool(toolkit.tool('minicpm_catalog'))
  assert.equal(tool.inputSchema, toolkit.tool('minicpm_catalog').parameters)
  assert.equal(tool.title, 'Catalog')
  assert.equal(tool.annotations.readOnlyHint, true)
  assert.equal(typeof tool.execute, 'function')
  assert.equal(typeof tool.render, 'function')
})

test('a host that reports no shell makes the doctor degrade instead of probing', async () => {
  const toolkit = createToolkit({ getShell: () => null })
  const doctor = toolkit.tool('minicpm_doctor')
  const value = await doctor.execute({}, {})
  assert.equal(value.available, false)
  assert.equal(value.verdict, 'unknown')
})
