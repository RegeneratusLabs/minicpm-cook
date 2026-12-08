/**
 * CLI tests: the shell-facing surface, plus the per-harness setup writer.
 *
 * These run the CLI as an external process, because that is how a harness with a
 * bash tool will call it.
 */
import { test } from 'node:test'
import assert from 'node:assert/strict'
import { execFileSync } from 'node:child_process'
import { mkdtempSync, readFileSync, writeFileSync, existsSync } from 'node:fs'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import { fileURLToPath } from 'node:url'

const CLI = fileURLToPath(new URL('../bin/minicpm-cook.mjs', import.meta.url))
const SERVER = fileURLToPath(new URL('../mcp/server.mjs', import.meta.url))

/** Run the CLI, returning stdout; throws with stderr on a non-zero exit. */
function cli(args, options = {}) {
  return execFileSync(process.execPath, [CLI, ...args], {
    encoding: 'utf8',
    stdio: ['ignore', 'pipe', 'pipe'],
    ...options,
  })
}

/** Run the CLI expecting a specific exit code. */
function cliStatus(args, options = {}) {
  try {
    const stdout = cli(args, options)
    return { status: 0, stdout, stderr: '' }
  } catch (error) {
    return { status: error.status, stdout: error.stdout ?? '', stderr: error.stderr ?? '' }
  }
}

test('list prints the seven tools', () => {
  const output = cli(['list'])
  for (const name of ['minicpm_catalog', 'minicpm_plan', 'minicpm_doctor', 'minicpm_publish']) {
    assert.match(output, new RegExp(name, 'u'))
  }
  assert.match(output, /7 tools/u)
})

test('list --json is the full descriptor set', () => {
  const tools = JSON.parse(cli(['list', '--json']))
  assert.equal(tools.length, 7)
  const catalog = tools.find((tool) => tool.name === 'minicpm_catalog')
  assert.equal(catalog.inputSchema.type, 'object')
  assert.ok(catalog.inputSchema.properties.family)
})

test('call accepts positional JSON', () => {
  const value = JSON.parse(cli(['call', 'minicpm_catalog', '{"family":"minicpm-v"}', '--json']))
  assert.ok(value.matched > 0)
  assert.ok(value.models.every((model) => model.family === 'minicpm-v'))
})

test('call accepts repeated --arg flags, parsing scalars', () => {
  const value = JSON.parse(cli([
    'call', 'minicpm_plan',
    '--arg', 'modelId=minicpm5-2b',
    '--arg', 'vramGb=8',
    '--json',
  ]))
  assert.equal(value.model, 'minicpm5-2b')
  // 8, not the 24 default: this asserts the flag is read rather than that the
  // default happens to match what the test passed.
  assert.equal(value.hardware.vramGb, 8)
  assert.equal(value.training.estimate, true)
})

test('call rejects an unknown argument instead of silently defaulting', () => {
  // `gpuVramGb` was documented for months; it is not a parameter.
  const result = cliStatus(['call', 'minicpm_plan', '--arg', 'modelId=minicpm5-2b', '--arg', 'gpuVramGb=8'])
  assert.equal(result.status, 2)
  assert.match(result.stderr, /unknown argument/u)
})

test('call renders a summary by default', () => {
  const output = cli(['call', 'minicpm_serve', '--arg', 'modelId=minicpm5-2b', '--arg', 'backend=vllm'])
  assert.match(output, /vllm serve/u)
})

test('unknown tool and unknown command exit 2', () => {
  assert.equal(cliStatus(['call', 'minicpm_nope']).status, 2)
  assert.equal(cliStatus(['nonsense']).status, 2)
})

test('a tool failure exits 1 with the hint, not a stack trace', () => {
  const result = cliStatus(['call', 'minicpm_check_dataset'])
  assert.equal(result.status, 1)
  assert.match(result.stderr, /path|records/u)
  assert.doesNotMatch(result.stderr, /\n\s+at /u)
})

test('skills lists four and prints one body', () => {
  const list = cli(['skills'])
  assert.equal((list.match(/minicpm-(family|finetune|serve|publish)/gu) ?? []).length >= 4, true)
  const body = cli(['skills', 'minicpm-family'])
  assert.match(body, /^# Choosing a MiniCPM model/mu)
})

test('setup dry run writes nothing and prints the server command', () => {
  const dir = mkdtempSync(join(tmpdir(), 'minicpm-setup-dry-'))
  const output = cli(['setup', '--target', 'claude'], { cwd: dir })
  assert.match(output, /\.mcp\.json/u)
  assert.match(output, /mcp\/server\.mjs/u)
  assert.match(output, /CLAUDE\.md/u)
  assert.equal(existsSync(join(dir, '.mcp.json')), false)
  assert.equal(existsSync(join(dir, 'CLAUDE.md')), false)
})

test('setup writes project files, and merges instead of clobbering', () => {
  const dir = mkdtempSync(join(tmpdir(), 'minicpm-setup-write-'))

  // An existing config with another server must survive.
  writeFileSync(join(dir, '.mcp.json'), JSON.stringify({ mcpServers: { other: { command: 'other' } } }), 'utf8')

  cli(['setup', '--target', 'claude', '--write', '--dir', dir])

  const config = JSON.parse(readFileSync(join(dir, '.mcp.json'), 'utf8'))
  assert.equal(config.mcpServers.other.command, 'other')
  assert.equal(config.mcpServers.minicpm.command, 'node')
  assert.deepEqual(config.mcpServers.minicpm.args, [SERVER])

  for (const name of ['minicpm-family', 'minicpm-finetune', 'minicpm-serve', 'minicpm-publish']) {
    const skill = readFileSync(join(dir, '.claude', 'skills', name, 'SKILL.md'), 'utf8')
    assert.match(skill, /^---\nname: /u)
  }
  assert.match(readFileSync(join(dir, 'CLAUDE.md'), 'utf8'), /minicpm-cook:start/u)
})

test('setup is idempotent: a second run leaves one instruction block', () => {
  const dir = mkdtempSync(join(tmpdir(), 'minicpm-setup-twice-'))
  cli(['setup', '--target', 'codex', '--write', '--dir', dir])
  cli(['setup', '--target', 'codex', '--write', '--dir', dir])

  const agents = readFileSync(join(dir, 'AGENTS.md'), 'utf8')
  assert.equal((agents.match(/minicpm-cook:start/gu) ?? []).length, 1)

  const toml = readFileSync(join(dir, '.codex', 'config.toml'), 'utf8')
  assert.equal((toml.match(/\[mcp_servers\.minicpm\]/gu) ?? []).length, 1)
})

test('setup refreshes a stale skill copy instead of leaving it behind', () => {
  const dir = mkdtempSync(join(tmpdir(), 'minicpm-setup-refresh-'))
  cli(['setup', '--target', 'claude', '--write', '--dir', dir])
  const skillPath = join(dir, '.claude', 'skills', 'minicpm-family', 'SKILL.md')
  writeFileSync(skillPath, '---\nname: minicpm-family\ndescription: stale\n---\nold body\n', 'utf8')

  cli(['setup', '--target', 'claude', '--write', '--dir', dir])
  const refreshed = readFileSync(skillPath, 'utf8')
  assert.doesNotMatch(refreshed, /old body/u)
  assert.match(refreshed, /^# Choosing a MiniCPM model/mu)
})

test('setup --command overrides how clients launch the server', () => {
  const dir = mkdtempSync(join(tmpdir(), 'minicpm-setup-cmd-'))
  cli(['setup', '--target', 'cursor', '--write', '--dir', dir, '--command', 'npx -y minicpm-cook-mcp'])
  const config = JSON.parse(readFileSync(join(dir, '.cursor', 'mcp.json'), 'utf8'))
  assert.equal(config.mcpServers.minicpm.command, 'npx')
  assert.deepEqual(config.mcpServers.minicpm.args, ['-y', 'minicpm-cook-mcp'])
})

test('unknown setup target exits 2', () => {
  assert.equal(cliStatus(['setup', '--target', 'emacs']).status, 2)
})
