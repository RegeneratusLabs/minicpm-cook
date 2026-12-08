#!/usr/bin/env node
/**
 * `minicpm-cook` — the same seven tools from a shell.
 *
 * Two jobs:
 *
 *   1. Give any harness that can run a command (but does not speak MCP) the full
 *      tool set: `minicpm-cook call <tool> '<json>'`.
 *   2. Write each harness's MCP registration files: `minicpm-cook setup`.
 *
 * Exit codes: 0 success, 1 tool or IO failure, 2 usage error.
 */
import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs'
import { homedir } from 'node:os'
import { dirname, join, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'

import { createToolkit, neutralTool } from '../plugin/lib/instance.js'
import {
  HARNESSES,
  findHarness,
  harnessIds,
  loadSkillSources,
  MARKER,
} from '../adapters/configs.mjs'
import { startServer } from '../mcp/server.mjs'

const ROOT = fileURLToPath(new URL('..', import.meta.url))
const SERVER_PATH = join(ROOT, 'mcp', 'server.mjs')
const SKILLS_ROOT = new URL('../plugin/skills/', import.meta.url)
const VERSION = JSON.parse(readFileSync(new URL('../package.json', import.meta.url), 'utf8')).version

// `minicpm-cook list | head` is ordinary usage. Without this, closing the pipe
// early surfaces as an unhandled EPIPE stack trace instead of a clean exit.
process.stdout.on('error', (error) => {
  if (error.code === 'EPIPE') process.exit(0)
  throw error
})

const USAGE = `minicpm-cook ${VERSION} — OpenBMB MiniCPM tools from any harness

Usage
  minicpm-cook list [--json]
  minicpm-cook call <tool> [json|-] [--arg key=value ...] [--json]
  minicpm-cook skills [name]
  minicpm-cook setup [--target ${harnessIds().join(',')}] [--write] [--dir DIR] [--command CMD] [--force]
  minicpm-cook mcp

Commands
  list      The seven tools, with a one-line purpose each.
  call      Run one tool. Pass arguments as JSON, as --arg flags, or on stdin with '-'.
  skills    The four bundled skills; with a name, print the skill body.
  setup     Print (or write) MCP registration files for each harness.
  mcp       Run the stdio MCP server in the foreground.

Examples
  minicpm-cook call minicpm_catalog '{"family":"minicpm-v"}' --json
  minicpm-cook call minicpm_plan --arg modelId=minicpm5-2b --arg vramGb=24
  minicpm-cook setup --target claude,cursor --write
  minicpm-cook mcp          # what an MCP client runs

Flags
  --json    Print the canonical result value instead of the rendered summary.
  --write   With setup: actually write project files (add --dir to install elsewhere).
  --full    With setup: print verbatim copies (skills, rules) in the dry run too.
  --force   With setup: overwrite files that already exist.
`

/** Entry point. */
async function main(argv) {
  const [command, ...rest] = argv

  if (command === undefined || command === '--help' || command === '-h' || command === 'help') {
    process.stdout.write(USAGE)
    return 0
  }
  if (command === '--version' || command === '-v' || command === 'version') {
    process.stdout.write(`${VERSION}\n`)
    return 0
  }

  switch (command) {
    case 'list':
      return listTools(rest)
    case 'call':
    case 'run':
      return callTool(rest)
    case 'skills':
    case 'skill':
      return showSkills(rest)
    case 'setup':
    case 'install':
      return setup(rest)
    case 'mcp':
    case 'serve':
      return startServer()
    default:
      process.stderr.write(`unknown command "${command}"\n\n${USAGE}`)
      return 2
  }
}

/** `list` — the catalog of tools. */
function listTools(argv) {
  const json = argv.includes('--json')
  const toolkit = createToolkit()
  const tools = toolkit.tools.map(neutralTool)

  if (json) {
    process.stdout.write(`${JSON.stringify(tools, null, 2)}\n`)
    return 0
  }

  const width = Math.max(...tools.map((tool) => tool.name.length))
  for (const tool of tools) {
    const firstLine = tool.description.split(/(?<=\.)\s/u)[0] ?? tool.description
    process.stdout.write(`${tool.name.padEnd(width)}  ${firstLine}\n`)
  }
  process.stdout.write(`\n${tools.length} tools. Skills: ${toolkit.skills.map((skill) => skill.name).join(', ')}\n`)
  return 0
}

/** `call` — run one tool. */
async function callTool(argv) {
  const { positionals, flags, args } = parseArgs(argv)
  const name = positionals[0]
  if (name === undefined) {
    process.stderr.write('call needs a tool name; run `minicpm-cook list`\n')
    return 2
  }

  let input = args
  if (positionals.length > 1) {
    const raw = positionals[1] === '-' ? await readStdin() : positionals[1]
    let parsed
    try {
      parsed = JSON.parse(raw)
    } catch (error) {
      process.stderr.write(`argument JSON did not parse: ${error.message}\n`)
      return 2
    }
    if (parsed === null || typeof parsed !== 'object' || Array.isArray(parsed)) {
      process.stderr.write('tool arguments must be a JSON object\n')
      return 2
    }
    input = { ...parsed, ...args }
  }

  const toolkit = createToolkit()
  const tool = toolkit.tool(name)
  if (tool === undefined) {
    process.stderr.write(`unknown tool "${name}". Known: ${toolkit.tools.map((entry) => entry.name).join(', ')}\n`)
    return 2
  }

  // Reject unknown keys instead of letting them fall through to a default. A
  // misspelled `gpuVramGb` used to produce a confident 24 GB plan for an 8 GB
  // card because the real parameter is `vramGb` and the extra key was ignored.
  const declared = tool.parameters?.properties ?? {}
  const unknown = Object.keys(input).filter((key) => !(key in declared))
  if (unknown.length > 0) {
    process.stderr.write(
      `unknown argument(s) for ${name}: ${unknown.join(', ')}\n` +
      `Known: ${Object.keys(declared).join(', ')}\n`,
    )
    return 2
  }

  try {
    const value = await tool.execute(input, { signal: undefined })
    if (flags.has('--json')) {
      process.stdout.write(`${JSON.stringify(value, null, 2)}\n`)
      return 0
    }
    const blocks = tool.output?.render?.(input, value) ?? []
    const text = blocks.map((block) => block.text).filter(Boolean).join('\n')
    process.stdout.write(`${text || JSON.stringify(value, null, 2)}\n`)
    return 0
  } catch (error) {
    process.stderr.write(`${error.name === 'MinicpmCookError' ? '' : `${error.name}: `}${error.message}\n`)
    return 1
  }
}

/** `skills` — list, or print one body. */
function showSkills(argv) {
  const toolkit = createToolkit()
  const name = argv.find((entry) => !entry.startsWith('-'))

  if (name === undefined) {
    for (const skill of toolkit.skills) {
      process.stdout.write(`${skill.name}\n  ${skill.description}\n\n`)
    }
    return 0
  }

  const skill = toolkit.skill(name)
  if (skill === undefined) {
    process.stderr.write(`unknown skill "${name}". Known: ${toolkit.skills.map((entry) => entry.name).join(', ')}\n`)
    return 2
  }
  process.stdout.write(`${skill.content}\n`)
  return 0
}

/**
 * `setup` — emit or write per-harness registration.
 *
 * Default is a dry run: everything goes to stdout, nothing is written. That is
 * the safe default, because several of these paths are user-level config files
 * that belong to other tools.
 */
function setup(argv) {
  const { flags, values } = parseArgs(argv)
  const targets = targetList(values)
  const write = flags.has('--write')
  const force = flags.has('--force')
  const full = flags.has('--full')
  const dir = dirFlag(values)
  const command = values.get('--command')
  const skills = loadSkillSources(SKILLS_ROOT)
  const ctx = { serverPath: SERVER_PATH, command, skills }

  const unknown = targets.filter((target) => findHarness(target) === undefined)
  if (unknown.length > 0) {
    process.stderr.write(`unknown target(s): ${unknown.join(', ')}. Known: ${harnessIds().join(', ')}\n`)
    return 2
  }

  let failures = 0
  for (const id of targets) {
    const harness = findHarness(id)
    const files = harness.files(ctx)
    process.stdout.write(`\n${write ? '' : '# '}${harness.name}\n`)
    if (!write) process.stdout.write(`${indent(harness.summary)}\n\n`)

    for (const file of files) {
      const destination = destinationFor(file, { dir, write })
      if (destination === null) {
        const why = file.scope === 'user'
          ? 'user scope: add --dir to install'
          : 'dry run: add --write to install'
        process.stdout.write(`  ${file.path}  (${why})\n`)
        process.stdout.write(preview(file, full))
        continue
      }

      const result = writeFile(file, destination, { force })
      if (result === 'error') failures += 1
      if (write) process.stdout.write(`  ${result} ${destination}\n`)
      else process.stdout.write(preview(file, full))
    }

    if (!write && harness.notes.length > 0) {
      process.stdout.write(`\n  notes:\n${harness.notes.map((note) => `  - ${note}`).join('\n')}\n`)
    }
  }

  if (!write) {
    process.stdout.write(`\nNothing was written. Add --write to install into ${dir ?? 'this directory'}.\n`)
    process.stdout.write(`Server path: ${SERVER_PATH}\n`)
  }

  return failures === 0 ? 0 : 1
}

/** Resolve a file's destination, or null when it should only be printed. */
function destinationFor(file, { dir, write }) {
  if (!write) return null
  if (file.scope === 'user') {
    if (dir === undefined) return null
    return resolve(dir, file.path)
  }
  return resolve(dir ?? process.cwd(), file.path)
}

/**
 * Write one file, merging where the format allows it.
 *
 * A JSON file keeps its other keys; a TOML file gets our table appended; a
 * markdown file replaces only the block between our markers; a skill or rule
 * file is replaced when its content differs, because it is namespaced and stale
 * skill text is worse than an overwrite.
 */
function writeFile(file, destination, { force }) {
  try {
    const existed = existsSync(destination)
    mkdirSync(dirname(destination), { recursive: true })

    if (!existed || force) {
      writeFileSync(destination, renderFile(file), 'utf8')
      return existed ? 'replaced' : 'wrote'
    }

    const current = readFileSync(destination, 'utf8')

    if (file.kind === 'json') {
      const merged = mergeJson(current, file.content)
      if (merged === null) {
        process.stdout.write(`  skipped ${destination}: existing file is not valid JSON\n`)
        return 'skipped'
      }
      if (merged === current) return 'unchanged'
      writeFileSync(destination, merged, 'utf8')
      return 'merged'
    }

    if (file.kind === 'toml') {
      if (current.includes('[mcp_servers.minicpm]')) return 'unchanged'
      writeFileSync(destination, `${current.replace(/\n*$/u, '\n\n')}${renderFile(file)}`, 'utf8')
      return 'appended'
    }

    if (file.kind === 'markdown') {
      const block = renderFile(file)
      const pattern = new RegExp(`<!-- ${MARKER}:start -->[\\s\\S]*?<!-- ${MARKER}:end -->`, 'u')
      const next = pattern.test(current)
        ? current.replace(pattern, block)
        : `${current.replace(/\n*$/u, '\n\n')}${block}\n`
      if (next === current) return 'unchanged'
      writeFileSync(destination, next, 'utf8')
      return 'merged'
    }

    // Skill and rule files are ours and are namespaced, so a newer copy from
    // this repository replaces an older one. Silent staleness would be worse
    // than the overwrite: the skill text is what steers the agent.
    const next = renderFile(file)
    if (next === current) return 'unchanged'
    writeFileSync(destination, next, 'utf8')
    return 'updated'
  } catch (error) {
    process.stderr.write(`  failed ${destination}: ${error.message}\n`)
    return 'error'
  }
}

/** Deep-merge our mcpServers entry into an existing JSON config. */
function mergeJson(current, addition) {
  let parsed
  try {
    parsed = JSON.parse(current)
  } catch {
    return null
  }
  if (parsed === null || typeof parsed !== 'object' || Array.isArray(parsed)) return null

  const serverKey = Object.keys(addition.mcpServers ?? {})[0]
  if (serverKey !== undefined) {
    parsed.mcpServers = { ...(parsed.mcpServers ?? {}), ...addition.mcpServers }
  }
  return `${JSON.stringify(parsed, null, 2)}\n`
}

/** The text a file should contain. */
function renderFile(file) {
  if (typeof file.content === 'string') {
    return file.content.endsWith('\n') ? file.content : `${file.content}\n`
  }
  return `${JSON.stringify(file.content, null, 2)}\n`
}

/** `--target a,b` or `--target all`; defaults to every harness. */
function targetList(values) {
  const raw = values.get('--target') ?? values.get('--targets') ?? 'all'
  const entries = String(raw).split(',').map((entry) => entry.trim()).filter(Boolean)
  if (entries.includes('all')) return HARNESSES.map((harness) => harness.id)
  return entries
}

function dirFlag(values) {
  const raw = values.get('--dir')
  if (raw === undefined) return undefined
  return raw === '~' ? homedir() : resolve(raw.replace(/^~/u, homedir()))
}

/** One file in dry-run output: the content, or a line count for verbatim copies. */
function preview(file, full) {
  if (!full && file.kind === 'text') {
    const lines = renderFile(file).split('\n').length
    return `    (verbatim copy, ${lines} lines — add --full to print)\n`
  }
  return `${indent(renderFile(file), '    ')}\n`
}

/** Split argv into positionals, boolean flags, and key/value flags. */
function parseArgs(argv) {
  const positionals = []
  const flags = new Set()
  const values = new Map()
  const args = {}

  for (let index = 0; index < argv.length; index += 1) {
    const token = argv[index]
    if (token === '--arg' || token.startsWith('--arg=')) {
      const pair = token.startsWith('--arg=') ? token.slice(6) : argv[++index]
      const equals = String(pair ?? '').indexOf('=')
      if (equals <= 0) {
        process.stderr.write(`--arg expects key=value, got "${pair}"\n`)
        continue
      }
      args[pair.slice(0, equals)] = parseValue(pair.slice(equals + 1))
      continue
    }
    if (token.startsWith('--') && token.includes('=')) {
      const equals = token.indexOf('=')
      values.set(token.slice(0, equals), token.slice(equals + 1))
      continue
    }
    if (token.startsWith('--')) {
      flags.add(token)
      // --target/--dir/--command take the next token when it is not a flag.
      if (['--target', '--targets', '--dir', '--command'].includes(token)) {
        const next = argv[index + 1]
        if (next !== undefined && !next.startsWith('--')) {
          values.set(token, next)
          index += 1
        }
      }
      continue
    }
    positionals.push(token)
  }

  return { positionals, flags, values, args }
}

/** Accept JSON scalars in --arg values, else keep the string. */
function parseValue(raw) {
  const trimmed = String(raw)
  try {
    return JSON.parse(trimmed)
  } catch {
    return trimmed
  }
}

function readStdin() {
  return new Promise((resolvePromise) => {
    const chunks = []
    process.stdin.on('data', (chunk) => chunks.push(chunk))
    process.stdin.on('end', () => resolvePromise(Buffer.concat(chunks).toString('utf8')))
    process.stdin.resume()
  })
}

function indent(text, prefix = '  ') {
  return String(text).split('\n').map((line) => (line === '' ? line : `${prefix}${line}`)).join('\n')
}

main(process.argv.slice(2))
  .then((code) => {
    process.exitCode = code ?? 0
  })
  .catch((error) => {
    process.stderr.write(`${error.stack ?? error.message}\n`)
    process.exitCode = 1
  })
