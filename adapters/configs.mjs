/**
 * Per-harness registration files.
 *
 * One MCP server, one CLI, four skills — but every coding harness wants them
 * written down in its own dialect. This module is the table: for each harness,
 * the files to create (or sections to merge) and where they belong.
 *
 * Nothing here touches the filesystem. `bin/minicpm-cook.mjs setup` decides what
 * to print, what to write, and what to leave alone.
 */
import { readFileSync } from 'node:fs'
import { SKILL_DIRS } from '../plugin/lib/skills.js'

/** Frontmatter key that lets us find an existing block on a re-run. */
export const MARKER = 'minicpm-cook'

/**
 * The instruction block appended to AGENTS.md / CLAUDE.md / GEMINI.md / rules.
 *
 * Kept short on purpose: the MCP tool descriptions already carry the detail, and
 * a long block that repeats them costs context on every turn.
 */
export function instructionBlock() {
  return `<!-- ${MARKER}:start -->
## MiniCPM cook

An MCP server named \`minicpm\` is configured for this project. Use it whenever a task
touches OpenBMB's MiniCPM models — choosing one, fine-tuning, validating a dataset,
serving, or publishing.

| Tool | Use it for |
| --- | --- |
| \`minicpm_catalog\` | Which models exist, licences, context, backends |
| \`minicpm_plan\` | Framework + method for your GPUs, in order, with a VRAM estimate |
| \`minicpm_recipe\` | A runnable TRL / LLaMA-Factory / ms-swift config |
| \`minicpm_check_dataset\` | Whether a JSONL will waste GPU hours |
| \`minicpm_doctor\` | This host's Python, packages, VRAM and disk |
| \`minicpm_serve\` | Launch command, memory estimate, smoke test |
| \`minicpm_publish\` | Model card, NOTICE, licence gate, upload commands |

Rules that matter:

- Do not state a MiniCPM fact from memory; call \`minicpm_catalog\` and cite the entry.
  The catalog moves with upstream, and five entries are marked \`unverified\`.
- VRAM and token counts from these tools are estimates, not measurements.
- Publishing is gated on a verified licence. If \`minicpm_publish\` blocks, do not work
  around it.
- The tools are read-only. They generate commands and configs; you run them.

If the MCP server is unavailable, the same capabilities are on the CLI:
\`minicpm-cook list\` and \`minicpm-cook call <tool> '<json>'\`.
<!-- ${MARKER}:end -->`
}

/** Four skills, read from disk, in the order they should appear. */
export function loadSkillSources(skillsRoot) {
  return SKILL_DIRS.map((directory) => ({
    name: directory,
    directory,
    source: readFileSync(new URL(`${directory}/SKILL.md`, skillsRoot), 'utf8'),
  }))
}

/** How a client should launch the stdio server. */
export function serverEntry({ command, serverPath }) {
  if (typeof command === 'string' && command.trim() !== '') {
    const [binary, ...args] = command.trim().split(/\s+/u)
    return { command: binary, args }
  }
  return { command: 'node', args: [serverPath] }
}

/** The `mcpServers` JSON every JSON-based client understands. */
export function mcpJson(ctx) {
  return {
    mcpServers: {
      minicpm: serverEntry(ctx),
    },
  }
}

/** TOML equivalent for Codex CLI. */
export function codexToml(ctx) {
  const entry = serverEntry(ctx)
  const args = entry.args.map((arg) => `"${arg.replace(/\\/gu, '\\\\').replace(/"/gu, '\\"')}"`).join(', ')
  return `[mcp_servers.minicpm]
command = "${entry.command}"
args = [${args}]
`
}

/**
 * The harness table.
 *
 * `files` may depend on the runtime context (server path, skills), so each entry
 * is a function rather than a static list.
 */
export const HARNESSES = [
  {
    id: 'claude',
    name: 'Claude Code',
    summary: 'Project `.mcp.json`, skills under `.claude/skills/`, plus a CLAUDE.md block.',
    files: (ctx) => [
      { path: '.mcp.json', scope: 'project', kind: 'json', content: mcpJson(ctx) },
      ...ctx.skills.map((skill) => ({
        path: `.claude/skills/${skill.directory}/SKILL.md`,
        scope: 'project',
        kind: 'text',
        content: skill.source,
      })),
      { path: 'CLAUDE.md', scope: 'project', kind: 'markdown', content: instructionBlock() },
    ],
    notes: [
      'Skills are Claude Code\'s native format already: frontmatter `name` + `description`, markdown body.',
      'For a user-wide install, run setup with `--dir ~` and the same target.',
    ],
  },
  {
    id: 'codex',
    name: 'Codex CLI',
    summary: '`[mcp_servers.minicpm]` in `~/.codex/config.toml`, plus an AGENTS.md block.',
    files: (ctx) => [
      { path: '.codex/config.toml', scope: 'user', kind: 'toml', content: codexToml(ctx) },
      { path: 'AGENTS.md', scope: 'project', kind: 'markdown', content: instructionBlock() },
    ],
    notes: [
      'Codex reads `~/.codex/config.toml`; the project copy printed here is for review or `--dir ~`.',
      'Skills are not a Codex concept — the AGENTS.md block plus the tool descriptions carry it.',
    ],
  },
  {
    id: 'cursor',
    name: 'Cursor',
    summary: '`.cursor/mcp.json` plus a project rule in `.cursor/rules/`.',
    files: (ctx) => [
      { path: '.cursor/mcp.json', scope: 'project', kind: 'json', content: mcpJson(ctx) },
      {
        path: '.cursor/rules/minicpm-cook.mdc',
        scope: 'project',
        kind: 'text',
        content: `---
description: Use the minicpm MCP tools for any OpenBMB MiniCPM task
globs:
alwaysApply: false
---

${instructionBlock()}
`,
      },
    ],
    notes: [
      'Cursor also accepts `mcpServers` in `~/.cursor/mcp.json` for a user-wide install.',
    ],
  },
  {
    id: 'gemini',
    name: 'Gemini CLI',
    summary: '`mcpServers` in `~/.gemini/settings.json`, plus a GEMINI.md block.',
    files: (ctx) => [
      { path: '.gemini/settings.json', scope: 'user', kind: 'json', content: mcpJson(ctx) },
      { path: 'GEMINI.md', scope: 'project', kind: 'markdown', content: instructionBlock() },
    ],
    notes: [
      'Gemini CLI reads `~/.gemini/settings.json`; the printed file is the exact merge for it.',
    ],
  },
  {
    id: 'generic',
    name: 'Any MCP client',
    summary: 'A portable `mcpServers` snippet and the per-client config paths.',
    files: (ctx) => [
      { path: 'mcp.json', scope: 'project', kind: 'json', content: mcpJson(ctx) },
    ],
    notes: [
      'Windsurf: ~/.codeium/windsurf/mcp_config.json',
      'Cline: MCP Servers → Configure → cline_mcp_settings.json',
      'Zed: settings.json → `context_servers`',
      'Continue: ~/.continue/config.json → `mcpServers`',
      'Claude Desktop: claude_desktop_config.json → `mcpServers`',
    ],
  },
]

/** Look up one harness by id or name. */
export function findHarness(id) {
  const key = String(id).trim().toLowerCase()
  return HARNESSES.find((harness) => harness.id === key || harness.name.toLowerCase() === key)
}

/** Every harness id, for usage text. */
export function harnessIds() {
  return HARNESSES.map((harness) => harness.id)
}
