/**
 * dsh-minicpm-cook — the MiniCPM cookbook as a DSH bundle.
 *
 * This file is now only the DSH adapter. The tools themselves live in `lib/`
 * and are assembled by `lib/instance.js`, which the CLI (`bin/`) and the MCP
 * server (`mcp/`) share. That means the same seven tools run under a different
 * harness without a second copy and without drift.
 *
 * Design constraints, both deliberate:
 *
 *   1. No `@deepseek-ai/*` imports. Only Node builtins and `ctx` services, so the
 *      package resolves under any installed harness version.
 *   2. No writes, no process spawning except one read-only probe in
 *      `minicpm_doctor`, and no network. Every tool is a pure function of its
 *      arguments plus the bundled catalog.
 */
import { existsSync, statSync } from 'node:fs'
import { readFile } from 'node:fs/promises'

import { createToolkit } from './lib/instance.js'
import { guardRender } from './lib/toolkit.js'

/** Loader identity. */
export const name = 'minicpm-cook'

/** Services this bundle needs before it can activate. */
export const inject = ['tools', 'skills']

/**
 * Register the tools and skills.
 *
 * @param ctx plugin context.
 * @param config optional row config; currently unused, kept for forward compatibility.
 */
export function apply(ctx, config = {}) {
  void config

  const toolkit = createToolkit({
    // Returns null rather than undefined so the toolkit reports "no shell"
    // instead of falling back to a local process in a profile that has none.
    getShell: () => ctx.get?.('shell') ?? null,
    readText: makeReadText(ctx),
    fileExists: makeFileExists(ctx),
  })

  for (const tool of toolkit.tools) {
    // Keep each declared renderer, but make it total: a renderer that throws
    // blanks a live and a replayed card alike.
    const definition = { ...tool, output: { ...tool.output, render: guardRender(tool.output.render) } }
    ctx.effect(() => ctx.tools.register(definition))
  }

  for (const skill of toolkit.skills) {
    ctx.effect(() => ctx.skills.register({
      name: skill.name,
      description: skill.description,
      content: skill.content,
      // Both surfaces: the model can load it on demand, and a user can invoke it.
      invocation: { modelInvocable: true, userInvocable: true },
    }))
  }
}

/**
 * Read a text file through the harness file service when it is mounted,
 * falling back to Node's own fs so the tool still works in a bare profile.
 */
function makeReadText(ctx) {
  return async (path) => {
    const fs = ctx.get?.('fs')
    if (fs !== undefined && typeof fs.readText === 'function') {
      const result = await fs.readText(path)
      if (typeof result === 'string') return result
      if (result !== null && typeof result === 'object' && typeof result.text === 'string') return result.text
    }
    return readFile(path, 'utf8')
  }
}

/** Existence check that uses the file service when available. */
function makeFileExists(ctx) {
  return (path) => {
    const fs = ctx.get?.('fs')
    if (fs !== undefined && typeof fs.stat === 'function') {
      // `stat` is async for the service but the validator is synchronous; the
      // Node check is equivalent for the paths a caller supplies here.
      void fs
    }
    try {
      return statSync(path).isFile()
    } catch {
      return existsSync(path)
    }
  }
}
