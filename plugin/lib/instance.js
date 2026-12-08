/**
 * One toolkit, many hosts.
 *
 * Every tool in this package was already a pure function of its arguments plus
 * the bundled catalog. The only things that differed between hosts were where
 * the file service, the shell, and the catalog come from. This module collects
 * those three decisions in one place so three hosts can share the same tools:
 *
 *   - the DSH bundle (`index.js`), which injects the harness services;
 *   - the CLI (`bin/minicpm-cook.mjs`), which uses Node's fs and a local shell;
 *   - the MCP server (`mcp/server.mjs`), same defaults, different transport.
 *
 * The tool objects stay in their DSH shape (`parameters`, `output.render`)
 * because that is what already exists and is tested. `neutralTool()` is the
 * projection an MCP or CLI host needs: `inputSchema` instead of `parameters`,
 * and a renderer that happens to return MCP content blocks already.
 */
import { statSync } from 'node:fs'
import { readFile } from 'node:fs/promises'
import { resolve } from 'node:path'

import { loadCatalog } from './catalog.js'
import { loadDatasets } from './datasets.js'
import { loadSkills } from './skills.js'
import { createNodeShell } from './shell.js'
import { lossless } from './toolkit.js'
import { createCatalogTool } from './tools/catalog.js'
import { createPlanTool } from './tools/plan.js'
import { createRecipeTool } from './tools/recipe.js'
import { createCheckDatasetTool } from './tools/check-dataset.js'
import { createDoctorTool } from './tools/doctor.js'
import { createServeTool } from './tools/serve.js'
import { createPublishTool } from './tools/publish.js'

/** Where the bundled skills live, resolved from this module. */
export const SKILLS_URL = new URL('../skills/', import.meta.url)

/**
 * Build the seven tools and load the four skills for a host.
 *
 * Every dependency is optional. With no arguments you get the CLI/MCP
 * behaviour: bundled catalog, Node fs, and a local shell. A host that already
 * has services of its own (DSH) passes them in.
 *
 * @param options.catalog pre-loaded catalog, for tests and reuse.
 * @param options.getShell returns a shell adapter, or null to report "no shell"
 *        instead of probing. Defaults to a lazily created Node shell.
 * @param options.readText async (path) => string.
 * @param options.fileExists (path) => boolean.
 * @param options.cwd directory relative paths resolve against.
 * @returns { catalog, tools, tool(name), skills, skill(name) }.
 */
export function createToolkit({ catalog, datasets, getShell, readText, fileExists, cwd = process.cwd() } = {}) {
  const loaded = catalog ?? loadCatalog()
  const loadedDatasets = datasets ?? loadDatasets()
  const read = readText ?? ((path) => readFile(resolve(cwd, path), 'utf8'))
  const exists = fileExists ?? ((path) => {
    try {
      return statSync(resolve(cwd, path)).isFile()
    } catch {
      return false
    }
  })

  // Lazy so a host that never calls the doctor tool never spawns a shell, and
  // so a host can opt out entirely by passing a getShell that returns null.
  let shell
  const shellFor = getShell ?? (() => {
    if (shell === undefined) shell = createNodeShell()
    return shell
  })

  const tools = [
    createCatalogTool({ catalog: loaded, datasets: loadedDatasets }),
    createPlanTool({ catalog: loaded, datasets: loadedDatasets }),
    createRecipeTool({ catalog: loaded, datasets: loadedDatasets }),
    createCheckDatasetTool({ catalog: loaded, datasets: loadedDatasets, readText: read, fileExists: exists }),
    createDoctorTool({ catalog: loaded, getShell: shellFor }),
    createServeTool({ catalog: loaded }),
    createPublishTool({ catalog: loaded }),
  ].map(withLosslessValue)

  const skills = loadSkills(SKILLS_URL)

  return {
    catalog: loaded,
    datasets: loadedDatasets,
    tools,
    tool: (name) => tools.find((candidate) => candidate.name === name),
    skills,
    skill: (name) => skills.find((candidate) => candidate.name === name),
  }
}

/**
 * Wrap a tool so its canonical value is lossless JSON.
 *
 * Applied here rather than in each tool: a host that rejects `undefined` (DSH
 * does) would otherwise fail the call outright, and the CLI and MCP adapters
 * share this assembly so they inherit the same guarantee.
 *
 * @param tool a tool definition.
 * @returns the same tool with a lossless `execute`.
 */
function withLosslessValue(tool) {
  return {
    ...tool,
    async execute(args, context) {
      return lossless(await tool.execute(args, context))
    },
  }
}

/**
 * Project a tool into the shape a non-DSH host wants.
 *
 * `inputSchema` is the MCP name for what DSH calls `parameters`; the JSON Schema
 * itself is identical. `render` is kept because its return value is already a
 * list of `{ type: 'text', text }` blocks, which is exactly MCP's content array.
 */
export function neutralTool(tool) {
  return {
    name: tool.name,
    title: titleFor(tool.name),
    description: tool.description,
    inputSchema: tool.parameters,
    annotations: {
      readOnlyHint: true,
      idempotentHint: true,
      openWorldHint: false,
    },
    execute: tool.execute,
    render: tool.output?.render,
  }
}

/** A short human title, used by MCP clients that show one. */
export function titleFor(name) {
  return name
    .replace(/^minicpm_/u, '')
    .split('_')
    .map((word) => word.charAt(0).toUpperCase() + word.slice(1))
    .join(' ')
}
