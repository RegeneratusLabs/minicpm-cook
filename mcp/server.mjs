#!/usr/bin/env node
/**
 * MiniCPM cook as an MCP server (stdio, newline-delimited JSON-RPC).
 *
 * This is the portability layer. Every coding harness that speaks MCP — Claude
 * Code, Codex CLI, Cursor, Gemini CLI, Windsurf, Cline, Zed, Continue — can run
 * this file and get the same seven tools and four skills. No dependency on
 * `@modelcontextprotocol/sdk`: the wire format is small enough to implement
 * directly, which keeps `git clone && node mcp/server.mjs` working with no
 * install step and no network.
 *
 * Protocol: 2025-06-18, with 2025-03-26 and 2024-11-05 accepted on request.
 */
import { readFileSync } from 'node:fs'
import { createInterface } from 'node:readline'
import { pathToFileURL } from 'node:url'

import { createToolkit, neutralTool } from '../plugin/lib/instance.js'

const SERVER_NAME = 'minicpm-cook'
const SERVER_VERSION = JSON.parse(readFileSync(new URL('../package.json', import.meta.url), 'utf8')).version
const PROTOCOL_VERSIONS = ['2025-06-18', '2025-03-26', '2024-11-05']
const DEFAULT_PROTOCOL = PROTOCOL_VERSIONS[0]

const INSTRUCTIONS = `MiniCPM cook answers questions about OpenBMB's MiniCPM family from a
bundled, sourced catalog. Call minicpm_catalog before answering questions about which
models exist, then minicpm_plan for fine-tuning, minicpm_recipe for a config,
minicpm_check_dataset before spending GPU time, minicpm_doctor for this host's
versions and VRAM, minicpm_serve for a launch command, and minicpm_publish before
distributing a fine-tune. Every tool is read-only. Memory figures are estimates.`

/**
 * Start the stdio server.
 *
 * @param options.stdin / options.stdout injected for tests.
 */
export async function startServer({ stdin = process.stdin, stdout = process.stdout } = {}) {
  let toolkit
  const getToolkit = () => {
    toolkit ??= createToolkit()
    return toolkit
  }

  let initialised = false

  const send = (message) => {
    stdout.write(`${JSON.stringify(message)}\n`)
  }

  const reply = (id, result) => send({ jsonrpc: '2.0', id, result })
  const fail = (id, code, message, data) => send({
    jsonrpc: '2.0',
    id,
    error: { code, message, ...(data === undefined ? {} : { data }) },
  })

  const handle = async (request) => {
    const { id, method, params = {} } = request
    const isNotification = id === undefined || id === null

    try {
      switch (method) {
        case 'initialize': {
          initialised = true
          const requested = params.protocolVersion
          const protocolVersion = PROTOCOL_VERSIONS.includes(requested) ? requested : DEFAULT_PROTOCOL
          reply(id, {
            protocolVersion,
            capabilities: { tools: {}, prompts: {} },
            serverInfo: { name: SERVER_NAME, version: SERVER_VERSION },
            instructions: INSTRUCTIONS,
          })
          return
        }

        case 'notifications/initialized':
        case 'notifications/cancelled':
          return

        case 'ping':
          if (isNotification) return
          reply(id, {})
          return

        case 'tools/list': {
          // Some clients list before initialising; answering is harmless.
          void initialised
          const tools = getToolkit().tools.map(neutralTool).map((tool) => ({
            name: tool.name,
            title: tool.title,
            description: tool.description,
            inputSchema: tool.inputSchema,
            annotations: tool.annotations,
          }))
          reply(id, { tools })
          return
        }

        case 'tools/call': {
          const name = params.name
          if (typeof name !== 'string' || name === '') {
            fail(id, -32602, 'tools/call requires params.name')
            return
          }
          const tool = getToolkit().tool(name)
          if (tool === undefined) {
            fail(id, -32602, `unknown tool "${name}"`, { available: getToolkit().tools.map((entry) => entry.name) })
            return
          }
          const args = params.arguments ?? {}
          if (typeof args !== 'object' || Array.isArray(args) || args === null) {
            fail(id, -32602, 'tools/call params.arguments must be an object')
            return
          }

          try {
            const value = await tool.execute(args, { signal: undefined })
            reply(id, {
              content: contentFor(tool, args, value),
              structuredContent: value,
              isError: false,
            })
          } catch (error) {
            reply(id, {
              content: [{ type: 'text', text: errorText(error) }],
              isError: true,
            })
          }
          return
        }

        case 'prompts/list': {
          const prompts = getToolkit().skills.map((skill) => ({
            name: skill.name,
            description: skill.description,
            arguments: [],
          }))
          reply(id, { prompts })
          return
        }

        case 'prompts/get': {
          const name = params.name
          const skill = getToolkit().skill(name)
          if (skill === undefined) {
            fail(id, -32602, `unknown prompt "${name}"`, {
              available: getToolkit().skills.map((entry) => entry.name),
            })
            return
          }
          reply(id, {
            description: skill.description,
            messages: [{ role: 'user', content: { type: 'text', text: skill.content } }],
          })
          return
        }

        case 'resources/list':
          reply(id, { resources: [] })
          return

        case 'resources/templates/list':
          reply(id, { resourceTemplates: [] })
          return

        case 'logging/setLevel':
          if (!isNotification) reply(id, {})
          return

        default:
          if (isNotification) return
          fail(id, -32601, `method not found: ${method}`)
      }
    } catch (error) {
      if (isNotification) {
        log(`notification ${method} failed: ${errorText(error)}`)
        return
      }
      fail(id, -32603, errorText(error))
    }
  }

  const lines = createInterface({ input: stdin, crlfDelay: Infinity })

  lines.on('line', (line) => {
    const trimmed = line.trim()
    if (trimmed === '') return

    let request
    try {
      request = JSON.parse(trimmed)
    } catch {
      fail(null, -32700, 'parse error')
      return
    }

    if (Array.isArray(request)) {
      // Batches were removed in 2025-06-18; refuse rather than half-answer.
      fail(null, -32600, 'batch requests are not supported')
      return
    }
    if (request === null || typeof request !== 'object') {
      fail(null, -32600, 'invalid request')
      return
    }

    void handle(request)
  })

  await new Promise((resolve) => {
    lines.on('close', resolve)
    if (stdin === process.stdin) {
      stdin.on('end', resolve)
      stdin.resume?.()
    }
  })

  return 0
}

/** Render a tool value into MCP content blocks, falling back to JSON text. */
function contentFor(tool, args, value) {
  const render = tool.output?.render
  if (typeof render === 'function') {
    try {
      const blocks = render(args, value)
      if (Array.isArray(blocks) && blocks.length > 0) return blocks
    } catch {
      // fall through: a broken renderer must not cost the caller the result
    }
  }
  return [{ type: 'text', text: JSON.stringify(value, null, 2) }]
}

/** One readable line for a failure, without a stack trace. */
export function errorText(error) {
  if (error === null || error === undefined) return 'unknown error'
  const message = error.message ?? String(error)
  return typeof error.name === 'string' && error.name !== 'Error' ? `${error.name}: ${message}` : message
}

function log(message) {
  if (process.env.MINICPM_COOK_DEBUG) process.stderr.write(`[minicpm-cook] ${message}\n`)
}

/** Run the server when this file is the entry point. */
const invokedDirectly = process.argv[1] !== undefined
  && import.meta.url === pathToFileURL(process.argv[1]).href

if (invokedDirectly) {
  startServer()
    .then((code) => {
      process.exitCode = code ?? 0
    })
    .catch((error) => {
      process.stderr.write(`${errorText(error)}\n`)
      process.exitCode = 1
    })
}
