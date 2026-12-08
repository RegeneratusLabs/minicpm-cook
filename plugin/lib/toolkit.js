/**
 * Shared helpers for tool definitions.
 *
 * Deliberately minimal: this bundle registers raw tool objects rather than
 * importing the harness's tool helpers, so it keeps working across harness
 * versions without an npm dependency on `@deepseek-ai/*`.
 */

/** One plain-text content block. */
export function text(value) {
  return [{ type: 'text', text: String(value) }]
}

/**
 * Render a bounded, human-readable summary.
 *
 * Long generated files are returned in the canonical value and summarised here,
 * so a model sees the shape of the result without a 400-line dump on every call.
 */
export function renderSummary(title, lines, footer) {
  const body = lines.filter((line) => line !== undefined && line !== null).join('\n')
  return text([title, body, footer].filter(Boolean).join('\n'))
}

/** A tool failure that reads as guidance rather than a stack trace. */
export function failure(message, hint) {
  const error = new Error(hint === undefined ? message : `${message}\n${hint}`)
  error.name = 'MinicpmCookError'
  return error
}

/** JSON Schema fragment: a string with a description. */
export function str(description, extra = {}) {
  return { type: 'string', description, ...extra }
}

/** JSON Schema fragment: an integer with a description. */
export function int(description, extra = {}) {
  return { type: 'integer', description, ...extra }
}

/** JSON Schema fragment: a number with a description. */
export function num(description, extra = {}) {
  return { type: 'number', description, ...extra }
}

/** JSON Schema fragment: a boolean with a description. */
export function bool(description, extra = {}) {
  return { type: 'boolean', description, ...extra }
}

/** JSON Schema fragment: an enumeration with a description. */
export function pick(description, values, extra = {}) {
  return { type: 'string', description, enum: values, ...extra }
}

/** A permissive output schema: the tool declares its real fields and allows more. */
export function outputSchema(properties, required = []) {
  return { type: 'object', properties, required, additionalProperties: true }
}

/** Standard bounds on string list lines. */
export function bulletList(items, marker = '-') {
  return items.filter(Boolean).map((item) => `${marker} ${item}`)
}

/** Truncate a long string for a summary without hiding that it happened. */
export function clip(value, max = 1200) {
  const text = String(value)
  return text.length <= max ? text : `${text.slice(0, max)}\n… [${text.length - max} more characters in the full result]`
}

/**
 * Make a tool value lossless JSON.
 *
 * The harness rejects a result that is not lossless JSON — `undefined` is not a
 * JSON value, so a declared-but-absent optional field becomes an
 * `INVALID_TOOL_OUTPUT` failure rather than a missing key. Dropping those keys
 * here keeps the canonical value honest: absent means absent, not "present and
 * undefined". Non-finite numbers are treated the same way, because JSON has no
 * representation for them either.
 *
 * @param value any tool result.
 * @returns the same data with undefined-valued keys removed, recursively.
 */
export function lossless(value) {
  if (value === null) return null
  const type = typeof value
  if (type === 'string' || type === 'boolean') return value
  if (type === 'number') {
    // JSON has no -0 or non-finite numbers. The harness rejects -0 outright and
    // has no representation for NaN/Infinity, so normalise both here.
    if (Object.is(value, -0)) return 0
    return Number.isFinite(value) ? value : null
  }
  if (type === 'object') {
    // Mirror JSON.stringify for objects that define their own JSON form: without
    // this a Date would flatten to {} instead of its ISO string.
    if (typeof value.toJSON === 'function') return lossless(value.toJSON())
    if (Array.isArray(value)) {
      // Keep positions: a dropped array slot would change indices a caller reads.
      return value.map((item) => (item === undefined ? null : lossless(item)))
    }
    const out = {}
    for (const [key, item] of Object.entries(value)) {
      if (item === undefined) continue
      out[key] = lossless(item)
    }
    return out
  }
  return null
}

/** Fence language for a generated file, so the body renders as code. */
function languageFor(path) {
  const lower = String(path).toLowerCase()
  if (lower.endsWith('.py')) return 'python'
  if (lower.endsWith('.json')) return 'json'
  if (lower.endsWith('.yaml') || lower.endsWith('.yml')) return 'yaml'
  if (lower.endsWith('.sh')) return 'bash'
  if (lower.endsWith('.md')) return 'markdown'
  if (lower.endsWith('.toml')) return 'toml'
  return ''
}

/**
 * Render generated file bodies into the model-visible summary.
 *
 * The canonical value carries the files, but a host only shows the model what
 * `render()` returns — so listing file names alone meant the agent could not
 * save the config it had just asked for. Bodies are included under an explicit
 * budget: a truncated body is marked, and the full text stays in the tool value.
 *
 * @param files [{ path, content }].
 * @param options.maxTotal total characters across all bodies.
 * @param options.maxFile characters per body.
 * @returns lines to append to a summary.
 */
export function fileBlocks(files, { maxTotal = 14000, maxFile = 6000 } = {}) {
  const list = Array.isArray(files) ? files : []
  const lines = []
  let remaining = maxTotal
  for (let index = 0; index < list.length; index += 1) {
    const file = list[index]
    if (remaining <= 0) {
      lines.push('', `… ${list.length - index} more file(s) omitted to keep the reply small; the full set is in the tool value.`)
      break
    }
    const content = String(file.content ?? '')
    const budget = Math.min(maxFile, remaining)
    const shown = content.length <= budget
      ? content
      : `${content.slice(0, budget)}\n… [${content.length - budget} more characters — the full content is in the tool value]`
    // The fence must be longer than the longest backtick run inside the body,
    // or the block closes early and the rest renders as prose.
    const longestRun = Math.max(0, ...(content.match(/`+/gu) ?? []).map((run) => run.length))
    const fence = '`'.repeat(Math.max(3, longestRun + 1))
    lines.push('', `--- ${file.path} ---`, `${fence}${languageFor(file.path)}`, shown, fence)
    remaining -= Math.min(content.length, budget)
  }
  return lines
}

/**
 * Make a renderer total.
 *
 * The harness calls `render` on a live card and on a replayed one; a renderer
 * that throws blanks the display and loses the result for the user. A guard that
 * returns an empty block degrades to "nothing to draw" instead.
 */
export function guardRender(render) {
  return (args, value) => {
    try {
      const blocks = render(args ?? {}, value ?? {})
      if (Array.isArray(blocks) && blocks.length > 0) return blocks
    } catch {
      // fall through to the empty block
    }
    return text('')
  }
}
