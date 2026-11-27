/**
 * A minimal shell adapter for hosts that do not provide one.
 *
 * The DSH bundle receives a shell service from the harness (`ctx.get('shell')`).
 * A CLI process or an MCP server has no such service, so this module implements
 * the same three-call shape the doctor tool already uses:
 *
 *     const spec = shell.resolve({ command, workdir, timeoutMs, signal })
 *     const execution = await shell.execute(spec)
 *     const result = await execution.result()
 *
 * That keeps `minicpm_doctor` unchanged across every harness: only the adapter
 * that injects the shell differs.
 *
 * Scope is deliberately small — one command, bounded output, a timeout, and an
 * abort signal. No environment injection, no piping between calls, no retries.
 */
import { spawn } from 'node:child_process'

const DEFAULT_TIMEOUT_MS = 20_000
const DEFAULT_MAX_BYTES = 256 * 1024

/**
 * Build a shell adapter that runs commands through the platform's own shell.
 *
 * @param options.platform override for tests.
 * @param options.env environment for the child process.
 * @returns { resolve, execute } adapter.
 */
export function createNodeShell({ platform = process.platform, env = process.env } = {}) {
  return {
    resolve(spec) {
      if (spec === null || typeof spec !== 'object') {
        throw new TypeError('shell.resolve expects a spec object')
      }
      if (typeof spec.command !== 'string' || spec.command.trim() === '') {
        throw new TypeError('shell.resolve needs a non-empty command')
      }
      return {
        command: spec.command,
        workdir: spec.workdir ?? process.cwd(),
        timeoutMs: clamp(spec.timeoutMs ?? DEFAULT_TIMEOUT_MS, 1000, 600_000),
        stdoutMaxBytes: spec.stdoutMaxBytes ?? DEFAULT_MAX_BYTES,
        stderrMaxBytes: spec.stderrMaxBytes ?? DEFAULT_MAX_BYTES,
        signal: spec.signal,
        platform,
        env,
      }
    },

    execute(spec) {
      const result = run(spec)
      return { result: () => result }
    },
  }
}

/** Run one command and resolve with a normalised result. */
function run(spec) {
  return new Promise((resolvePromise) => {
    const argv = spec.platform === 'win32'
      ? ['cmd.exe', ['/d', '/s', '/c', spec.command]]
      : ['/bin/sh', ['-c', spec.command]]

    const startedAt = Date.now()
    let child
    try {
      child = spawn(argv[0], argv[1], {
        cwd: spec.workdir,
        env: spec.env,
        stdio: ['ignore', 'pipe', 'pipe'],
        windowsHide: true,
        // Own process group on POSIX, so a timeout can kill the whole tree. A
        // bare `/bin/sh -c 'sleep 5'` leaves `sleep` holding the pipes, and the
        // caller would wait the full 5 s even though the shell was killed.
        detached: spec.platform !== 'win32',
      })
    } catch (error) {
      resolvePromise(failure(error, spec, startedAt))
      return
    }

    const stdout = collector(spec.stdoutMaxBytes)
    const stderr = collector(spec.stderrMaxBytes)
    let timedOut = false
    let aborted = false

    const timer = setTimeout(() => {
      timedOut = true
      killTree(child, spec.platform)
    }, spec.timeoutMs)
    timer.unref?.()

    const onAbort = () => {
      aborted = true
      killTree(child, spec.platform)
    }
    if (spec.signal !== undefined && spec.signal !== null) {
      if (spec.signal.aborted) onAbort()
      else spec.signal.addEventListener('abort', onAbort, { once: true })
    }

    child.stdout?.on('data', (chunk) => stdout.push(chunk))
    child.stderr?.on('data', (chunk) => stderr.push(chunk))

    child.on('error', (error) => {
      clearTimeout(timer)
      spec.signal?.removeEventListener?.('abort', onAbort)
      resolvePromise(failure(error, spec, startedAt, stdout, stderr))
    })

    child.on('close', (exitCode, signal) => {
      clearTimeout(timer)
      spec.signal?.removeEventListener?.('abort', onAbort)
      resolvePromise({
        exitCode,
        signal,
        timedOut,
        aborted,
        timeoutMs: spec.timeoutMs,
        durationMs: Date.now() - startedAt,
        stdout: stdout.value(),
        stderr: stderr.value(),
      })
    })
  })
}

/** Accumulate up to `max` bytes, then keep counting so truncation is visible. */
function collector(max) {
  const chunks = []
  let size = 0
  let dropped = 0
  return {
    push(chunk) {
      const length = chunk.length
      if (size >= max) {
        dropped += length
        return
      }
      const room = max - size
      chunks.push(room >= length ? chunk : chunk.subarray(0, room))
      size += Math.min(room, length)
      dropped += Math.max(0, length - room)
    },
    value() {
      return {
        text: Buffer.concat(chunks).toString('utf8'),
        truncated: dropped > 0,
        droppedBytes: dropped,
      }
    },
  }
}

/** Kill the child and everything it spawned. */
function killTree(child, platform) {
  if (child.pid === undefined) {
    child.kill('SIGKILL')
    return
  }
  if (platform === 'win32') {
    // Node's own kill only reaches the first process; taskkill walks the tree.
    spawn('taskkill', ['/pid', String(child.pid), '/f', '/t'], { stdio: 'ignore', windowsHide: true })
    return
  }
  try {
    process.kill(-child.pid, 'SIGKILL')
  } catch {
    child.kill('SIGKILL')
  }
}

function failure(error, spec, startedAt, stdout, stderr) {
  return {
    exitCode: null,
    signal: null,
    timedOut: false,
    aborted: false,
    timeoutMs: spec.timeoutMs,
    durationMs: Date.now() - startedAt,
    stdout: stdout?.value() ?? { text: '', truncated: false, droppedBytes: 0 },
    stderr: { text: String(error?.message ?? error), truncated: false, droppedBytes: 0 },
  }
}

function clamp(value, min, max) {
  const number = Number(value)
  if (!Number.isFinite(number)) return min
  return Math.min(Math.max(Math.trunc(number), min), max)
}
