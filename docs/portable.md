# Using MiniCPM cook from any harness

The catalog and the seven tools were built for DeepSeek Harness, but nothing in
them depends on it. This document explains the three surfaces, what each harness
gets, and how to register the tool set in one step.

---

## Three surfaces, one implementation

| Surface | Entry point | Who talks to it |
| --- | --- | --- |
| **MCP server** | `mcp/server.mjs` | Claude Code, Codex CLI, Cursor, Gemini CLI, Windsurf, Cline, Zed, Continue, Claude Desktop |
| **CLI** | `bin/minicpm-cook.mjs` | Any agent with a shell tool, scripts, CI, humans |
| **DSH bundle** | `plugin/` | DeepSeek Harness: native tool + skill registration |

All three call the same functions, so there is no second copy of the logic. The
catalog is the one deliberate exception: the bundle needs a copy beside itself,
so `data/models.json` is copied to `plugin/data/models.json` and the build fails
if the two differ.

```
data/models.json  ──►  plugin/lib/  (catalog · plan · recipe · validate · serve · publish)
                            │
                            │  createToolkit({ catalog, readText, fileExists, getShell })
                            │  ← the only seam: three host services
                            ▼
        ┌───────────────────┼────────────────────┐
   plugin/index.js     bin/minicpm-cook.mjs   mcp/server.mjs
   DSH ctx services    Node fs + Node shell   Node fs + Node shell
```

Each host supplies exactly three things:

- a **catalog** — bundled by default, injectable for tests;
- **file access** (`readText`, `fileExists`) — DSH's file service or Node's `fs`;
- a **shell** (`getShell()`) — DSH's shell service, a local Node adapter, or
  `null` to report "cannot probe" instead of spawning anything.

The shell is created lazily: a session that never calls `minicpm_doctor` never
spawns a process.

---

## One command per harness

```bash
# See what would be written, for every harness — writes nothing.
node bin/minicpm-cook.mjs setup

# Claude Code: .mcp.json, .claude/skills/*, CLAUDE.md
node bin/minicpm-cook.mjs setup --target claude --write

# Cursor: .cursor/mcp.json, .cursor/rules/minicpm-cook.mdc
node bin/minicpm-cook.mjs setup --target cursor --write
```

`setup` is a dry run unless you pass `--write`. Existing JSON configs are
**merged**, TOML and markdown files are **appended to or replaced in place**, and
a second run is a no-op. Files that belong to another tool's user-level config are
printed rather than written unless you pass `--dir`.

### Claude Code

```bash
node bin/minicpm-cook.mjs setup --target claude --write
```

Writes:

- `.mcp.json` — registers the `minicpm` server;
- `.claude/skills/<name>/SKILL.md` — the four skills. Claude Code's skill format
  is the same frontmatter-plus-markdown the bundle already used, so these are
  verbatim copies;
- `CLAUDE.md` — a short instruction block between `<!-- minicpm-cook:start -->`
  markers.

For a user-wide install, run the same command with `--dir ~`.

### Codex CLI

```bash
node bin/minicpm-cook.mjs setup --target codex --write --dir ~
```

Adds to `~/.codex/config.toml`:

```toml
[mcp_servers.minicpm]
command = "node"
args = ["/absolute/path/to/MiniCPM-cook/mcp/server.mjs"]
```

and an `AGENTS.md` block in the current project.

### Cursor

```bash
node bin/minicpm-cook.mjs setup --target cursor --write
```

Writes `.cursor/mcp.json` and `.cursor/rules/minicpm-cook.mdc`. The rule is not
`alwaysApply`: it describes when to reach for the tools, not a global style rule.

### Gemini CLI

```bash
node bin/minicpm-cook.mjs setup --target gemini --write --dir ~
```

Adds `mcpServers.minicpm` to `~/.gemini/settings.json` and a `GEMINI.md` block.

### Anything else that speaks MCP

```bash
node bin/minicpm-cook.mjs setup --target generic
```

Prints the portable `mcpServers` snippet. Point your client at it:

| Client | Config file |
| --- | --- |
| Windsurf | `~/.codeium/windsurf/mcp_config.json` |
| Cline | MCP Servers → Configure → `cline_mcp_settings.json` |
| Zed | `settings.json` → `context_servers` |
| Continue | `~/.continue/config.json` → `mcpServers` |
| Claude Desktop | `claude_desktop_config.json` → `mcpServers` |

The launch command is always the same shape:

```json
{
  "mcpServers": {
    "minicpm": {
      "command": "node",
      "args": ["/absolute/path/to/MiniCPM-cook/mcp/server.mjs"]
    }
  }
}
```

---

## The CLI

Everything the MCP server exposes is also a command, which is the fallback for a
harness that can run bash but not MCP.

```bash
minicpm-cook list                                   # the seven tools
minicpm-cook list --json                            # full JSON Schemas
minicpm-cook call minicpm_catalog '{"family":"minicpm-v"}'
minicpm-cook call minicpm_catalog '{"datasets":true,"sftReady":true}'   # what to train on
minicpm-cook call minicpm_plan --arg modelId=minicpm5-2b --arg vramGb=24
minicpm-cook call minicpm_check_dataset --arg path=./train.jsonl --json
minicpm-cook skills                                 # the four skills
minicpm-cook skills minicpm-finetune                # one skill body
minicpm-cook setup --target claude --write          # register a harness
minicpm-cook mcp                                    # run the MCP server
```

- Without `--json` a tool prints its rendered summary, the same text an MCP client
  sees as content blocks.
- Arguments can be positional JSON, repeated `--arg key=value` (scalars are parsed
  as JSON where possible), or `-` to read JSON from stdin.
- Exit codes: `0` success, `1` tool failure, `2` usage error.

---

## The MCP surface

- **Tools**: the same seven, with `inputSchema` (renamed from DSH's `parameters`;
  the JSON Schema itself is identical). Every tool is annotated
  `readOnlyHint: true`, `idempotentHint: true`, `openWorldHint: false`.
- **Structured results**: `content` carries the rendered summary and
  `structuredContent` carries the canonical value, so a client can show text and a
  program can read fields.
- **Prompts**: the four skills are exposed as MCP prompts, so
  `minicpm-family` / `minicpm-finetune` / `minicpm-serve` / `minicpm-publish`
  appear as reusable prompts in clients that support them.
- **Protocol**: `2025-06-18` by default; `2025-03-26` and `2024-11-05` are
  accepted when a client asks for them.
- **Transport**: stdio, newline-delimited JSON-RPC, no dependencies. There is no
  `@modelcontextprotocol/sdk` install step, which keeps
  `git clone && node mcp/server.mjs` working offline.

---

## What each harness gets

| | Tools | Skills | Instruction block |
| --- | --- | --- | --- |
| DSH | native registration | native registration | — |
| Claude Code | MCP | `.claude/skills/` | `CLAUDE.md` |
| Codex CLI | MCP | via instruction block | `AGENTS.md` |
| Cursor | MCP | via rule | `.cursor/rules/*.mdc` |
| Gemini CLI | MCP | via instruction block | `GEMINI.md` |
| Other MCP clients | MCP | via tools | — |
| Bash-only agents | CLI | `minicpm-cook skills <name>` | — |

---

## Packaging

The repository is a working tree, not a published package, so every command above
uses an absolute path to `mcp/server.mjs`. To install it as a command instead:

```bash
npm link            # gives you `minicpm-cook` and `minicpm-cook-mcp` on PATH
npm pack            # produces the publishable tarball (files list in package.json)
```

`npm link` also lets `setup --command "minicpm-cook-mcp"` write client configs
that do not depend on the checkout path.

The published package name is `minicpm-cook`; `private: true` stays on until a
release is intended. Once published, `npx -y minicpm-cook-mcp` becomes a valid
`command` for any client.

---

## Verifying

```bash
npm test                # 95 tests: tools, CLI, MCP protocol, shell adapter, setup, host contract
npm run validate        # catalog schema and referential integrity
npm run render          # regenerate docs/models.md
```

The MCP and CLI tests run the real entry points as child processes, so they cover
the wire format a harness actually sees — not just the internal functions.
