# MiniCPM cook

A cookbook for OpenBMB's MiniCPM models, built for AI coding agents.

Ask your agent *"which MiniCPM should I fine-tune for SQL, and will it fit on my
4090?"* and it answers with a plan, a runnable config and the licence terms —
instead of five tabs of documentation.

**At a glance:** 7 tools · 4 skills · 17 models · 6 training-data sources · 98 tests

---

## Why this exists

OpenBMB publishes a lot: a documentation site, a fine-tuning guide per model,
deployment pages for ten inference servers, a data platform, and a separate
cookbook for the vision models. It is good material, organised by model.

Your questions are not organised by model.

- *Which 8B vision model works with vLLM and lets me redistribute what I train?*
- *Will this fit on one 24 GB card, or do I need four?*
- *Is my training file usable, or will it waste six hours?*
- *What has to ship with a fine-tune for the licence to be satisfied?*

This project compiles those answers into one catalog and seven tools your agent
can call.

## Try asking

> Fine-tune MiniCPM5-2B for SQL generation. I have one RTX 4090.

→ Picks LoRA, estimates the VRAM, emits a TRL script with the correct loss masking,
and lists the version floors you need.

> Is this dataset usable?

→ Checks the JSONL for missing assistant turns, broken role order, missing image
paths, and records that silently overflow the context window.

> Serve MiniCPM-V 4.6 on vLLM.

→ Gives you the launch command, the memory estimate for your context length, and a
`curl` to prove it answers.

> Can I publish this fine-tune on Hugging Face?

→ Checks the licence, then generates the model card, the `NOTICE` file and the
upload command — or blocks and tells you what is unverified.

## Install

1. Clone the repository.

   ```bash
   git clone https://github.com/RegeneratusLabs/minicpm-cook.git
   ```

2. In the DeepSeek Harness, open **Plugins → Add plugin** and select the
   `minicpm-cook/plugin` folder.

3. Start a new session and ask something in scope.

From the command line, use the plugin manager's `install_bundle` action with the
absolute path to that folder.

No plugin needed for the reference material: every fact lives in
[`data/models.json`](data/models.json) and [`data/datasets.json`](data/datasets.json),
and the guides in [`docs/`](docs/) stand on their own.

## The seven tools

| Tool | What it does for you |
| --- | --- |
| `minicpm_catalog` | Lists the models and filters by size, modality, licence or backend. `datasets: true` lists training data; `tools: true` lists OpenBMB's data-processing tools |
| `minicpm_plan` | Turns a goal and your GPU into an ordered plan, with a memory estimate |
| `minicpm_recipe` | Writes a runnable TRL, LLaMA-Factory or ms-swift config, with the file contents |
| `minicpm_check_dataset` | Finds the problems that would waste your GPU hours |
| `minicpm_doctor` | Checks your machine against a model's requirements |
| `minicpm_serve` | Produces the launch command and a smoke test |
| `minicpm_publish` | Prepares the model card, attribution files and upload commands |

Four skills load on demand — one each for choosing a model, fine-tuning, serving
and publishing.

## Training data

Models are half the question. [`docs/datasets.md`](docs/datasets.md) covers the
other half: six curated sources from OpenBMB, each with tier, stage, record shape
and licence terms.

Two things it makes clear:

- **Tier is a quality grade, not a stage.** An L3 dataset can be chat-shaped SFT
  data or pre-training text. `sftReady` tells you which.
- **Licence verified is not licence permissive.** Some datasets are Apache-2.0 and
  still forbid re-hosting.

The catalogue is a curated subset, not a mirror: the 46 TB pre-training corpora
are left out on purpose, and the file says so.

## Use it from any harness

One implementation, three adapters — MCP server, CLI, and DSH bundle. Nothing is
duplicated, and `minicpm_doctor` is the only tool that ever spawns a process.

```bash
node bin/minicpm-cook.mjs setup                  # what would be written, for every harness
node bin/minicpm-cook.mjs setup --target claude --write
node bin/minicpm-cook.mjs call minicpm_plan --arg modelId=minicpm5-2b --arg vramGb=24
```

| Harness | How it gets the tools |
| --- | --- |
| Claude Code | `.mcp.json` + `.claude/skills/` + `CLAUDE.md` |
| Codex CLI | `~/.codex/config.toml` + `AGENTS.md` |
| Cursor | `.cursor/mcp.json` + a project rule |
| Gemini CLI | `~/.gemini/settings.json` + `GEMINI.md` |
| Windsurf, Cline, Zed, Continue, Claude Desktop | the generic `mcpServers` snippet |
| Any agent with a bash tool | `minicpm-cook call <tool> '<json>'` |
| DSH | the bundle in [`plugin/`](plugin/) |

The skills double as MCP prompts, so they show up as reusable prompts rather than
only as tools. See [Using it from any harness](docs/portable.md) for the matrix
and the exact files each target writes.

## Supported models

Seventeen models, from a 1B phone model to a 35B-A3B vision model.

| Family | Sizes | Good for |
| --- | --- | --- |
| MiniCPM5 | 1B, 2B | Small on-device assistants. The easiest to fine-tune |
| MiniCPM4.1 / 4 | 0.5B, 8B | Reasoning at the edge, with sparse attention |
| MiniCPM-SALA | 8B | Very long documents (a million tokens) |
| MiniCPM-V 4.7 / 4.6 | 1B, 8B, 35B-A3B | Images, documents and video |
| MiniCPM-o 4.5 | 9B | Speech and vision together, in real time |
| MiniCPM-OCR | 8B | Document parsing with a correctness checker |

The full table — licence, context length, which servers support it — is in
[`docs/models.md`](docs/models.md).

## Guides

| Guide | What it covers |
| --- | --- |
| [What's available](docs/whats-available.md) | What OpenBMB publishes today, and where the gaps are |
| [Models](docs/models.md) | The full catalog, generated from the data file |
| [Training data](docs/datasets.md) | Curated sources, tiers, record shapes and licence terms |
| [Fine-tuning](docs/fine-tuning.md) | Frameworks, dataset formats, settings, failure modes |
| [Deployment](docs/deployment.md) | Serving, quantization, memory arithmetic |
| [Publishing](docs/publishing.md) | Licences, model cards, release checklist |
| [Sources](docs/sources.md) | Every link used, and what it supported |
| [Other harnesses](docs/portable.md) | MCP, CLI, and the registration file for each client |

## Honest limits

- **It does not train or deploy anything.** It generates plans and configs; you run
  them. Nothing touches your GPU unless you ask.
- **Memory numbers are estimates**, from an explicit formula, labelled as such
  wherever they appear. Plans assume your GPU has the VRAM its label claims.
- **Five of seventeen model entries are unverified**, each saying what to check.
  Where a licence could not be confirmed, publishing is blocked on purpose.
- **Some dataset licences are unverified** too. Four of the six curated sources
  carry no licence statement on their own page; the catalogue marks them rather
  than guessing.
- **It tracks a fast-moving upstream.** Run `npm run drift` to see whether this
  repo has fallen behind.

## For contributors

```bash
npm run validate   # catalog schema and integrity
npm test           # 98 tests, no network, no GPU
npm run render     # regenerate docs/models.md and docs/datasets.md
npm run drift      # compare against OpenBMB's repository
node bin/minicpm-cook.mjs setup   # preview per-harness registration
```

Every fact about a model lives in `data/models.json`, every fact about data lives
in `data/datasets.json`, and each carries the URL it came from. Add an entry; the
validator tells you what is missing.

## Licence

Apache-2.0. This project contains no model weights — each model's own licence is
recorded in the catalog.

MiniCPM is built by [OpenBMB](https://github.com/OpenBMB), THUNLP at Tsinghua
University, and ModelBest. This is an independent cookbook, not affiliated with or
endorsed by them.
