/**
 * `minicpm_catalog` — the entry point into the MiniCPM family.
 *
 * Read-only over the bundled catalog. Answers "what exists, which one should I
 * use, what does it cost me" before any other tool is worth calling.
 */
import { bestBackend, knownIds, queryModels } from '../catalog.js'
import { queryDatasets, queryTools } from '../datasets.js'
import { bulletList, int, num, outputSchema, pick, renderSummary, str } from '../toolkit.js'

const FAMILIES = ['any', 'minicpm5', 'minicpm41', 'minicpm4', 'sala', 'minicpm-v', 'minicpm-o', 'ocr', 'bitcpm']
const MODALITIES = ['any', 'text', 'vision', 'omni', 'ocr']

export function createCatalogTool({ catalog, datasets }) {
  return {
    name: 'minicpm_catalog',
    description:
      'List and filter the OpenBMB MiniCPM model family: ids, size, modality, context, licence, ' +
      'recommended backend, and which fine-tuning frameworks each model supports. Use this first to ' +
      'choose a model; the result feeds the other minicpm_* tools. Set datasets=true to list curated ' +
      'training-data sources instead (tier, stage, licence, whether the records are SFT-shaped), or ' +
      'tools=true for OpenBMB\'s data-processing tools and whether they apply to a fine-tune.',

    parameters: {
      type: 'object',
      properties: {
        query: str('Free-text match against id, display name, tagline and architecture.'),
        family: pick('Restrict to one model line.', FAMILIES),
        modality: pick('Restrict to one input modality.', MODALITIES),
        maxParamsB: num('Only models at or below this total parameter count, in billions.'),
        license: str('Require an exact licence string, for example "Apache-2.0".'),
        framework: str('Only models whose catalog records this backend as supported, for example "vllm".'),
        detail: pick('summary returns one line per model; full returns every recorded field.', ['summary', 'full']),
        datasets: { type: 'boolean', description: 'List curated training-data sources instead of models.' },
        stage: pick('With datasets=true, restrict to one training stage.', ['sft', 'sft-agent', 'preference', 'rl', 'pretrain']),
        sftReady: { type: 'boolean', description: 'With datasets=true, only sources already shaped as SFT chat records.' },
        tools: { type: 'boolean', description: 'List OpenBMB data-processing tools (L0-L4 pipeline) instead of models.' },
        toolTier: pick('With tools=true, restrict to one tier.', ['L0', 'L1', 'L2', 'L3', 'L4']),
      },
      additionalProperties: false,
    },

    output: {
      schema: outputSchema(
        {
          matched: int('How many models or datasets matched.'),
          models: { type: 'array', items: { type: 'object', additionalProperties: true } },
          datasets: { type: 'array', items: { type: 'object', additionalProperties: true } },
          tools: { type: 'array', items: { type: 'object', additionalProperties: true } },
          notes: { type: 'array', items: { type: 'string' } },
        },
        ['matched'],
      ),
      render(args, value) {
        if (args.tools === true) {
          if (value.matched === 0) {
            return renderSummary('No processing tool matches that filter.', ['Relax the tier or drop the query.'])
          }
          const lines = value.tools.flatMap((tool) => [
            `${tool.name} (${tool.tier}, ${tool.role})`,
            `  ${tool.what}`,
            `  ${tool.relevance}`,
            '',
          ])
          return renderSummary(`${value.matched} data-processing tool(s):`, lines.slice(0, -1))
        }
        if (args.datasets === true) {
          if (value.matched === 0) {
            return renderSummary('No curated dataset matches that filter.', [
              'Relax stage/sftReady, or drop the free-text query.',
            ])
          }
          const lines = value.datasets.flatMap((dataset) => [
            `${dataset.id} — ${dataset.name} (${dataset.tier} ${dataset.stage}${dataset.sftReady ? ', SFT-shaped' : ', not SFT-shaped'})`,
            `  ${dataset.size}; ${dataset.languages.join(', ')}`,
            `  licence: ${dataset.licence}${dataset.licenceVerified || dataset.licence === 'unverified' ? '' : ' (unverified)'}` +
            `${dataset.redistributable ? '' : ' — not re-hostable'}`,
            `  ${dataset.why}`,
            '',
          ])
          return renderSummary(`${value.matched} dataset(s):`, lines.slice(0, -1))
        }
        if (value.matched === 0) {
          return renderSummary('No MiniCPM model matches that filter.', [
            'Relax family/modality, or drop the free-text query.',
            `Known ids: ${knownIds(catalog).join(', ')}`,
          ])
        }
        const lines = value.models.map((model) => {
          const head = `${model.id} — ${model.displayName} (${model.paramsB}B ${model.modality}, ${model.releaseDate})`
          if (args.detail === 'full') {
            return [
              head,
              `  hf: ${model.hfId}   licence: ${model.license}${model.licenseVerified ? '' : ' (unverified)'}`,
              `  context: ${model.contextTokens.toLocaleString('en-US')}   trust_remote_code: ${model.trustRemoteCode}`,
              `  best for: ${model.bestFor}`,
              model.bestBackend === undefined ? undefined : `  backend: ${model.bestBackend}`,
              `  sources: ${model.sources.length} recorded`,
            ].filter(Boolean).join('\n')
          }
          return `${head}\n  ${model.bestFor}${model.bestBackend ? `  [${model.bestBackend}]` : ''}`
        })
        return renderSummary(
          `${value.matched} model(s):`,
          value.models.flatMap((model, index) => [lines[index], '']).slice(0, -1),
          value.notes?.length ? `\n${bulletList(value.notes).join('\n')}` : undefined,
        )
      },
    },

    async execute(args) {
      if (args?.tools === true) {
        const matched = queryTools(datasets, { tier: args.toolTier, query: args.query })
        return {
          matched: matched.length,
          tools: matched,
          notes: [
            'These are OpenBMB\'s data-governance tools, not fine-tuning helpers: they build and filter pre-training corpora.',
            'The one generally useful entry is UltraData-Parser, for turning PDFs or scans into text.',
          ],
        }
      }
      if (args?.datasets === true) {
        const matched = queryDatasets(datasets, {
          stage: args.stage,
          sftReady: args.sftReady,
          query: args.query,
        })
        return {
          matched: matched.length,
          datasets: matched,
          models: [],
          notes: [
            'Tier is a quality grade, not a stage: L3 covers both SFT chat data and pre-training text.',
            'licenceVerified without redistributable means you may train locally but may not re-host the data.',
          ],
        }
      }
      const models = queryModels(catalog, args ?? {})
      return {
        matched: models.length,
        models: models.map((model) => {
          const summary = {
            id: model.id,
            displayName: model.displayName,
            family: model.family,
            modality: model.modality,
            paramsB: model.paramsB,
            contextTokens: model.contextTokens,
            hfId: model.hfId,
            license: model.license,
            licenseVerified: model.licenseVerified,
            releaseDate: model.releaseDate,
            bestFor: model.bestFor,
            confidence: model.confidence,
            bestBackend: bestBackend(model).backend,
          }
          if (args?.detail !== 'full') return summary
          return {
            ...summary,
            msId: model.msId,
            architecture: model.architecture,
            trustRemoteCode: model.trustRemoteCode,
            activeParamsB: model.activeParamsB,
            chatTemplate: model.chatTemplate,
            variants: model.variants,
            frameworks: model.frameworks,
            sources: model.sources,
            confidenceNote: model.confidenceNote,
          }
        }),
        notes: catalog.notes ?? [],
      }
    },
  }
}
