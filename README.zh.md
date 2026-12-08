# MiniCPM cook

[English](README.md) · **中文**

为 OpenBMB **MiniCPM** 系列模型准备的实用手册，专为 AI 编程助手设计。

问你的助手："用 SQL 微调哪个 MiniCPM 合适？一张 4090 够不够？" 它会给出方案、
可直接运行的配置和许可证条款 —— 而不是让你翻五个文档页面。

**一览：** 7 个工具 · 4 个技能 · 17 个模型 · 6 个训练数据源 · 98 个测试

---

## 为什么需要它

OpenBMB 公开的材料很多：一个文档站、每个模型一份微调指南、十种推理框架的部署
说明、一个数据平台，还有一份单独的多模态手册。质量都不错，但都是**按模型**组织的。

而你的问题不按模型来。

- *哪个 8B 多模态模型支持 vLLM，而且训完允许我再分发？*
- *单张 24 GB 显卡够用吗，还是得上四张？*
- *我这份训练数据到底能不能用，会不会白白烧掉六个小时？*
- *发布一个微调模型，许可证要求附带哪些文件？*

本项目把这些答案整理成一个目录，以及助手可以调用的七个工具。

## 可以这样问

> 用 MiniCPM5-2B 做 SQL 生成微调，我只有一张 RTX 4090。

→ 选择 LoRA，估算显存，生成带正确 loss 掩码的 TRL 脚本，并列出所需版本下限。

> 我这份训练数据能用吗？

→ 检查 JSONL 中缺失的 assistant 轮次、错误的角色顺序、不存在的图片路径，以及悄悄
超出上下文长度的记录。

> 用 vLLM 部署 MiniCPM-V 4.6。

→ 给出启动命令、按上下文长度估算的显存，以及一条验证服务的 `curl`。

> 这个微调模型能发布到 Hugging Face 吗？

→ 核对许可证，生成模型卡、`NOTICE` 文件和上传命令；无法确认时直接拦截并说明原因。

## 安装

1. 克隆仓库。

   ```bash
   git clone https://github.com/RegeneratusLabs/minicpm-cook.git
   ```

2. 在 DeepSeek Harness 中打开 **插件 → 添加插件**，选择 `minicpm-cook/plugin` 目录。

3. 新建会话，问一个范围内的问题。

命令行安装：用插件管理器的 `install_bundle`，参数填该目录的绝对路径。

只当资料用可以不装插件：事实都在 [`data/models.json`](data/models.json) 和
[`data/datasets.json`](data/datasets.json) 里，[`docs/`](docs/) 下的指南也可以单独阅读。

## 七个工具

| 工具 | 作用 |
| --- | --- |
| `minicpm_catalog` | 列出模型，按规模、模态、许可证或后端筛选；`datasets: true` 列训练数据，`tools: true` 列 OpenBMB 的数据处理工具 |
| `minicpm_plan` | 把目标和显卡情况变成有顺序的方案，并估算显存 |
| `minicpm_recipe` | 生成可运行的 TRL、LLaMA-Factory 或 ms-swift 配置，含文件内容 |
| `minicpm_check_dataset` | 在浪费显卡时间之前找出数据问题 |
| `minicpm_doctor` | 用模型要求检查你的机器 |
| `minicpm_serve` | 给出启动命令和一条验证请求 |
| `minicpm_publish` | 准备模型卡、署名文件和上传命令 |

另有四个技能按需加载：选模型、微调、部署、发布各一个。

## 训练数据

模型只是一半的问题。[`docs/datasets.md`](docs/datasets.md) 回答另一半：6 个精选数据源，
每个都标注了等级、阶段、记录格式和许可证条件。

有两点要记住：

- **等级是质量分级，不是阶段。** L3 既可能是对话格式的 SFT 数据，也可能是预训练文本；
  看 `sftReady` 字段。
- **核实过许可证，不等于允许再分发。** 有些数据集是 Apache-2.0，但明确禁止再托管。

这份目录是精选子集，不是镜像：46 TB 的预训练语料被有意排除，文件里也写明了原因。

## 接入各种工具链

一份实现，三个适配层 —— MCP 服务、CLI、DSH 插件包。逻辑不重复，只有
`minicpm_doctor` 会按需启动一个只读进程。

```bash
node bin/minicpm-cook.mjs setup                  # 预览各工具的注册内容
node bin/minicpm-cook.mjs setup --target claude --write
node bin/minicpm-cook.mjs call minicpm_plan --arg modelId=minicpm5-2b --arg vramGb=24
```

| 工具链 | 获取方式 |
| --- | --- |
| Claude Code | `.mcp.json` + `.claude/skills/` + `CLAUDE.md` |
| Codex CLI | `~/.codex/config.toml` + `AGENTS.md` |
| Cursor | `.cursor/mcp.json` + 项目规则 |
| Gemini CLI | `~/.gemini/settings.json` + `GEMINI.md` |
| Windsurf、Cline、Zed、Continue、Claude Desktop | 通用 `mcpServers` 片段 |
| 任意带 bash 的助手 | `minicpm-cook call <工具> '<json>'` |
| DSH | [`plugin/`](plugin/) 中的插件包 |

技能同时作为 MCP prompts 暴露，所以在支持该能力的客户端里是可复用的提示词，而不只是
工具。完整矩阵见[接入各种工具链](docs/portable.md)。

## 支持的模型

共 17 个，从 1B 手机模型到 35B-A3B 多模态模型。

| 系列 | 规模 | 适用场景 |
| --- | --- | --- |
| MiniCPM5 | 1B、2B | 端侧小助手，最容易微调 |
| MiniCPM4.1 / 4 | 0.5B、8B | 端侧推理，带稀疏注意力 |
| MiniCPM-SALA | 8B | 超长文档（百万级 token） |
| MiniCPM-V 4.7 / 4.6 | 1B、8B、35B-A3B | 图片、文档与视频 |
| MiniCPM-o 4.5 | 9B | 实时语音 + 视觉 |
| MiniCPM-OCR | 8B | 文档解析，带正确性校验 |

完整表格（许可证、上下文长度、各推理框架支持情况）见 [`docs/models.md`](docs/models.md)。

## 指南

| 指南 | 内容 |
| --- | --- |
| [现状梳理](docs/zh/whats-available.md) | OpenBMB 目前公开了什么，缺口在哪里 |
| [模型目录](docs/models.md) | 完整模型表，由数据文件自动生成 |
| [训练数据](docs/datasets.md) | 精选数据源，含等级、阶段、记录格式与许可证条件 |
| [微调](docs/zh/fine-tuning.md) | 框架选择、数据格式、关键参数、常见故障 |
| [部署](docs/zh/deployment.md) | 推理框架、量化、显存计算 |
| [发布](docs/zh/publishing.md) | 许可证、模型卡、发布检查清单 |
| [资料来源](docs/sources.md) | 用到的每一条链接 |
| [接入各种工具链](docs/portable.md) | MCP、CLI 与各客户端的注册文件 |

## 明确的边界

- **它本身不训练、也不部署。** 只生成方案和配置，由你执行；你不主动调用，它不会
  占用任何显卡。
- **显存数字是估算值**，来自公开公式，出现的地方都标注了"估算"。方案假设你的显卡
  有标签上标称的显存。
- **17 个模型中 5 个标注为"未核实"**，并写明了需要确认的地方。许可证无法确认时，
  发布会主动拦截。
- **部分数据集许可证也未核实。** 6 个精选数据源中有 4 个页面没有许可证声明，目录里
  如实标注，而不是替你猜。
- **上游更新很快。** 运行 `npm run drift` 查看本仓库是否已经落后。

## 参与贡献

```bash
npm run validate   # 校验目录结构与一致性
npm test           # 98 个测试，不联网、不需要显卡
npm run render     # 重新生成 docs/models.md 与 docs/datasets.md
npm run drift      # 与 OpenBMB 官方仓库比对
node bin/minicpm-cook.mjs setup   # 预览各工具链的注册内容
```

关于模型的每一条事实在 `data/models.json`，关于数据的每一条在 `data/datasets.json`，
都附带来源链接。新增记录后，校验脚本会告诉你还缺什么。

## 许可证

本项目采用 Apache-2.0。仓库内不包含任何模型权重，各模型的许可证记录在目录中。

MiniCPM 由 [OpenBMB](https://github.com/OpenBMB)、清华大学 THUNLP 与 ModelBest
共同研发。本项目是独立的第三方手册，与上述机构无隶属关系，也未获其背书。
