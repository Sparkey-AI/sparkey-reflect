# Sparkey Reflect

[![PyPI](https://img.shields.io/pypi/v/sparkey-reflect)](https://pypi.org/project/sparkey-reflect/)
[![Python](https://img.shields.io/pypi/pyversions/sparkey-reflect)](https://pypi.org/project/sparkey-reflect/)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue)](https://github.com/Sparkey-AI/sparkey-reflect/blob/main/LICENSE)

**Sparkey Reflect analyzes your Claude Code sessions on your own machine, scores how you work with the assistant across 7 dimensions, and turns the scores into personalized coaching insights.**

```bash
pip install sparkey-reflect
sparkey-reflect status                                   # which session logs it can find
sparkey-reflect analyze --tool claude-code --days 7 --no-llm   # scores only, no model call
```

Or, inside Claude Code: `/plugin marketplace add Sparkey-AI/sparkey-reflect`, then `/plugin install sparkey@sparkey-reflect`, then `/sparkey:reflect`.

## Runs locally: nothing is sent to Sparkey

- Reflect reads the session logs your coding assistant already keeps on disk (for Claude Code, `~/.claude/projects`), the rule and configuration files in your workspace (such as `CLAUDE.md`, `.claude/settings.json` and `.mcp.json`), your user-level Claude settings (`~/.claude/settings.json` and `~/.claude.json`), and the memory files Claude Code keeps for your projects.
- All scoring runs on your machine. Results and trends are stored in a local SQLite file at `~/.sparkey/reflect/reflect.db`.
- Reflect has no telemetry, no account and no Sparkey server. With `--no-llm`, no data leaves your machine.
- The written coaching insights are produced by the model you already use, under your own account: the plugin passes the extracted session data to your current Claude Code session, and the CLI (without `--no-llm`) calls your local `claude` command. That data includes up to 3,000 characters of each rule, configuration and memory file listed above, as written. If any of those files hold credentials or other secrets, run with `--no-llm`.

## Install

Requirements: Python 3.11+. For the plugin, Claude Code 1.0.33+.

### As a Claude Code plugin (recommended)

```bash
# Step 1: Add the marketplace source
/plugin marketplace add Sparkey-AI/sparkey-reflect

# Step 2: Install the plugin
/plugin install sparkey@sparkey-reflect
```

The plugin auto-installs the `sparkey-reflect` PyPI package on first run.

### As a standalone CLI tool

```bash
pip install sparkey-reflect
```

## Usage

### Via Claude Code (recommended)

```
/sparkey:reflect              # Weekly report (last 7 days)
/sparkey:reflect daily        # Yesterday's sessions
/sparkey:reflect monthly      # Last 30 days
/sparkey:reflect full         # Full quarter (90 days)
/sparkey:reflect 14           # Custom day count
/sparkey:reflect deep-dive prompt_engineering   # Skill deep-dive
/sparkey:reflect update-rules # Improve your CLAUDE.md
```

### Via CLI

```bash
sparkey-reflect analyze --tool claude-code --days 7
sparkey-reflect analyze --tool cursor --days 30 --format json
sparkey-reflect analyze --preset full --no-llm   # all analyzers, scores only
sparkey-reflect status
sparkey-reflect rules
sparkey-reflect trends --days 30
sparkey-reflect learning-path
```

Run `sparkey-reflect --help` or `sparkey-reflect <command> --help` for every option.

## Parameters

| Parameter | Description |
|-----------|-------------|
| `daily` | Analyze yesterday's sessions |
| `weekly` *(default)* | Last 7 days |
| `monthly` | Last 30 days |
| `full` | Full quarter — 90 days |
| `<number>` | Custom number of days |
| `deep-dive <skill>` | In-depth analysis of one skill |
| `update-rules` | Improve CLAUDE.md based on insights |

### Deep-dive skills

| Skill | What it analyzes |
|-------|-----------------|
| `prompt_engineering` | Prompt clarity, specificity, structure |
| `context_management` | How you manage context window and file references |
| `tool_mastery` | Usage of available tools and features |
| `conversation_flow` | Session structure and conversation patterns |
| `session_habits` | Session length, time-of-day, and workflow patterns |
| `rule_file_quality` | CLAUDE.md and instruction file effectiveness |
| `outcome_quality` | Success rate and task completion quality |

## The 7 scoring dimensions

Each dimension is scored 0-100 with smooth scoring curves rather than step thresholds.

| Dimension | Key | What it measures |
|-----------|-----|------------------|
| Prompt Quality | `prompt_quality` | Prompt specificity, context richness, clarity, and efficiency |
| Conversation Flow | `conversation_flow` | Turns-to-resolution, correction rate, and context loss |
| Context Management | `context_management` | File references, error inclusion, and scope clarity |
| Tool Usage | `tool_usage` | MCP tools, slash commands, and automation opportunities |
| Rule File Quality | `rule_file` | Instruction file completeness, specificity, and actionability |
| Session Patterns | `session_patterns` | Duration patterns, frequency, task types, and fatigue indicators |
| Outcome Tracker | `outcome_tracker` | Correlates AI sessions with git commits and rework rates (needs a git workspace) |

Presets choose which analyzers run: `coaching` (default: prompt quality, conversation flow, context management, session patterns, rule file quality), `quick` (prompt quality, conversation flow, session patterns) and `full` (all analyzers, including an eighth, Completion Patterns, designed for completion-based assistants).

## Teams edition

Get version control + project management integrations, trend tracking, usage analytics, and industry benchmarks at [sparkey.ai](https://sparkey.ai).

## Methodology

Scoring grounded in industry-standard frameworks (DORA, SPACE, DevEx) and validated against published research from GitClear and METR.

DORA is a program of Google Cloud. GitClear and METR are independent organizations. Sparkey is not affiliated with or endorsed by any of these entities.

## Contributing and security

- Bugs and feature requests: [open an issue](https://github.com/Sparkey-AI/sparkey-reflect/issues/new/choose).
- How to set up a development environment and run the tests: [CONTRIBUTING.md](https://github.com/Sparkey-AI/sparkey-reflect/blob/main/CONTRIBUTING.md).
- Reporting a vulnerability: [SECURITY.md](https://github.com/Sparkey-AI/sparkey-reflect/blob/main/SECURITY.md).

## About Sparkey AI

Sparkey Reflect is built and maintained by [Sparkey AI](https://sparkey.ai): the management system for software engineering leaders.

## License

MIT. See [LICENSE](https://github.com/Sparkey-AI/sparkey-reflect/blob/main/LICENSE).
