# Sparkey Reflect plugin for Claude Code

Sparkey Reflect analyzes your recent Claude Code sessions, scores how you work with the assistant on five dimensions (prompt quality, conversation flow, context management, session patterns and rule file quality), and turns the scores into personalized coaching insights.

## Install

```
/plugin marketplace add Sparkey-AI/sparkey-reflect
/plugin install sparkey@sparkey-reflect
```

## Usage

```
/sparkey:reflect                      # last 7 days
/sparkey:reflect monthly              # last 30 days
/sparkey:reflect deep-dive <skill>    # one skill in depth
/sparkey:reflect update-rules         # propose edits to your CLAUDE.md
```

## What it runs and what it sends

- On first run, the command installs the open-source `sparkey-reflect` Python package from PyPI with `pip` if it is not already installed. It requires Python 3.11 or newer.
- It runs `python -m sparkey_reflect analyze` locally. That reads the Claude Code session logs in `~/.claude/projects`, the rule and configuration files in your workspace (such as `CLAUDE.md`, `.claude/settings.json` and `.mcp.json`), your user-level Claude settings (`~/.claude/settings.json` and `~/.claude.json`) and your projects' memory files, scores them on your machine, and stores results in `~/.sparkey/reflect/reflect.db`.
- The extracted session data, including up to 3,000 characters of each of those rule, configuration and memory files as written, is passed to your current Claude Code session, which writes the report. Check those files for credentials first. The plugin sends nothing to Sparkey and has no telemetry.
- `update-rules` shows proposed edits to `CLAUDE.md` and asks before applying them.

Source, full documentation and license (MIT): https://github.com/Sparkey-AI/sparkey-reflect

Built by Sparkey AI (https://sparkey.ai), the management system for software engineering leaders.
