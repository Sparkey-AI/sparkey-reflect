# Sparkey Reflect plugin for Claude Code

Sparkey Reflect analyzes your recent Claude Code sessions, scores how you work with the assistant (prompt quality, conversation flow, context management, tool usage, rule file quality, session patterns and outcomes), and turns the scores into personalized coaching insights.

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
- It runs `python -m sparkey_reflect analyze` locally. That reads the Claude Code session logs in `~/.claude/projects` and the rule files in your workspace, scores them on your machine, and stores results in `~/.sparkey/reflect/reflect.db`.
- The extracted session data is passed to your current Claude Code session, which writes the report. The plugin sends nothing to Sparkey and has no telemetry.
- `update-rules` shows proposed edits to `CLAUDE.md` and asks before applying them.

Source, full documentation and license (MIT): https://github.com/Sparkey-AI/sparkey-reflect

Built by Sparkey AI (https://sparkey.ai), the management system for software engineering leaders.
