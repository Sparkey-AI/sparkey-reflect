# Security policy

## Reporting a vulnerability

Please report security problems privately, not in public issues:

- Use GitHub's private vulnerability reporting: https://github.com/Sparkey-AI/sparkey-reflect/security/advisories/new
- Or email admin@sparkey.ai with "Security: sparkey-reflect" in the subject.

Include the version (`pip show sparkey-reflect`), the steps to reproduce, and the impact you expect.

## Supported versions

Security fixes are released for the latest version on PyPI.

## What Reflect accesses

- Reads: the session logs your coding assistant keeps on disk (for Claude Code, `~/.claude/projects`), the rule and configuration files in your workspace (such as `CLAUDE.md`, `.claude/settings.json` and `.mcp.json`), your user-level Claude settings (`~/.claude/settings.json` and `~/.claude.json`), and the memory files Claude Code keeps for your projects.
- Writes: a local SQLite file at `~/.sparkey/reflect/reflect.db`.
- Network: none from Reflect itself. The optional insight step runs through your own local `claude` command or your current Claude Code session; `--no-llm` skips it. The insight step passes up to 3,000 characters of each rule, configuration and memory file to that model as written, so use `--no-llm` if those files hold credentials.
