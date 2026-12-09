# Security policy

## Reporting a vulnerability

Please report security problems privately, not in public issues:

- Use GitHub's private vulnerability reporting: https://github.com/Sparkey-AI/sparkey-reflect/security/advisories/new
- Or email admin@sparkey.ai with "Security: sparkey-reflect" in the subject.

Include the version (`pip show sparkey-reflect`), the steps to reproduce, and the impact you expect.

## Supported versions

Security fixes are released for the latest version on PyPI.

## What Reflect accesses

- Reads: the session logs your coding assistant keeps on disk (for Claude Code, `~/.claude/projects`) and the rule files in your workspace.
- Writes: a local SQLite file at `~/.sparkey/reflect/reflect.db`.
- Network: none from Reflect itself. The optional insight step runs through your own local `claude` command or your current Claude Code session; `--no-llm` skips it.
