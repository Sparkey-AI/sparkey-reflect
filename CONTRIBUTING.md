# Contributing to Sparkey Reflect

Thanks for helping. Bug reports, fixes and new analyzers are all welcome.

## Report a bug or ask for a feature

Open an issue from the templates at https://github.com/Sparkey-AI/sparkey-reflect/issues/new/choose. For a bug, include the command you ran, the output of `sparkey-reflect status`, your OS and Python version. Do not paste session content you would not share publicly.

Security problems go through [SECURITY.md](SECURITY.md), not public issues.

## Development setup

Requires Python 3.11 or newer.

```bash
git clone https://github.com/Sparkey-AI/sparkey-reflect.git
cd sparkey-reflect
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest
sparkey-reflect --help
```

The unit tests run offline.

## Pull requests

- Branch from `main` and keep each pull request to one change.
- Add or update unit tests in `tests/` for any change in scoring or parsing.
- Run `pytest` before opening the pull request; CI runs it on Python 3.11, 3.12 and 3.13.
- New analyzers: subclass `BaseReflectAnalyzer`, register it in `sparkey_reflect/analyzers/registry.py`, add its class to `ANALYZER_CLASSES` in `sparkey_reflect/core/engine.py` (analyzers missing from that mapping are skipped), and use the curve helpers in `sparkey_reflect/core/scoring.py` so scores stay on the same 0-100 scale.
- Reflect must keep working without a network connection. Do not add telemetry or calls to remote services.

By contributing you agree that your contribution is licensed under the MIT License of this repository.
