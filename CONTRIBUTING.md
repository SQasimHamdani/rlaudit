# Contributing to rlaudit

Small, focused contributions are welcome.

## Development setup
```bash
git clone https://github.com/SQasimHamdani/rlaudit.git
cd rlaudit
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/macOS: source .venv/bin/activate
pip install -e ".[dev]"
pytest
```
Python 3.12 or newer is required.

## Adding an environment or an agent
- Keep it tiny and CPU-only, with NumPy as the only dependency.
- Randomness comes only from the generator that is passed in, so the same seed always gives the
  same result.
- Settings (episodes, learning rate and so on) are fixed and documented. Do not tune them per
  environment after looking at results.
- Add tests with hand-checkable values.

## Rules
- Wording matters: the tool says "shown" or "not shown", never that an agent "learned" or is "good".
- Open an issue before proposing a large change.
- No personal data in issues, tests or examples.

Be respectful: see the [Code of Conduct](CODE_OF_CONDUCT.md).
