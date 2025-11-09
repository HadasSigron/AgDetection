
# Contributing to agvision

Thanks for helping! A short guide to keep contributions high-quality and reviewable.

## Branch & commit conventions
- Work on feature branches: `feat/<short-desc>`, `fix/<short-desc>`, `refactor/<short-desc>`.
- Follow conventional commit style in the message:
  - `feat(core/models): add onnx loader`
  - `fix(ui): prevent blocking on main thread`
  - `refactor(runners): unify runner result structure`

## Code style
- Python: follow Black + isort. Type hints encouraged.
- Tests: pytest. New features must include tests (unit + simple integration).
- No print() in library code — use `logging`.

## PR checklist
- [ ] Tests added / updated
- [ ] Linter/formatter run (black)
- [ ] Docs updated (`docs/` or relevant README)
- [ ] CI green

## How to run tests locally
```bash
pip install -e .
pytest tests/
