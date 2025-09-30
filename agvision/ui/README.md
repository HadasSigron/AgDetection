# ui — Desktop client (PyQt)

This folder contains the desktop application (PyQt6).

Key files:
- `app.py` — application entrypoint (creates QThreadPool, loads styles).
- `state/app_state.py` — shared UI state object passed into components.
- `screens/` — `screen_task_select.py`, `screen_runner.py`.
- `components/` — model uploader, benchmark picker, run controls, progress panel, metrics table.
- `workers/` — `eval_worker.py` (QRunnable bridge to core runners).

Design notes:
- UI only assembles AppConfig and calls into core runners via worker threads.
- Long-running tasks must use `CancelToken` to cooperatively stop.
- Avoid doing heavy I/O or blocking work on the main thread.

How to run:
```bash
python -m ui.app
yaml
Copy code

---

# 6) `CONTRIBUTING.md` — path: `CONTRIBUTING.md`

```markdown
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