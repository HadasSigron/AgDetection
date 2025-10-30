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
