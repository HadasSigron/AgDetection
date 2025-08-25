

# ─────────────────────────────
# 🧾 README.md (snippet)
# ─────────────────────────────
readme_md = r"""
# P2 – Plant Disease Mini‑App (Sprint 1)


## Quick start
```bash
python -m venv .venv && . .venv/Scripts/activate # on Windows
pip install -r requirements.txt
python app.py
```


Prepare a tiny benchmark subset like:
```
data/samples/
├─ healthy/
│ img1.jpg img2.jpg ...
└─ diseased/
imgA.jpg imgB.jpg ...
```
Then click **Choose Benchmark Folder** and **Run**.


## Notes
- Uses a pretrained `resnet50` from `timm` as a baseline classifier.
- Metrics: accuracy, precision/recall macro, F1 macro (TorchMetrics).
- Background evaluation via `QThreadPool` + `QRunnable`.
- CPU/RAM via `psutil` sampled ~500ms.
- Extend later with sqlite persistence and resume.
"""


# (The actual text files would be emitted to disk in a real repo; here we keep them inline.)