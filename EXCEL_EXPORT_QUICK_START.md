# Quick Start: Excel Export Feature

## Installation

### 1. Install Excel Library (choose one)

**Option A: Recommended** (pandas + openpyxl)
```bash
pip install pandas openpyxl
```

**Option B: Minimal** (openpyxl only)
```bash
pip install openpyxl
```

**Option C: Fallback** (xlsxwriter only)
```bash
pip install xlsxwriter
```

### 2. Restart the App
```bash
python -m agvision.ui.app
```

## Using the Feature

### Export a Single Benchmark

1. On the Runner screen, select a **Domain** (tab)
2. A **Benchmark** appears in the picker - select it
3. The **"Export Benchmark"** button becomes enabled (right side of metrics table)
4. Click **"Export Benchmark"**
5. Choose where to save the Excel file
6. File is created with format: `benchmark_<name>_latest-per-model_<timestamp>.xlsx`

### Export All Benchmarks in a Domain

1. On the Runner screen, select a **Domain** (tab)
2. The **"Export Domain"** button becomes enabled
3. Click **"Export Domain"**
4. Choose where to save the Excel file
5. File is created with format: `domain_<domain>_task_<task>_latest-per-model_<timestamp>.xlsx`
6. Open in Excel - you'll see multiple tables stacked vertically (one per benchmark)

## File Contents

### Single Benchmark Export
```
Columns:
- Benchmark ID, Benchmark, Domain, Task
- Model ID, Model Name, Format, Architecture
- Date, Duration (s)
- mAP@0.5:0.95, AP@0.5, AP@0.75, AR_all, combined_score, ...

Rows:
- One row per unique model (latest job only)
```

### Domain Export (All Benchmarks)
```
Structure (in single worksheet):

[Benchmark: Fruit Detection (domain=fruit, task=detection)]
[Header Row with columns...]
[Data rows for this benchmark...]
[Blank rows]

[Benchmark: Apple Detection (domain=fruit, task=detection)]
[Header Row with columns...]
[Data rows for this benchmark...]
[Blank rows]

... (repeated for each benchmark)
```

## Troubleshooting

### "Export Benchmark" button is disabled
- ✅ Make sure you've selected a benchmark
- ✅ Check that the benchmark has at least one job

### "Export Domain" button is disabled
- ✅ Make sure you've selected a domain (tab)
- ✅ Make sure the app recognizes the task type

### "Excel library not available" error
- ✅ Install one of the libraries listed above
- ✅ Restart the app after installing

### File is not created / Empty file
- ✅ Check you have write permissions to the location
- ✅ Try a different folder (e.g., Desktop)

### Columns are too narrow / too wide
- ✅ Columns auto-size based on content
- ✅ You can manually adjust in Excel after opening

## Advanced: Customizing Exports

### Change filename format
Edit `_on_export_current_benchmark()` in `agvision/ui/screens/screen_runner.py`:
```python
default_filename = f"MY_CUSTOM_NAME_{timestamp}.xlsx"
```

### Change Excel formatting
Edit `agvision/core/exporters/benchmark_exporter.py`:
```python
header_fill = PatternFill(start_color="YOUR_COLOR", ...)  # Change header color
header_font = Font(bold=True, size=14)  # Change font size
```

### Add more columns
Edit `_flatten_job_row()` in `benchmark_exporter.py`:
```python
row["Custom Column"] = job_row.get("some_field", "")
```

## API Reference

### RunnerAPI Methods

```python
# Export single benchmark
runner.export_current_benchmark_to_excel(
    output_path="/path/to/file.xlsx",
    benchmark_id="abc123"
)

# Export all benchmarks in domain
runner.export_all_benchmarks_in_domain_to_excel(
    output_path="/path/to/file.xlsx",
    domain="fruit",
    task="detection"
)
```

### Exporter Functions

```python
from agvision.core.exporters.benchmark_exporter import (
    export_current_benchmark_to_excel,
    export_all_benchmarks_in_domain_to_excel
)

# Direct use (advanced)
export_current_benchmark_to_excel(
    Path("output.xlsx"),
    benchmark_info={"id": "x", "name": "Test", "domain": "fruit", "task": "detection"},
    job_rows=[{...}, {...}]
)
```

## Support

For issues, check:
1. `EXCEL_EXPORT_IMPLEMENTATION.md` - Full technical documentation
2. Log messages in the progress panel - scroll up to see errors
3. Try installing openpyxl: `pip install openpyxl --upgrade`
