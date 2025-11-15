# Excel Export Implementation for AgVision Benchmark Results

## Overview

This implementation adds **two Excel export features** to the AgVision desktop app (PyQt6) for exporting benchmark evaluation results:

1. **Export Current Benchmark** - Single benchmark to Excel (one table)
2. **Export All Benchmarks in Domain** - All benchmarks in a domain to Excel (multiple tables, one file)

Both export features work with the "Latest job per model" view and present the data in professional, formatted Excel files.

---

## Architecture

### File Structure

```
agvision/
  core/
    exporters/
      __init__.py                    # Module marker
      benchmark_exporter.py          # Core export logic (~650 lines)
    runners/
      api.py                         # Extended with export methods
  ui/
    screens/
      screen_runner.py               # UI buttons & handlers added
```

### Design Principles

1. **Separation of Concerns**: Export logic is in a dedicated `benchmark_exporter.py` module, not in UI code
2. **Business Logic Delegation**: All database access goes through `RunnerAPI`, never direct DB access from UI
3. **Library Flexibility**: Supports pandas+openpyxl (preferred), openpyxl-only, or xlsxwriter (fallback)
4. **Defensive Programming**: Graceful error handling with user-friendly messages
5. **Button State Management**: Export buttons are intelligently enabled/disabled based on UI state

---

## Implementation Details

### 1. Core Exporter Module (`agvision/core/exporters/benchmark_exporter.py`)

**Key Functions:**

- `export_current_benchmark_to_excel(output_path, benchmark_info, job_rows)`
  - Exports single benchmark to Excel
  - Flattens rows and applies formatting
  
- `export_all_benchmarks_in_domain_to_excel(output_path, benchmarks_with_jobs)`
  - Exports multiple benchmarks stacked vertically in one file
  - Each benchmark has a title row, header row, and data rows

**Helper Functions:**

- `_flatten_job_row(job_row, benchmark_info)`: Converts DB record to flat dict with all columns
- `_format_timestamp()`: Formats dates as "YYYY-MM-DD HH:MM:SS"
- `_format_duration()`: Formats seconds duration
- `_seconds_between()`: Calculates runtime from timestamps

**Excel Writers (three implementations):**

1. **Pandas + OpenPyXL** (preferred)
   - Uses pandas DataFrame for data
   - OpenPyXL for formatting (bold headers, colors, auto-width)
   - Best features and compatibility

2. **OpenPyXL Only** (fallback 1)
   - Direct cell-by-cell writing
   - Same formatting capability as pandas version

3. **xlsxwriter** (fallback 2)
   - Simpler, older library
   - Still produces correctly formatted Excel files

**Column Structure:**

```
Standard Columns (always present):
- Benchmark ID
- Benchmark
- Domain
- Task
- Model ID
- Model Name
- Format
- Architecture
- Date
- Duration (s)

Dynamic Columns (from metrics):
- mAP@0.5:0.95
- AP@0.5
- AP@0.75
- AR_all
- combined_score
- [any other metrics in DB]
```

**Excel Formatting:**

- Header row: Bold font, light blue background (#D9E8F5), centered
- Data rows: Clean borders, numeric columns right-aligned
- Auto-sized columns (capped at 50 chars max)
- Frozen header row for scrolling
- For multi-benchmark files: Title rows with gray background (#E7F0F7), blank rows between tables

### 2. Extended RunnerAPI (`agvision/core/runners/api.py`)

**New Methods:**

- `export_current_benchmark_to_excel(output_path, benchmark_id)`
  - Fetches benchmark info and job data
  - Calls exporter
  - Raises `ValueError` if no data
  
- `export_all_benchmarks_in_domain_to_excel(output_path, domain=None, task=None)`
  - Lists benchmarks for domain+task
  - Fetches jobs for each benchmark
  - Filters out empty benchmarks
  - Calls exporter with full list

### 3. UI Modifications (`agvision/ui/screens/screen_runner.py`)

**Import Changes:**
```python
from PyQt6.QtWidgets import (..., QFileDialog)  # Added for save dialogs
```

**New UI Elements:**

Added to the filter bar (right side of metrics table):
```
[View Selector] [Stretch] [Filter Checkbox] [Stretch] [Export Benchmark] [Export Domain]
```

- `self.btn_export_current`: "Export Benchmark" button
- `self.btn_export_all_domain`: "Export Domain" button
- Both start **disabled** and are enabled/disabled based on state

**New Handler Methods:**

- `_on_export_current_benchmark()` (slot)
  - Shows save dialog with suggested filename
  - Calls `RunnerAPI.export_current_benchmark_to_excel()`
  - Shows success or error message
  
- `_on_export_all_benchmarks_in_domain()` (slot)
  - Shows save dialog with suggested filename
  - Calls `RunnerAPI.export_all_benchmarks_in_domain_to_excel()`
  - Shows success or error message
  
- `_update_export_button_states()` (internal)
  - Enables "Export Benchmark" if `state.benchmark_id` is set
  - Enables "Export Domain" if both `state.domain` and `state.taskType` are set
  - Called after metrics refresh, domain change, etc.

**Filename Conventions:**

Current Benchmark:
```
benchmark_{bench_name}_latest-per-model_{YYYYMMDD_HHMM}.xlsx
```

All Benchmarks in Domain:
```
domain_{domain}_task_{task}_latest-per-model_{YYYYMMDD_HHMM}.xlsx
```

---

## Error Handling

**User-Facing Errors:**

1. **"No benchmark selected"**
   - Shown when Export Benchmark clicked without a benchmark
   - "Export Benchmark" button is disabled anyway

2. **"No domain or task selected"**
   - Shown when Export Domain clicked without proper state
   - "Export Domain" button is disabled anyway

3. **"No data to export"** / `ValueError`
   - Benchmark exists but has no jobs/results
   - Warning message shown

4. **"Excel library not available"** / `RuntimeError`
   - No Excel writer installed
   - Critical message with installation instructions

5. **Generic export failure** / `Exception`
   - Unexpected error
   - Critical message with traceback

**Excel Library Check:**

The exporter automatically:
1. Tries pandas + openpyxl first (best)
2. Falls back to openpyxl only
3. Falls back to xlsxwriter
4. Raises `RuntimeError` if none available

---

## Usage Flow

### Export Current Benchmark

1. User selects domain (tab) → benchmark picker populates
2. User selects a benchmark → `btn_export_current` becomes **enabled**
3. User clicks "Export Benchmark"
4. Save dialog appears with suggested filename
5. User chooses location and clicks Save
6. Excel file is written
7. Success message shown with file path

### Export All Benchmarks in Domain

1. User selects domain (tab) and task
2. `btn_export_all_domain` becomes **enabled**
3. User clicks "Export Domain"
4. Save dialog appears with suggested filename
5. User chooses location and clicks Save
6. Excel file is written with multiple tables (one per benchmark)
7. Success message shown with file path

---

## Data Flow Diagram

```
┌─────────────────────────────────────────────────────────────┐
│                      AppState                               │
│  domain, taskType, benchmark_id, benchmark_summary         │
└──────────────────────┬──────────────────────────────────────┘
                       │
                       ▼
         ┌─────────────────────────────┐
         │   UI Button Click Handler    │
         │ _on_export_current_bench()  │
         │ _on_export_all_benchmarks() │
         └──────────────┬──────────────┘
                        │
                        ▼
         ┌─────────────────────────────┐
         │      QFileDialog.            │ ◄── User selects path
         │      getSaveFileName()       │
         └──────────────┬──────────────┘
                        │
                        ▼
     ┌──────────────────────────────────────┐
     │     RunnerAPI Export Methods         │
     │ - export_current_benchmark_to_excel()│
     │ - export_all_benchmarks_in_domain()  │
     └────────────┬─────────────────────────┘
                  │
                  ▼
     ┌──────────────────────────────────────┐
     │     RunnerAPI List Methods           │
     │ - get_benchmark()                    │
     │ - list_latest_job_per_model...()    │
     │ - list_benchmarks()                  │
     └────────────┬─────────────────────────┘
                  │
                  ▼
     ┌──────────────────────────────────────┐
     │       RunnerGateway / DBClient       │
     │    (existing DB layer)               │
     └─────────────────────────────────────┘
                  │
                  ▼
     ┌──────────────────────────────────────┐
     │  Flatten Job Rows to Excel Format    │
     │  - _flatten_job_row()                │
     │  - Collect all metric columns        │
     └────────────┬─────────────────────────┘
                  │
                  ▼
     ┌──────────────────────────────────────┐
     │  Excel Writer (pandas/openpyxl/...)  │
     │  - Format headers & colors           │
     │  - Auto-size columns                 │
     │  - Write to .xlsx                    │
     └────────────┬─────────────────────────┘
                  │
                  ▼
         ┌─────────────────────────────┐
         │  Save to User-Selected      │
         │  File Path                  │
         └─────────────────────────────┘
                  │
                  ▼
         ┌─────────────────────────────┐
         │  Show Success Message       │
         │  with File Path             │
         └─────────────────────────────┘
```

---

## Testing Checklist

### Basic Functionality

- [ ] Launch app, select domain and benchmark
  - "Export Benchmark" button should be **enabled**
  - "Export Domain" button should be **enabled**

- [ ] Click "Export Benchmark"
  - Save dialog appears
  - Can save to a location
  - File is created and can be opened in Excel
  - Data appears correctly formatted

- [ ] Click "Export Domain"
  - Save dialog appears
  - Can save to a location
  - File is created with multiple tables (one per benchmark)
  - Tables are well-formatted and separated

### Edge Cases

- [ ] Select domain but no benchmark
  - "Export Benchmark" button should be **disabled**
  - "Export Domain" button should be **enabled**

- [ ] Click Export without selecting anything
  - Buttons are disabled, so not possible

- [ ] Cancel save dialog
  - No file is created
  - No error message

- [ ] Export a benchmark with no jobs
  - Error message: "No data to export"
  - No empty file is created

- [ ] Export domain with some benchmarks having no jobs
  - Only benchmarks with jobs are included
  - Title rows appear correctly

### Performance

- [ ] Export small benchmark (1-5 models)
  - Should complete in <1 second

- [ ] Export large domain (10+ benchmarks, 100+ rows)
  - Should complete in <5 seconds
  - File is readable and complete

### Dependencies

- [ ] Test with openpyxl installed
- [ ] Test with xlsxwriter only (openpyxl uninstalled)
- [ ] Test with neither installed (should show error)

---

## Dependencies

**Optional Excel Libraries** (at least one required):

1. **openpyxl** (recommended)
   ```bash
   pip install openpyxl
   ```
   - Most feature-rich
   - Supports all formatting options
   
2. **pandas** (recommended, optional)
   ```bash
   pip install pandas
   ```
   - Easier DataFrame handling
   - Works with openpyxl for best results
   
3. **xlsxwriter** (fallback)
   ```bash
   pip install xlsxwriter
   ```
   - Simpler, older alternative
   - Still produces good output

**Installation:**
```bash
# Recommended combination (best features)
pip install pandas openpyxl

# Minimal (if pandas not already needed)
pip install openpyxl

# Fallback only
pip install xlsxwriter
```

---

## Known Limitations

1. **Single Worksheet Only**
   - Multi-benchmark export uses vertical stacking in one sheet
   - Not separate sheets per benchmark (by design, for easier viewing)

2. **Column Width Cap**
   - Columns are auto-sized but capped at 50 characters
   - Very long metric names will be truncated in column width

3. **Numeric Precision**
   - Floats are rounded to 4 decimal places
   - Configurable by modifying `_flatten_job_row()`

4. **No Charts or Visualizations**
   - Export is table-only
   - Charts can be added later if needed

5. **No Filtering in Excel**
   - Data is static export, not filtered
   - Users can apply filters after opening in Excel

---

## Future Enhancements

1. **CSV Export** - Add CSV export option (simpler, universal)
2. **PDF Export** - Add PDF export with charts
3. **Column Customization** - Allow user to choose which columns to export
4. **Filtering Before Export** - Let users filter data before exporting
5. **Email Integration** - Send exported file via email
6. **Scheduled Exports** - Periodic export to cloud storage
7. **Comparison Tables** - Side-by-side comparison of model performance
8. **Charts and Graphs** - Embedded charts in Excel files

---

## Files Modified / Created

### Created

1. `agvision/core/exporters/__init__.py` - Module marker
2. `agvision/core/exporters/benchmark_exporter.py` - Core export logic

### Modified

1. `agvision/core/runners/api.py` - Added export methods
2. `agvision/ui/screens/screen_runner.py` - Added UI buttons and handlers

### Not Modified (for reference)

- `agvision/core/runners/gateway.py` - No changes needed
- `agvision/core/db/client.py` - No changes needed
- `requirements.txt` - No changes needed (openpyxl/xlsxwriter are optional)

---

## Code Quality

- **Syntax**: All files pass `python -m py_compile`
- **Imports**: All imports are properly organized
- **Type Hints**: Used throughout for clarity
- **Comments**: Detailed docstrings and inline comments
- **Error Handling**: Graceful handling of all error cases
- **Defensive**: Button state management prevents invalid operations

---

## Summary

This implementation provides a **clean, professional, and extensible** Excel export feature for benchmark results in AgVision. The code is:

- ✅ **Modular**: Export logic separate from UI
- ✅ **Flexible**: Supports multiple Excel libraries
- ✅ **Robust**: Comprehensive error handling
- ✅ **User-Friendly**: Clear messages and button state management
- ✅ **Maintainable**: Well-commented, typed, and structured
- ✅ **Extensible**: Easy to add CSV, PDF, or other formats
