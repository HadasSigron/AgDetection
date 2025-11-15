"""
Export benchmark evaluation results to Excel files.

Exports latest-per-model results for:
1. Current benchmark (single table)
2. All benchmarks in a domain+task (multiple tables, one per benchmark)
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

# Try to import pandas + openpyxl first (more feature-rich)
try:
    import pandas as pd
    HAS_PANDAS = True
except ImportError:
    HAS_PANDAS = False

try:
    import openpyxl
    from openpyxl.styles import Font, PatternFill, Alignment
    from openpyxl.utils import get_column_letter
    HAS_OPENPYXL = True
except ImportError:
    HAS_OPENPYXL = False

# Fallback to xlsxwriter if openpyxl not available
try:
    import xlsxwriter
    HAS_XLSXWRITER = True
except ImportError:
    HAS_XLSXWRITER = False


def _flatten_job_row(
    job_row: Dict[str, Any],
    benchmark_info: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Flatten a job row (from list_latest_job_per_model_for_benchmark) into a dict suitable for tabular export.

    Args:
        job_row: Single job record from DB (has model_id, model_name, created_at, metrics, etc.)
        benchmark_info: Benchmark metadata (id, name, domain, task)

    Returns:
        Flat dict with columns: benchmark_id, benchmark_name, domain, task, model_id, model_name,
        model_format, model_arch, date, duration, and all metric columns (mAP, AP, AR, etc.)
    """
    # Extract benchmark info
    bench_id = benchmark_info.get("id") or ""
    bench_name = benchmark_info.get("name") or ""
    domain = benchmark_info.get("domain") or ""
    task = benchmark_info.get("task") or ""

    # Extract model info
    model_id = job_row.get("model_id") or ""
    model_name = (
        job_row.get("model_name")
        or job_row.get("model_label")
        or job_row.get("model")
        or ""
    )
    model_format = job_row.get("model_format") or job_row.get("format") or ""
    model_arch = job_row.get("model_arch") or job_row.get("arch") or ""

    # Extract timestamp
    completed_at = job_row.get("completed_at") or job_row.get("started_at") or job_row.get("created_at")
    date_str = _format_timestamp(completed_at)

    # Extract duration (seconds)
    duration = job_row.get("duration")
    if duration is None:
        started = job_row.get("started_at")
        completed = job_row.get("completed_at")
        if started and completed:
            duration = _seconds_between(started, completed)
    duration_str = _format_duration(duration)

    # Build base row
    row = {
        "Benchmark ID": bench_id,
        "Benchmark": bench_name,
        "Domain": domain,
        "Task": task,
        "Model ID": model_id,
        "Model Name": model_name,
        "Format": model_format,
        "Architecture": model_arch,
        "Date": date_str,
        "Duration (s)": duration_str,
    }

    # Add all metrics (dynamic, future-proof)
    metrics = job_row.get("metrics") or {}
    if isinstance(metrics, str):
        try:
            metrics = json.loads(metrics)
        except Exception:
            metrics = {}

    for key, value in metrics.items():
        if isinstance(value, (int, float)):
            row[key] = round(value, 4) if isinstance(value, float) else value
        else:
            row[key] = str(value)

    return row


def _format_timestamp(ts: Any) -> str:
    """Format a timestamp (ISO string or datetime obj) as 'YYYY-MM-DD HH:MM:SS'."""
    if not ts:
        return "-"
    try:
        if isinstance(ts, str):
            dt = datetime.fromisoformat(ts)
        elif hasattr(ts, "strftime"):
            dt = ts
        else:
            return str(ts)
        return dt.strftime("%Y-%m-%d %H:%M:%S")
    except Exception:
        return str(ts)


def _format_duration(dur: Any) -> str:
    """Format duration (seconds) as a readable string, or '-' if missing."""
    if dur is None:
        return "-"
    try:
        s = float(dur)
        return f"{s:.1f}"
    except Exception:
        return str(dur)


def _seconds_between(started: Any, completed: Any) -> Optional[float]:
    """Compute seconds between two timestamps."""
    try:
        if isinstance(started, str):
            started = datetime.fromisoformat(started)
        if isinstance(completed, str):
            completed = datetime.fromisoformat(completed)
        delta = completed - started
        return max(0.0, delta.total_seconds())
    except Exception:
        return None


def export_current_benchmark_to_excel(
    output_path: Path,
    benchmark_info: Dict[str, Any],
    job_rows: List[Dict[str, Any]],
) -> None:
    """
    Export a single benchmark's latest-per-model results to an Excel file.

    Args:
        output_path: Path where to save the .xlsx file
        benchmark_info: Benchmark metadata (id, name, domain, task)
        job_rows: List of job records (from list_latest_job_per_model_for_benchmark)

    Raises:
        RuntimeError: If no Excel library is available or export fails
    """
    if not job_rows:
        raise ValueError("No rows to export (empty job list)")

    # Flatten each row
    flat_rows = [_flatten_job_row(row, benchmark_info) for row in job_rows]

    # Collect all column names (preserve order: standard cols first, then metrics)
    standard_cols = [
        "Benchmark ID", "Benchmark", "Domain", "Task",
        "Model ID", "Model Name", "Format", "Architecture",
        "Date", "Duration (s)",
    ]
    metric_cols = sorted(set(k for row in flat_rows for k in row.keys() if k not in standard_cols))
    all_cols = standard_cols + metric_cols

    # Use pandas + openpyxl if available (best formatting + features)
    if HAS_PANDAS and HAS_OPENPYXL:
        _export_pandas_openpyxl_single(output_path, all_cols, flat_rows)
    elif HAS_OPENPYXL:
        _export_openpyxl_single(output_path, all_cols, flat_rows)
    elif HAS_XLSXWRITER:
        _export_xlsxwriter_single(output_path, all_cols, flat_rows)
    else:
        raise RuntimeError(
            "No Excel export library available. Please install openpyxl or xlsxwriter.\n"
            "  pip install openpyxl  # recommended\n"
            "  pip install xlsxwriter  # alternative"
        )


def export_all_benchmarks_in_domain_to_excel(
    output_path: Path,
    benchmarks_with_jobs: List[tuple[Dict[str, Any], List[Dict[str, Any]]]],
) -> None:
    """
    Export multiple benchmarks (all in a domain+task) to a single Excel file with stacked tables.

    Args:
        output_path: Path where to save the .xlsx file
        benchmarks_with_jobs: List of (benchmark_info, job_rows) tuples

    Raises:
        RuntimeError: If no Excel library is available or export fails
    """
    if not benchmarks_with_jobs:
        raise ValueError("No benchmarks to export (empty list)")

    # Filter out empty benchmarks
    benchmarks_with_jobs = [
        (b, rows) for b, rows in benchmarks_with_jobs if rows
    ]

    if not benchmarks_with_jobs:
        raise ValueError("No benchmarks with data to export (all are empty)")

    if HAS_PANDAS and HAS_OPENPYXL:
        _export_pandas_openpyxl_multi(output_path, benchmarks_with_jobs)
    elif HAS_OPENPYXL:
        _export_openpyxl_multi(output_path, benchmarks_with_jobs)
    elif HAS_XLSXWRITER:
        _export_xlsxwriter_multi(output_path, benchmarks_with_jobs)
    else:
        raise RuntimeError(
            "No Excel export library available. Please install openpyxl or xlsxwriter.\n"
            "  pip install openpyxl  # recommended\n"
            "  pip install xlsxwriter  # alternative"
        )


# ==================== Implementation: Pandas + openpyxl (preferred) ====================


def _export_pandas_openpyxl_single(
    output_path: Path,
    columns: List[str],
    rows: List[Dict[str, Any]],
) -> None:
    """Export single benchmark using pandas DataFrame + openpyxl formatting."""
    df = pd.DataFrame(rows, columns=columns)

    # Write to Excel with openpyxl engine
    with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
        df.to_excel(writer, sheet_name="Results", index=False)

        # Get the workbook and worksheet for additional formatting
        workbook = writer.book
        worksheet = writer.sheets["Results"]

        # Format header row (bold + light blue background)
        header_fill = PatternFill(start_color="D9E8F5", end_color="D9E8F5", fill_type="solid")
        header_font = Font(bold=True)
        for cell in worksheet[1]:
            cell.fill = header_fill
            cell.font = header_font
            cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)

        # Auto-size columns
        for column in worksheet.columns:
            max_length = 0
            column_letter = get_column_letter(column[0].column)
            for cell in column:
                try:
                    if len(str(cell.value or "")) > max_length:
                        max_length = len(str(cell.value or ""))
                except Exception:
                    pass
            adjusted_width = min(max_length + 2, 50)  # Cap at 50
            worksheet.column_dimensions[column_letter].width = adjusted_width

        # Freeze header row
        worksheet.freeze_panes = "A2"

    output_path.parent.mkdir(parents=True, exist_ok=True)


def _export_pandas_openpyxl_multi(
    output_path: Path,
    benchmarks_with_jobs: List[tuple[Dict[str, Any], List[Dict[str, Any]]]],
) -> None:
    """Export multiple benchmarks using pandas + openpyxl with stacked tables."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
        workbook = writer.book
        worksheet = workbook.create_sheet("Results", 0)

        current_row = 1
        header_fill = PatternFill(start_color="D9E8F5", end_color="D9E8F5", fill_type="solid")
        header_font = Font(bold=True, size=11)
        title_font = Font(bold=True, size=12)
        title_fill = PatternFill(start_color="E7F0F7", end_color="E7F0F7", fill_type="solid")

        for bench_info, job_rows in benchmarks_with_jobs:
            # Title row: "Benchmark: <name> (domain=<domain>, task=<task>)"
            bench_name = bench_info.get("name") or "—"
            bench_domain = bench_info.get("domain") or "—"
            bench_task = bench_info.get("task") or "—"
            title = f"Benchmark: {bench_name} (domain={bench_domain}, task={bench_task})"

            ws_title_cell = worksheet.cell(row=current_row, column=1, value=title)
            ws_title_cell.font = title_font
            ws_title_cell.fill = title_fill
            current_row += 1

            # Flatten rows
            flat_rows = [_flatten_job_row(row, bench_info) for row in job_rows]

            # Collect columns (standard + metrics)
            standard_cols = [
                "Benchmark ID", "Benchmark", "Domain", "Task",
                "Model ID", "Model Name", "Format", "Architecture",
                "Date", "Duration (s)",
            ]
            metric_cols = sorted(set(k for row in flat_rows for k in row.keys() if k not in standard_cols))
            all_cols = standard_cols + metric_cols

            # Write header row
            for col_idx, col_name in enumerate(all_cols, start=1):
                header_cell = worksheet.cell(row=current_row, column=col_idx, value=col_name)
                header_cell.fill = header_fill
                header_cell.font = header_font
                header_cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
            current_row += 1

            # Write data rows
            for row_data in flat_rows:
                for col_idx, col_name in enumerate(all_cols, start=1):
                    value = row_data.get(col_name, "")
                    worksheet.cell(row=current_row, column=col_idx, value=value)
                current_row += 1

            # Add blank row between benchmarks
            current_row += 2

        # Auto-size columns
        for column in worksheet.columns:
            max_length = 0
            column_letter = get_column_letter(column[0].column)
            for cell in column:
                try:
                    if len(str(cell.value or "")) > max_length:
                        max_length = len(str(cell.value or ""))
                except Exception:
                    pass
            adjusted_width = min(max_length + 2, 50)
            worksheet.column_dimensions[column_letter].width = adjusted_width

        # Remove default blank sheet if it exists
        if "Sheet" in workbook.sheetnames:
            workbook.remove(workbook["Sheet"])

    return


# ==================== Implementation: openpyxl only (fallback 1) ====================


def _export_openpyxl_single(
    output_path: Path,
    columns: List[str],
    rows: List[Dict[str, Any]],
) -> None:
    """Export single benchmark using openpyxl (no pandas)."""
    from openpyxl import Workbook

    output_path.parent.mkdir(parents=True, exist_ok=True)

    wb = Workbook()
    ws = wb.active
    ws.title = "Results"

    # Write header
    for col_idx, col_name in enumerate(columns, start=1):
        cell = ws.cell(row=1, column=col_idx, value=col_name)
        cell.fill = PatternFill(start_color="D9E8F5", end_color="D9E8F5", fill_type="solid")
        cell.font = Font(bold=True)
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)

    # Write data
    for row_idx, row_data in enumerate(rows, start=2):
        for col_idx, col_name in enumerate(columns, start=1):
            value = row_data.get(col_name, "")
            ws.cell(row=row_idx, column=col_idx, value=value)

    # Auto-size columns
    for col_idx, col_name in enumerate(columns, start=1):
        col_letter = get_column_letter(col_idx)
        max_len = len(str(col_name)) + 2
        for row_idx in range(2, len(rows) + 2):
            cell = ws.cell(row=row_idx, column=col_idx)
            try:
                max_len = max(max_len, len(str(cell.value or "")))
            except Exception:
                pass
        ws.column_dimensions[col_letter].width = min(max_len, 50)

    # Freeze header
    ws.freeze_panes = "A2"

    wb.save(output_path)


def _export_openpyxl_multi(
    output_path: Path,
    benchmarks_with_jobs: List[tuple[Dict[str, Any], List[Dict[str, Any]]]],
) -> None:
    """Export multiple benchmarks using openpyxl with stacked tables."""
    from openpyxl import Workbook

    output_path.parent.mkdir(parents=True, exist_ok=True)

    wb = Workbook()
    ws = wb.active
    ws.title = "Results"

    current_row = 1
    header_fill = PatternFill(start_color="D9E8F5", end_color="D9E8F5", fill_type="solid")
    header_font = Font(bold=True, size=11)
    title_font = Font(bold=True, size=12)
    title_fill = PatternFill(start_color="E7F0F7", end_color="E7F0F7", fill_type="solid")

    for bench_info, job_rows in benchmarks_with_jobs:
        # Title row
        bench_name = bench_info.get("name") or "—"
        bench_domain = bench_info.get("domain") or "—"
        bench_task = bench_info.get("task") or "—"
        title = f"Benchmark: {bench_name} (domain={bench_domain}, task={bench_task})"

        ws_title = ws.cell(row=current_row, column=1, value=title)
        ws_title.font = title_font
        ws_title.fill = title_fill
        current_row += 1

        # Flatten rows
        flat_rows = [_flatten_job_row(row, bench_info) for row in job_rows]

        # Columns
        standard_cols = [
            "Benchmark ID", "Benchmark", "Domain", "Task",
            "Model ID", "Model Name", "Format", "Architecture",
            "Date", "Duration (s)",
        ]
        metric_cols = sorted(set(k for row in flat_rows for k in row.keys() if k not in standard_cols))
        all_cols = standard_cols + metric_cols

        # Header
        for col_idx, col_name in enumerate(all_cols, start=1):
            cell = ws.cell(row=current_row, column=col_idx, value=col_name)
            cell.fill = header_fill
            cell.font = header_font
            cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        current_row += 1

        # Data
        for row_data in flat_rows:
            for col_idx, col_name in enumerate(all_cols, start=1):
                value = row_data.get(col_name, "")
                ws.cell(row=current_row, column=col_idx, value=value)
            current_row += 1

        current_row += 2

    # Auto-size columns
    for col_idx in range(1, 50):
        col_letter = get_column_letter(col_idx)
        if not any(ws.cell(row=1, column=col_idx).value for row in range(1, current_row)):
            continue
        max_len = 10
        for row_idx in range(1, current_row):
            cell = ws.cell(row=row_idx, column=col_idx)
            try:
                max_len = max(max_len, len(str(cell.value or "")))
            except Exception:
                pass
        ws.column_dimensions[col_letter].width = min(max_len + 2, 50)

    wb.save(output_path)


# ==================== Implementation: xlsxwriter (fallback 2) ====================


def _export_xlsxwriter_single(
    output_path: Path,
    columns: List[str],
    rows: List[Dict[str, Any]],
) -> None:
    """Export single benchmark using xlsxwriter."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    workbook = xlsxwriter.Workbook(str(output_path))
    worksheet = workbook.add_worksheet("Results")

    # Formats
    header_format = workbook.add_format({
        "bold": True,
        "bg_color": "#D9E8F5",
        "border": 1,
        "align": "center",
        "valign": "vcenter",
        "text_wrap": True,
    })
    data_format = workbook.add_format({"border": 1})
    num_format = workbook.add_format({"num_format": "0.00", "border": 1})

    # Write header
    for col_idx, col_name in enumerate(columns):
        worksheet.write(0, col_idx, col_name, header_format)

    # Write data
    for row_idx, row_data in enumerate(rows, start=1):
        for col_idx, col_name in enumerate(columns):
            value = row_data.get(col_name, "")
            if isinstance(value, float):
                worksheet.write_number(row_idx, col_idx, value, num_format)
            else:
                worksheet.write(row_idx, col_idx, str(value), data_format)

    # Auto-size columns
    for col_idx, col_name in enumerate(columns):
        max_len = len(str(col_name)) + 2
        for row_data in rows:
            max_len = max(max_len, len(str(row_data.get(col_name, ""))))
        worksheet.set_column(col_idx, col_idx, min(max_len, 50))

    # Freeze header
    worksheet.freeze_panes(1, 0)

    workbook.close()


def _export_xlsxwriter_multi(
    output_path: Path,
    benchmarks_with_jobs: List[tuple[Dict[str, Any], List[Dict[str, Any]]]],
) -> None:
    """Export multiple benchmarks using xlsxwriter with stacked tables."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    workbook = xlsxwriter.Workbook(str(output_path))
    worksheet = workbook.add_worksheet("Results")

    # Formats
    header_format = workbook.add_format({
        "bold": True,
        "bg_color": "#D9E8F5",
        "border": 1,
        "align": "center",
        "valign": "vcenter",
        "text_wrap": True,
    })
    title_format = workbook.add_format({
        "bold": True,
        "font_size": 12,
        "bg_color": "#E7F0F7",
        "border": 1,
    })
    data_format = workbook.add_format({"border": 1})
    num_format = workbook.add_format({"num_format": "0.00", "border": 1})

    current_row = 0

    for bench_info, job_rows in benchmarks_with_jobs:
        # Title row
        bench_name = bench_info.get("name") or "—"
        bench_domain = bench_info.get("domain") or "—"
        bench_task = bench_info.get("task") or "—"
        title = f"Benchmark: {bench_name} (domain={bench_domain}, task={bench_task})"

        worksheet.write(current_row, 0, title, title_format)
        current_row += 1

        # Flatten rows
        flat_rows = [_flatten_job_row(row, bench_info) for row in job_rows]

        # Columns
        standard_cols = [
            "Benchmark ID", "Benchmark", "Domain", "Task",
            "Model ID", "Model Name", "Format", "Architecture",
            "Date", "Duration (s)",
        ]
        metric_cols = sorted(set(k for row in flat_rows for k in row.keys() if k not in standard_cols))
        all_cols = standard_cols + metric_cols

        # Header
        for col_idx, col_name in enumerate(all_cols):
            worksheet.write(current_row, col_idx, col_name, header_format)
        current_row += 1

        # Data
        for row_data in flat_rows:
            for col_idx, col_name in enumerate(all_cols):
                value = row_data.get(col_name, "")
                if isinstance(value, float):
                    worksheet.write_number(current_row, col_idx, value, num_format)
                else:
                    worksheet.write(current_row, col_idx, str(value), data_format)
            current_row += 1

        current_row += 2

    # Auto-size columns
    for col_idx, col_name in enumerate([
        "Benchmark ID", "Benchmark", "Domain", "Task",
        "Model ID", "Model Name", "Format", "Architecture",
        "Date", "Duration (s)",
    ] + sorted(set(k for b, rows in benchmarks_with_jobs for row in rows for k in (row.get("metrics") or {}).keys()))):
        max_len = len(str(col_name)) + 2
        worksheet.set_column(col_idx, col_idx, min(max_len, 50))

    workbook.close()
