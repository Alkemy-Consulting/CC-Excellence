"""Guided import: read CSV/Excel, suggest column mapping, detect frequency, check data quality."""

from __future__ import annotations

import io
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np
import pandas as pd

FREQ_LABELS = {
    "15min": "15 minutes", "30min": "30 minutes", "h": "hourly", "D": "daily",
    "W": "weekly", "MS": "monthly", "ME": "monthly",
}
SEASON_BY_FREQ = {"15min": 96, "30min": 48, "h": 24, "D": 7, "W": 52, "MS": 12, "ME": 12}


def read_table(content: bytes, filename: str, sheet: Optional[str] = None) -> pd.DataFrame:
    """Read CSV (comma, semicolon or tab separated) or Excel bytes into a DataFrame."""
    name = filename.lower()
    if name.endswith((".xlsx", ".xlsm", ".xls")):
        return pd.read_excel(io.BytesIO(content), sheet_name=sheet or 0)
    if not name.endswith((".csv", ".txt", ".tsv")):
        raise ValueError("Unsupported file type. Use .csv, .tsv, .txt, .xlsx or .xls")
    text = content.decode("utf-8-sig", errors="replace")
    first = text.splitlines()[0] if text else ""
    sep = max([",", ";", "\t"], key=first.count)
    decimal = "," if sep == ";" else "."
    df = pd.read_csv(io.StringIO(text), sep=sep, decimal=decimal)
    if df.shape[1] < 2:
        raise ValueError("The file has a single column. Check the separator (comma, semicolon or tab).")
    return df


def excel_sheets(content: bytes) -> List[str]:
    return pd.ExcelFile(io.BytesIO(content)).sheet_names


def _date_ratio(s: pd.Series) -> float:
    if pd.api.types.is_datetime64_any_dtype(s):
        return 1.0
    if pd.api.types.is_numeric_dtype(s):
        return 0.0
    parsed = pd.to_datetime(s.astype(str), errors="coerce", format="mixed", dayfirst=False)
    return float(parsed.notna().mean())


def suggest_mapping(df: pd.DataFrame) -> dict:
    """Guess the timestamp column and the numeric value columns."""
    ratios = {c: _date_ratio(df[c]) for c in df.columns}
    date_col = max(ratios, key=ratios.get) if ratios and max(ratios.values()) >= 0.9 else None
    numeric = [c for c in df.columns if c != date_col and pd.to_numeric(df[c], errors="coerce").notna().mean() >= 0.9]
    total = [c for c in numeric if "TOT" in str(c).upper()]
    return {"date_col": date_col, "value_cols": numeric, "value_col": (total or numeric or [None])[0]}


def detect_frequency(index: pd.DatetimeIndex) -> Optional[str]:
    """Return a pandas offset alias for a (possibly gappy) timestamp index."""
    index = pd.DatetimeIndex(index).sort_values().unique()
    if len(index) < 3:
        return None
    freq = pd.infer_freq(index)
    if freq:
        freq = freq.upper() if freq in ("d", "w") else freq
    else:
        step = pd.Series(index).diff().dropna().mode().iloc[0]
        freq = pd.tseries.frequencies.to_offset(step).freqstr
    aliases = {"H": "h", "T": "min", "30T": "30min", "15T": "15min", "M": "ME"}
    freq = aliases.get(freq, freq)
    return freq


def season_length(freq: Optional[str]) -> int:
    return SEASON_BY_FREQ.get((freq or "").split("-")[0], 7)


@dataclass
class QualityReport:
    rows: int
    start: Optional[str]
    end: Optional[str]
    frequency: Optional[str]
    frequency_label: str
    missing_timestamps: int
    duplicated_timestamps: int
    missing_values: int
    negative_values: int
    zero_values: int
    outliers: int
    unparsable_dates: int
    issues: List[dict] = field(default_factory=list)

    @property
    def blocking(self) -> bool:
        return any(i["level"] == "error" for i in self.issues)


def quality_report(df: pd.DataFrame, date_col: str, value_col: str) -> QualityReport:
    """Check a raw table before forecasting. Errors block, warnings are fixed automatically."""
    if date_col not in df or value_col not in df:
        raise ValueError("Pick a timestamp column and a value column that exist in the file.")
    dates = pd.to_datetime(df[date_col], errors="coerce", format="mixed")
    values = pd.to_numeric(df[value_col], errors="coerce")
    unparsable = int(dates.isna().sum())
    ok = dates.notna()
    dates, values = dates[ok], values[ok]
    issues: List[dict] = []
    freq = detect_frequency(pd.DatetimeIndex(dates)) if len(dates) >= 3 else None
    dup = int(dates.duplicated().sum())
    missing_ts = 0
    if freq:
        full = pd.date_range(dates.min(), dates.max(), freq=freq)
        missing_ts = int(len(full.difference(pd.DatetimeIndex(dates))))
    clean = values.dropna()
    q1, q3 = (clean.quantile(0.25), clean.quantile(0.75)) if len(clean) else (0, 0)
    iqr = q3 - q1
    outliers = int(((clean < q1 - 3 * iqr) | (clean > q3 + 3 * iqr)).sum()) if iqr > 0 else 0

    if unparsable:
        issues.append({"level": "warning", "code": "unparsable_dates",
                       "message": f"{unparsable} rows have a timestamp that cannot be read and will be ignored."})
    if len(dates) < 3 or freq is None:
        issues.append({"level": "error", "code": "too_short",
                       "message": "At least 3 rows with valid timestamps are needed to detect the frequency."})
    if dup:
        issues.append({"level": "warning", "code": "duplicates",
                       "message": f"{dup} duplicated timestamps: values will be summed per timestamp."})
    if missing_ts:
        issues.append({"level": "warning", "code": "gaps",
                       "message": f"{missing_ts} missing timestamps at {FREQ_LABELS.get(freq, freq)} frequency: they will be filled with 0 (closed days)."})
    if values.isna().sum():
        issues.append({"level": "warning", "code": "missing_values",
                       "message": f"{int(values.isna().sum())} empty or non-numeric values: treated as 0."})
    if (values < 0).sum():
        issues.append({"level": "error", "code": "negative",
                       "message": f"{int((values < 0).sum())} negative values: contact volumes cannot be negative."})
    if outliers:
        issues.append({"level": "info", "code": "outliers",
                       "message": f"{outliers} extreme values (beyond 3 IQR). Check for data errors or exceptional days."})
    if len(dates) and freq and len(dates) < 2 * season_length(freq):
        issues.append({"level": "warning", "code": "short_history",
                       "message": f"Only {len(dates)} points: seasonal models need at least {2 * season_length(freq)}."})

    return QualityReport(
        rows=int(len(df)), start=str(dates.min()) if len(dates) else None, end=str(dates.max()) if len(dates) else None,
        frequency=freq, frequency_label=FREQ_LABELS.get(freq or "", freq or "unknown"),
        missing_timestamps=missing_ts, duplicated_timestamps=dup, missing_values=int(values.isna().sum()),
        negative_values=int((values < 0).sum()), zero_values=int((values == 0).sum()), outliers=outliers,
        unparsable_dates=unparsable, issues=issues,
    )


def prepare_series(df: pd.DataFrame, date_col: str, value_col: str, freq: Optional[str] = None) -> pd.Series:
    """Return a regular, sorted, non-negative series indexed by timestamp (gaps filled with 0)."""
    dates = pd.to_datetime(df[date_col], errors="coerce", format="mixed")
    values = pd.to_numeric(df[value_col], errors="coerce").fillna(0)
    s = pd.Series(values.to_numpy(dtype=float), index=dates)[dates.notna().to_numpy()]
    s = s.groupby(level=0).sum().sort_index()
    if (s < 0).any():
        raise ValueError("Negative values are not allowed.")
    freq = freq or detect_frequency(s.index)
    if not freq:
        raise ValueError("Cannot detect a regular frequency: provide at least 3 timestamps.")
    regular = s.asfreq(freq, fill_value=0.0)
    if not s.index.isin(regular.index).all():
        raise ValueError("Some timestamps fall outside the detected frequency grid.")
    s = regular
    s.index.name = "ds"
    s.name = "y"
    return s
