from __future__ import annotations

import io
from pathlib import Path
from typing import Dict, List, Optional, Tuple

try:
    import arff  # type: ignore
except ImportError:
    arff = None
import pandas as pd
from scipy.io import arff as scipy_arff

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

BUILTIN_DATASETS: Dict[str, Tuple[str, Optional[str]]] = {
    "Iris": ("iris.csv", "Species"),
    "Cars": ("cars.csv", "Origin"),
    "Absenteeism at Work": ("Absenteeism_at_work.csv", "RiskSegment"),
    "E. coli": ("ecoli.csv", "class"),
    "Breast Cancer": ("breast.csv", "diagnosis"),
    "Horse Colic": ("horse-colic.csv", "outcome"),
    "Iris (Numeric)": ("IRIS_1.csv", "species"),
    "Hepatitis": ("hepatitis.csv", "class"),
    "Heart Disease": ("heart.csv", "output"),
}


def load_builtin_dataset(name: str) -> Tuple[pd.DataFrame, str, Optional[str]]:
    """Load one of the predefined datasets from clustering_lab/data/."""
    if name not in BUILTIN_DATASETS:
        raise ValueError(f"Unknown built-in dataset: {name}")
    filename, default_target = BUILTIN_DATASETS[name]
    path = DATA_DIR / filename
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found at {path}")
    sep = ";" if filename == "Absenteeism_at_work.csv" else ","
    na_vals = ["?", "NA", "nan", "NULL", "null"]
    try:
        df = pd.read_csv(path, sep=sep, na_values=na_vals)
        if df.shape[1] == 1:
            df = pd.read_csv(path, sep=",", na_values=na_vals)
    except Exception:
        df = pd.read_csv(path, na_values=na_vals)
    target = default_target if default_target in df.columns else None
    return df, filename, target


def load_uploaded_file(uploaded_file) -> Tuple[pd.DataFrame, str]:
    """Load CSV, Excel (.xlsx/.xls), or ARFF file from Streamlit uploader."""
    filename: str = uploaded_file.name
    lower = filename.lower()

    if lower.endswith(".csv"):
        raw_bytes = uploaded_file.getvalue()
        text = raw_bytes.decode("utf-8", errors="replace")
        first_line = text.splitlines()[0] if text.splitlines() else ""
        sep = ";" if ";" in first_line and "," not in first_line else ","
        df = pd.read_csv(io.StringIO(text), sep=sep, na_values=["?", "NA", "nan", "NULL", "null"])
        return df, filename

    if lower.endswith(".xlsx") or lower.endswith(".xls"):
        df = pd.read_excel(uploaded_file)
        return df, filename

    if lower.endswith(".arff"):
        raw_text = uploaded_file.getvalue().decode("utf-8", errors="replace")
        if arff is not None:
            parsed = arff.loads(raw_text)
            raw_names = [str(attr[0]).strip() for attr in parsed["attributes"]]
            raw_rows = parsed["data"]
        else:
            data_arr, meta = scipy_arff.loadarff(io.StringIO(raw_text))
            raw_names = [str(name).strip() for name in meta.names()]
            raw_rows = [
                [v.decode("utf-8", errors="replace") if isinstance(v, (bytes, bytearray)) else v for v in row]
                for row in data_arr
            ]
        seen: Dict[str, int] = {}
        cols: List[str] = []
        for raw_name in raw_names:
            base = raw_name or f"col_{len(cols) + 1}"
            cnt = seen.get(base, 0)
            seen[base] = cnt + 1
            cols.append(base if cnt == 0 else f"{base}_{cnt + 1}")
        df = pd.DataFrame(raw_rows, columns=cols)
        for col in df.columns:
            try:
                df[col] = pd.to_numeric(df[col])
            except (ValueError, TypeError):
                pass
        return df, filename

    raise ValueError("Unsupported file format. Please upload CSV, XLSX, or ARFF.")


def inspect_dataframe(df: pd.DataFrame) -> Dict[str, object]:
    """Return schema, missing counts, duplicate count, and descriptive statistics."""
    numeric_cols: List[str] = df.select_dtypes(include=["number"]).columns.tolist()
    categorical_cols: List[str] = [c for c in df.columns if c not in numeric_cols]

    schema_df = pd.DataFrame(
        {
            "Column": df.columns,
            "Dtype": [str(df[c].dtype) for c in df.columns],
            "Kind": ["Numeric" if c in numeric_cols else "Categorical" for c in df.columns],
            "Missing": [int(df[c].isna().sum()) for c in df.columns],
            "Unique": [int(df[c].nunique(dropna=True)) for c in df.columns],
        }
    )

    stats_df = df[numeric_cols].describe().T.round(4) if numeric_cols else pd.DataFrame()
    return {
        "rows": len(df),
        "cols": df.shape[1],
        "missing_total": int(df.isna().sum().sum()),
        "duplicates": int(df.duplicated().sum()),
        "numeric_cols": numeric_cols,
        "categorical_cols": categorical_cols,
        "schema_df": schema_df,
        "stats_df": stats_df,
    }
