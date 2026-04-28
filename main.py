"""
Student Performance Statistical Analysis — student-mat.csv
Beginner-friendly modular script: loads data, explores it, fills missing values,
adds derived columns, groups results, computes statistics manually and with pandas,
and writes a text report.
"""

from __future__ import annotations

import io
from typing import Any, Dict, List, Set, Tuple

import pandas as pd

from manual_stats import (
    is_missing,
    manual_mean,
    manual_median,
    manual_min_max,
    manual_mode,
    pandas_stats_compare,
    recursive_length,
    recursive_sum,
)

# Default path to the Portuguese student Math grades dataset (semicolon-separated).
DATA_FILE = "student-mat.csv"
REPORT_FILE = "student_performance_analysis_report.txt"


# ---------------------------------------------------------------------------
# 1) File handling — read CSV with explicit exception types
# ---------------------------------------------------------------------------


def load_student_data(csv_path: str) -> pd.DataFrame:
    """
    Load the dataset using pandas with try / except.
    Raises SystemExit after printing a clear message on failure.
    """
    try:
        frame = pd.read_csv(csv_path, sep=";")
        return frame
    except FileNotFoundError:
        print(f"Error: file not found — check path: {csv_path}")
        raise SystemExit(1) from None
    except PermissionError:
        print(f"Error: permission denied when reading: {csv_path}")
        raise SystemExit(1) from None
    except Exception as exc:
        print(f"Error: could not read CSV — {type(exc).__name__}: {exc}")
        raise SystemExit(1) from None


# ---------------------------------------------------------------------------
# 2) Data exploration — head, tail, info, at-risk students
# ---------------------------------------------------------------------------


def print_dataframe_preview(df: pd.DataFrame) -> str:
    """Show first 10 rows, last 5 rows, and DataFrame info; return same as text for the report."""
    buf = io.StringIO()
    buf.write("=== First 10 rows ===\n")
    buf.write(df.head(10).to_string())
    buf.write("\n\n=== Last 5 rows ===\n")
    buf.write(df.tail(5).to_string())
    buf.write("\n\n=== DataFrame info ===\n")
    df.info(buf=buf)
    text = buf.getvalue()
    print(text)
    return text


def print_at_risk_students(df: pd.DataFrame) -> str:
    """
    Use a for-loop and relational operators to list students with G3 < 10 OR absences > 10.
    """
    lines: List[str] = []
    lines.append("Students with G3 < 10 OR absences > 10 (manual loop):")
    count = 0
    for _idx, row in df.iterrows():
        g3 = row["G3"]
        absences = row["absences"]
        if (g3 < 10) or (absences > 10):
            count += 1
            lines.append(
                f"  index={_idx} school={row['school']} sex={row['sex']} "
                f"G3={g3} absences={absences}"
            )
    lines.append(f"Total matching rows: {count}")
    block = "\n".join(lines)
    print(block)
    return block


# ---------------------------------------------------------------------------
# 3) Missing values — detect and fill with manual mean / median (loops + functions)
# ---------------------------------------------------------------------------


def detect_missing_summary(df: pd.DataFrame) -> Tuple[pd.Series, str]:
    """Count missing values per column using pandas detection."""
    counts = df.isnull().sum()
    lines = ["Missing values per column:"]
    for col in df.columns:
        lines.append(f"  {col}: {int(counts[col])}")
    lines.append(f"Total missing cells: {int(counts.sum())}")
    text = "\n".join(lines)
    print(text)
    return counts, text


def fill_numeric_column_with_manual_mean(series: pd.Series) -> pd.Series:
    """Fill NaNs in a numeric column using the manual mean (for-loop based)."""
    values = series.tolist()
    m = manual_mean(values)
    filled: List[Any] = []
    for v in values:
        if is_missing(v):
            filled.append(m)
        else:
            filled.append(v)
    return pd.Series(filled, index=series.index)


def fill_numeric_column_with_manual_median(series: pd.Series) -> pd.Series:
    """Fill NaNs using the manual median implementation."""
    values = series.tolist()
    med = manual_median(values)
    filled: List[Any] = []
    for v in values:
        if is_missing(v):
            filled.append(med)
        else:
            filled.append(v)
    return pd.Series(filled, index=series.index)


def fill_missing_values_in_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """
    For numeric columns that contain NaN, fill using manually computed mean or median.
    Alternates: first numeric column uses mean, next uses median, and so on.
    """
    out = df.copy()
    numeric_cols = [c for c in out.columns if pd.api.types.is_numeric_dtype(out[c])]
    use_mean = True
    for col in numeric_cols:
        if out[col].isnull().any():
            if use_mean:
                out[col] = fill_numeric_column_with_manual_mean(out[col])
            else:
                out[col] = fill_numeric_column_with_manual_median(out[col])
            use_mean = not use_mean
    return out


def demonstrate_fill_on_sample_frame() -> str:
    """
    The real student-mat file often has no NaNs; this builds a tiny frame to show
    mean/median filling with the same manual functions.
    """
    sample = pd.DataFrame(
        {
            "score_a": [10.0, float("nan"), 14.0, 12.0],
            "score_b": [3.0, 5.0, float("nan"), 1.0],
        }
    )
    lines = ["Demonstration DataFrame with missing numeric values:", sample.to_string()]
    mean_a = manual_mean(sample["score_a"].tolist())
    med_b = manual_median(sample["score_b"].tolist())
    lines.append(f"Manual 6mean of score_a (used for fill): {mean_a:.4f}")
    lines.append(f"Manual median of score_b (used for fill): {med_b:.4f}")
    filled_a = fill_numeric_column_with_manual_mean(sample["score_a"])
    filled_b = fill_numeric_column_with_manual_median(sample["score_b"])
    lines.append("After fill:")
    lines.append(pd.DataFrame({"score_a": filled_a, "score_b": filled_b}).to_string())
    text = "\n".join(lines)
    print(text)
    return text


# ---------------------------------------------------------------------------
# 4) New columns — efficiency, improvement, family support score
# ---------------------------------------------------------------------------


def study_efficiency(g3: float, studytime: float) -> float:
    """G3 / studytime with safe handling when studytime is 0."""
    if studytime == 0:
        return 0.0
    return float(g3) / float(studytime)


def family_support_score_row(row: pd.Series) -> int:
    """
    Combine famsup, schoolsup, and famrel using if / elif / else (spec requirement).
    Higher means stronger recorded support / relationship quality.
    """
    famsup = str(row["famsup"]).lower()
    schoolsup = str(row["schoolsup"]).lower()
    famrel = int(row["famrel"])
    if famsup == "yes" and schoolsup == "yes" and famrel >= 4:
        return 5
    elif famsup == "yes" or famrel >= 5:
        return 4
    elif schoolsup == "yes" or famrel == 4:
        return 3
    elif famrel <= 2:
        return 1
    else:
        return 2


def add_derived_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Add StudyEfficiency, GradeImprovement, FamilySupportScore."""
    out = df.copy()
    eff: List[float] = []
    for _i, row in out.iterrows():
        eff.append(study_efficiency(float(row["G3"]), float(row["studytime"])))
    out["StudyEfficiency"] = eff
    out["GradeImprovement"] = out["G3"] - out["G1"]
    fss: List[int] = []
    for _i, row in out.iterrows():
        fss.append(family_support_score_row(row))
    out["FamilySupportScore"] = fss
    return out


# ---------------------------------------------------------------------------
# 5) Parental education — categories and average G3 comparison (logical operators)
# ---------------------------------------------------------------------------


def categorize_education_level(level: int) -> str:
    """Map Medu / Fedu (0–4) to Low / Medium / High using if / elif."""
    if level <= 2:
        return "Low"
    elif level == 3:
        return "Medium"
    else:
        return "High"


def add_parent_education_categories(df: pd.DataFrame) -> pd.DataFrame:
    """Add Medu_cat and Fedu_cat string columns."""
    out = df.copy()
    medu_cats: List[str] = []
    fedu_cats: List[str] = []
    for _i, row in out.iterrows():
        medu_cats.append(categorize_education_level(int(row["Medu"])))
        fedu_cats.append(categorize_education_level(int(row["Fedu"])))
    out["Medu_cat"] = medu_cats
    out["Fedu_cat"] = fedu_cats
    return out


def average_g3_by_parent_edu_category(
    df: pd.DataFrame, column_name: str, label: str
) -> Tuple[Dict[str, float], str]:
    """
    Average G3 per Low/Medium/High education category for Medu_cat or Fedu_cat.
    Uses logical operators to describe how averages relate across categories.
    """
    buckets: Dict[str, List[float]] = {"Low": [], "Medium": [], "High": []}
    for _i, row in df.iterrows():
        cat = str(row[column_name])
        buckets[cat].append(float(row["G3"]))
    avgs: Dict[str, float] = {}
    for cat, vals in buckets.items():
        avgs[cat] = manual_mean(vals) if len(vals) > 0 else 0.0
    low = avgs["Low"]
    med = avgs["Medium"]
    high = avgs["High"]
    lines = [
        f"Average G3 by {label} ({column_name}, manual mean):",
        f"  Low={low:.3f} Medium={med:.3f} High={high:.3f}",
    ]
    if (low < med) and (med < high):
        lines.append("Logical check: Low < Medium < High is True (strict increase).")
    elif (low <= med) and (med <= high):
        lines.append("Logical check: averages are non-decreasing from Low to High.")
    else:
        lines.append("Logical check: ordering is mixed (not strictly monotonic).")
    text = "\n".join(lines)
    print(text)
    return avgs, text


def format_derived_columns_preview(df: pd.DataFrame) -> str:
    """Short table of new columns for the written report."""
    cols = [
        "school",
        "G1",
        "G3",
        "studytime",
        "Medu_cat",
        "Fedu_cat",
        "StudyEfficiency",
        "GradeImprovement",
        "FamilySupportScore",
    ]
    existing = [c for c in cols if c in df.columns]
    preview = df[existing].head(8).to_string()
    text = "Preview of derived columns (first 8 rows):\n" + preview
    print(text)
    return text


# ---------------------------------------------------------------------------
# 6) Grade distribution — list conversion and manual frequency counts
# ---------------------------------------------------------------------------


def grade_category(g3: float) -> str:
    """Fail / Pass / Good bins for 0–20 scale."""
    if g3 < 10:
        return "Fail"
    elif g3 < 15:
        return "Pass"
    else:
        return "Good"


def manual_grade_distribution(g3_list: List[float]) -> Tuple[Dict[str, int], str]:
    """Count Fail / Pass / Good using loops and conditions only."""
    freq: Dict[str, int] = {"Fail": 0, "Pass": 0, "Good": 0}
    for g in g3_list:
        cat = grade_category(float(g))
        freq[cat] = freq.get(cat, 0) + 1
    lines = ["Manual grade counts (G3 list length = %d):" % len(g3_list)]
    for k in ("Fail", "Pass", "Good"):
        lines.append(f"  {k}: {freq[k]}")
    text = "\n".join(lines)
    print(text)
    return freq, text


# ---------------------------------------------------------------------------
# 7) Grouping — filter() / map() and manual dictionaries
# ---------------------------------------------------------------------------


def school_group_filter_and_map(df: pd.DataFrame) -> Tuple[Dict[str, List[str]], str]:
    """
    Use filter() and map() to group rows by school code (GP / MS).
    Each row dict includes _idx from the DataFrame index for stable ids.
    """
    records: List[Dict[str, Any]] = []
    for idx, row in df.iterrows():
        rec = row.to_dict()
        rec["_idx"] = idx
        records.append(rec)

    schools: Set[str] = set(df["school"].tolist())
    result: Dict[str, List[str]] = {}
    for sch in schools:
        only_this_school = list(filter(lambda r, s=sch: r["school"] == s, records))
        ids = list(map(lambda r: str(r["_idx"]), only_this_school))
        result[sch] = ids
    lines = ["School grouping via filter() and map() (row index labels):"]
    for sch, ids in result.items():
        sample = ids[:3] if len(ids) >= 3 else ids
        lines.append(f"  {sch}: {len(ids)} students; sample ids {sample}")
    text = "\n".join(lines)
    print(text)
    return result, text


def school_group_manual_dict(df: pd.DataFrame) -> Tuple[Dict[str, List[Dict[str, Any]]], str]:
    """Manual grouping using a dictionary and for-loops (no filter/map)."""
    by_school: Dict[str, List[Dict[str, Any]]] = {}
    for _idx, row in df.iterrows():
        sch = str(row["school"])
        if sch not in by_school:
            by_school[sch] = []
        row_dict = row.to_dict()
        row_dict["_idx"] = _idx
        by_school[sch].append(row_dict)
    lines = ["Manual school grouping (dictionary + for-loop):"]
    for sch, rows in by_school.items():
        lines.append(f"  {sch}: {len(rows)} rows")
    text = "\n".join(lines)
    print(text)
    return by_school, text


# ---------------------------------------------------------------------------
# 8) Statistics — manual vs pandas; grouped stats with dicts and sets
# ---------------------------------------------------------------------------


def full_stats_for_g3_manual_and_pandas(df: pd.DataFrame) -> str:
    """Compute mean, median, mode, min, max manually and with pandas for G3."""
    g3_list = df["G3"].tolist()
    m_mean = manual_mean(g3_list)
    m_med = manual_median(g3_list)
    m_mode = manual_mode(g3_list)
    mn, mx = manual_min_max(g3_list)
    p_mean, p_med, p_mode, p_min, p_max = pandas_stats_compare(df["G3"])
    lines = [
        "G3 statistics — manual implementations:",
        f"  mean={m_mean:.4f} median={m_med:.4f} mode={m_mode}",
        f"  min={mn} max={mx}",
        "G3 statistics — pandas:",
        f"  mean={p_mean:.4f} median={p_med:.4f} mode={p_mode}",
        f"  min={p_min:.4f} max={p_max:.4f}",
        f"Recursive sum check on first 5 G3 values: {recursive_sum(tuple(g3_list[:5])):.4f}",
        f"Recursive length check (same slice): {recursive_length(tuple(g3_list[:5]))}",
    ]
    text = "\n".join(lines)
    print(text)
    return text


def grouped_stats_dicts_and_sets(df: pd.DataFrame) -> str:
    """
    Group statistics (mean of G3) by school, sex, and mother's education category
    using dictionaries and sets.
    """
    school_set: Set[str] = set(df["school"].tolist())
    sex_set: Set[str] = set(df["sex"].tolist())
    edu_set: Set[str] = set(df["Medu_cat"].tolist())

    by_school: Dict[str, List[float]] = {s: [] for s in school_set}
    by_sex: Dict[str, List[float]] = {s: [] for s in sex_set}
    by_edu: Dict[str, List[float]] = {e: [] for e in edu_set}

    for _i, row in df.iterrows():
        g3 = float(row["G3"])
        by_school[str(row["school"])].append(g3)
        by_sex[str(row["sex"])].append(g3)
        by_edu[str(row["Medu_cat"])].append(g3)

    lines = ["Grouped mean G3 (manual mean per group):"]
    for key in sorted(by_school.keys()):
        lines.append(f"  school {key}: {manual_mean(by_school[key]):.4f} (n={len(by_school[key])})")
    for key in sorted(by_sex.keys()):
        lines.append(f"  sex {key}: {manual_mean(by_sex[key]):.4f}")
    for key in ("Low", "Medium", "High"):
        if key in by_edu:
            lines.append(f"  Medu_cat {key}: {manual_mean(by_edu[key]):.4f}")

    # Pandas cross-check
    lines.append("Pandas mean G3 by school (comparison):")
    pg = df.groupby("school")["G3"].mean()
    for k in pg.index:
        lines.append(f"  {k}: {float(pg[k]):.4f}")

    text = "\n".join(lines)
    print(text)
    return text


# ---------------------------------------------------------------------------
# 9) Final report — build text and save with try / except
# ---------------------------------------------------------------------------


def build_full_report(
    preview_block: str,
    at_risk_block: str,
    missing_block: str,
    fill_demo_block: str,
    derived_preview_block: str,
    medu_compare_block: str,
    fedu_compare_block: str,
    grade_dist_block: str,
    filter_map_block: str,
    manual_group_block: str,
    g3_stats_block: str,
    grouped_block: str,
    df: pd.DataFrame,
) -> str:
    """Assemble the written report from analysis sections."""
    lines: List[str] = []
    lines.append("STUDENT PERFORMANCE STATISTICAL ANALYSIS REPORT")
    lines.append("Dataset: student-mat.csv (Math grades, Portuguese schools)")
    lines.append("")
    lines.append(preview_block)
    lines.append("")
    lines.append(at_risk_block)
    lines.append("")
    lines.append(missing_block)
    lines.append("")
    lines.append("Missing-value fill demonstration (mean/median helpers):")
    lines.append(fill_demo_block)
    lines.append("")
    lines.append("Main DataFrame after attempted fill (unchanged if no NaNs):")
    lines.append(f"Shape: {df.shape[0]} rows x {df.shape[1]} columns")
    lines.append("")
    lines.append(derived_preview_block)
    lines.append("")
    lines.append(medu_compare_block)
    lines.append("")
    lines.append(fedu_compare_block)
    lines.append("")
    lines.append("G3 converted to Python list; grade frequencies:")
    lines.append(grade_dist_block)
    lines.append("")
    lines.append(filter_map_block)
    lines.append("")
    lines.append(manual_group_block)
    lines.append("")
    lines.append(g3_stats_block)
    lines.append("")
    lines.append(grouped_block)
    lines.append("")
    lines.append("End of report.")
    return "\n".join(lines)


def save_report_to_file(path: str, content: str) -> None:
    """Write report text to disk using try / except."""
    try:
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(content)
        print(f"Report saved to {path}")
    except PermissionError:
        print(f"Error: permission denied writing report to {path}")
    except OSError as exc:
        print(f"Error: could not write report — {type(exc).__name__}: {exc}")
    except Exception as exc:
        print(f"Error: unexpected problem saving report — {type(exc).__name__}: {exc}")


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------


def main() -> None:
    df = load_student_data(DATA_FILE)

    preview_block = print_dataframe_preview(df)
    at_risk_block = print_at_risk_students(df)
    _missing_counts, missing_block = detect_missing_summary(df)

    fill_demo_block = demonstrate_fill_on_sample_frame()
    df_filled = fill_missing_values_in_dataframe(df)

    df_work = add_derived_columns(df_filled)
    df_work = add_parent_education_categories(df_work)

    derived_preview_block = format_derived_columns_preview(df_work)
    _avgs_m, medu_compare_block = average_g3_by_parent_edu_category(
        df_work, "Medu_cat", "mother's education (Medu)"
    )
    _avgs_f, fedu_compare_block = average_g3_by_parent_edu_category(
        df_work, "Fedu_cat", "father's education (Fedu)"
    )

    g3_as_list: List[float] = [float(x) for x in df_work["G3"].tolist()]
    _freq, grade_dist_block = manual_grade_distribution(g3_as_list)

    _fm, filter_map_block = school_group_filter_and_map(df_work)
    _mg, manual_group_block = school_group_manual_dict(df_work)

    g3_stats_block = full_stats_for_g3_manual_and_pandas(df_work)
    grouped_block = grouped_stats_dicts_and_sets(df_work)

    report = build_full_report(
        preview_block,
        at_risk_block,
        missing_block,
        fill_demo_block,
        derived_preview_block,
        medu_compare_block,
        fedu_compare_block,
        grade_dist_block,
        filter_map_block,
        manual_group_block,
        g3_stats_block,
        grouped_block,
        df_work,
    )
    save_report_to_file(REPORT_FILE, report)


if __name__ == "__main__":
    main()
