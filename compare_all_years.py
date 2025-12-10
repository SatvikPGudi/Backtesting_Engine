"""
Compare portfolios across four years: 2007, 2019, 2023, 2025.

For each year, load origination + performance data, compute credit/leverage/
characteristics/performance stats, compute a risk score vs 2007 baseline,
and output side-by-side tables plus a text report.
"""

import logging
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd

from src.data_pipeline.loader import FreddieMacLoader
from src.data_pipeline.merger import FreddieMacMerger
from src.data_pipeline.config import setup_logging


# Paths
ORIG_2007_FILES = [
    Path("data/raw/historical_data_2007Q1.txt"),
    Path("data/raw/historical_data_2007Q2.txt"),
    Path("data/raw/historical_data_2007Q3.txt"),
    Path("data/raw/historical_data_2007Q4.txt"),
]
PERF_2007_FILES = [
    Path("data/raw/historical_data_time_2007Q1.txt"),
    Path("data/raw/historical_data_time_2007Q2.txt"),
    Path("data/raw/historical_data_time_2007Q3.txt"),
    Path("data/raw/historical_data_time_2007Q4.txt"),
]

YEAR_FILES = {
    "2019": {
        "orig": Path("data/raw/sample_orig_2019.txt"),
        "perf": Path("data/raw/sample_svcg_2019.txt"),
    },
    "2023": {
        "orig": Path("data/raw/sample_orig_2023.txt"),
        "perf": Path("data/raw/sample_svcg_2023.txt"),
    },
    "2025": {
        "orig": Path("data/raw/sample_orig_2025.txt"),
        "perf": Path("data/raw/sample_svcg_2025.txt"),
    },
}


def load_quarters(loader: FreddieMacLoader, files: List[Path], kind: str) -> pd.DataFrame:
    frames = []
    for fp in files:
        if not fp.exists():
            logging.warning(f"{kind} file not found: {fp}")
            continue
        logging.info(f"Loading {kind} file: {fp}")
        df = (
            loader.load_origination_file(fp, compute=True)
            if kind == "origination"
            else loader.load_performance_file(fp, compute=True)
        )
        frames.append(df)
    if not frames:
        logging.error(f"No {kind} files loaded.")
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def coerce_numeric(df: pd.DataFrame, cols: List[str]) -> pd.DataFrame:
    for col in cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def delinquency_metrics(perf: pd.DataFrame) -> Tuple[float, float]:
    if "CURRENT_LOAN_DELINQUENCY_STATUS" not in perf.columns:
        return float("nan"), float("nan")
    nums = pd.to_numeric(perf["CURRENT_LOAN_DELINQUENCY_STATUS"], errors="coerce")
    any_delinq = (nums > 0).mean() * 100 if len(nums) else float("nan")
    delin_90p = (nums >= 3).mean() * 100 if len(nums) else float("nan")
    return any_delinq, delin_90p


def bucket_distribution(series: pd.Series, bins: List[Tuple[float, float, str]]) -> Dict[str, float]:
    counts = {}
    s = pd.to_numeric(series, errors="coerce")
    total = s.notna().sum()
    for lo, hi, label in bins:
        mask = (s >= lo) & (s < hi)
        counts[label] = (mask.sum() / total * 100) if total > 0 else float("nan")
    return counts


def property_breakdown(df: pd.DataFrame, col: str) -> Dict[str, float]:
    if col not in df.columns:
        return {}
    total = len(df)
    vc = df[col].value_counts(dropna=False)
    return {k: (v / total * 100) for k, v in vc.items()}


def merge_portfolio(orig: pd.DataFrame, perf: pd.DataFrame) -> pd.DataFrame:
    merger = FreddieMacMerger(use_dask=False)
    merged = merger.merge_loan_data(orig, perf, how="inner", compute=False)
    if hasattr(merged, "compute"):
        merged = merged.compute()
    return merged


def collect_stats(orig: pd.DataFrame, perf: pd.DataFrame) -> Dict[str, any]:
    orig = coerce_numeric(
        orig,
        [
            "CREDIT_SCORE",
            "ORIGINAL_LOAN_TO_VALUE",
            "ORIGINAL_COMBINED_LOAN_TO_VALUE",
            "ORIGINAL_DEBT_TO_INCOME_RATIO",
            "ORIGINAL_UPB",
            "ORIGINAL_INTEREST_RATE",
        ],
    )
    perf = coerce_numeric(perf, ["CURRENT_ACTUAL_UPB", "CURRENT_LOAN_DELINQUENCY_STATUS"])
    merged = merge_portfolio(orig, perf)

    stats = {
        "total_loans": merged["LOAN_ID"].nunique() if "LOAN_ID" in merged.columns else len(merged),
        "avg_fico": merged["CREDIT_SCORE"].mean() if "CREDIT_SCORE" in merged.columns else float("nan"),
        "avg_ltv": merged["ORIGINAL_LOAN_TO_VALUE"].mean() if "ORIGINAL_LOAN_TO_VALUE" in merged.columns else float("nan"),
        "avg_cltv": merged["ORIGINAL_COMBINED_LOAN_TO_VALUE"].mean() if "ORIGINAL_COMBINED_LOAN_TO_VALUE" in merged.columns else float("nan"),
    }

    fico_bins = [(-1, 620, "<620"), (620, 660, "620-660"), (660, 700, "660-700"), (700, 740, "700-740"), (740, 1e9, "740+")]
    ltv_bins = [(-1, 80, "<80%"), (80, 90, "80-90%"), (90, 95, "90-95%"), (95, 100, "95-100%"), (100, 1e9, ">100%")]

    stats["fico_dist"] = bucket_distribution(merged.get("CREDIT_SCORE", pd.Series(dtype=float)), fico_bins)
    stats["ltv_dist"] = bucket_distribution(merged.get("ORIGINAL_LOAN_TO_VALUE", pd.Series(dtype=float)), ltv_bins)
    stats["property_types"] = property_breakdown(merged, "PROPERTY_TYPE")
    stats["occupancy"] = property_breakdown(merged, "OCCUPANCY_STATUS")
    stats["purpose"] = property_breakdown(merged, "LOAN_PURPOSE")

    any_delinq, delin_90p = delinquency_metrics(merged)
    stats["delinq_any"] = any_delinq
    stats["delinq_90p"] = delin_90p
    stats["merged_df"] = merged
    return stats


def risk_score(stats_year: Dict[str, any], stats_base: Dict[str, any]) -> Tuple[int, List[str], str]:
    score = 0
    factors = []

    if stats_year["avg_fico"] < stats_base["avg_fico"]:
        score += 2
        factors.append("Lower average FICO")
    if stats_year["avg_ltv"] > stats_base["avg_ltv"]:
        score += 2
        factors.append("Higher average LTV")
    if stats_year["delinq_any"] > stats_base["delinq_any"]:
        score += 3
        factors.append("Higher delinquency")

    invest_base = stats_base["occupancy"].get("I", 0) if stats_base.get("occupancy") else 0
    invest_year = stats_year["occupancy"].get("I", 0) if stats_year.get("occupancy") else 0
    if invest_year > invest_base:
        score += 1
        factors.append("More investment properties")

    if score <= 2:
        verdict = "LOWER RISK"
    elif score <= 5:
        verdict = "SIMILAR RISK"
    else:
        verdict = "HIGHER RISK"

    return score, factors, verdict


def fmt_pct(val: float) -> str:
    return f"{val:.2f}%" if pd.notnull(val) else "N/A"


def fmt_num(val: float) -> str:
    return f"{val:.2f}" if pd.notnull(val) else "N/A"


def dict_to_line(dist: Dict[str, float]) -> str:
    return ", ".join([f"{k}:{fmt_pct(v)}" for k, v in dist.items()])


def save_report(lines: List[str], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")
    logging.info(f"Saved comparison report to {path}")


def main():
    setup_logging(level=logging.INFO)
    loader = FreddieMacLoader(use_dask=False)

    # Load 2007
    orig_2007 = load_quarters(loader, ORIG_2007_FILES, "origination")
    perf_2007 = load_quarters(loader, PERF_2007_FILES, "performance")
    stats_2007 = collect_stats(orig_2007, perf_2007)

    # Load other years
    stats_by_year = {"2007": stats_2007}
    for year, paths in YEAR_FILES.items():
        if not paths["orig"].exists() or not paths["perf"].exists():
            logging.warning(f"{year} files missing: {paths['orig']} or {paths['perf']}")
            stats_by_year[year] = None
            continue
        logging.info(f"Loading {year} portfolio...")
        orig = loader.load_origination_file(paths["orig"], compute=True)
        perf = loader.load_performance_file(paths["perf"], compute=True)
        stats_by_year[year] = collect_stats(orig, perf)

    years = ["2007", "2019", "2023", "2025"]

    lines = []
    lines.append("FOUR-YEAR PORTFOLIO COMPARISON (2007 vs 2019 vs 2023 vs 2025)")

    def row(title, extractor, fmt=fmt_num):
        vals = []
        for y in years:
            stats = stats_by_year.get(y)
            vals.append(fmt(extractor(stats)) if stats else "N/A")
        lines.append(f"{title}: " + " | ".join([f"{y}={v}" for y, v in zip(years, vals)]))

    lines.append("\nCREDIT QUALITY")
    row("Average FICO", lambda s: s["avg_fico"])
    lines.append("FICO distribution:")
    for label in ["<620", "620-660", "660-700", "700-740", "740+"]:
        vals = []
        for y in years:
            stats = stats_by_year.get(y)
            dist = stats["fico_dist"].get(label) if stats else None
            vals.append(fmt_pct(dist) if dist is not None else "N/A")
        lines.append(f"  {label}: " + " | ".join([f"{y}={v}" for y, v in zip(years, vals)]))

    lines.append("\nLEVERAGE")
    row("Average LTV", lambda s: s["avg_ltv"])
    row("Average CLTV", lambda s: s["avg_cltv"])
    lines.append("LTV distribution:")
    for label in ["<80%", "80-90%", "90-95%", "95-100%", ">100%"]:
        vals = []
        for y in years:
            stats = stats_by_year.get(y)
            dist = stats["ltv_dist"].get(label) if stats else None
            vals.append(fmt_pct(dist) if dist is not None else "N/A")
        lines.append(f"  {label}: " + " | ".join([f"{y}={v}" for y, v in zip(years, vals)]))

    lines.append("\nLOAN CHARACTERISTICS")
    for label, key in [("Property type", "property_types"), ("Occupancy", "occupancy"), ("Purpose", "purpose")]:
        lines.append(f"{label}:")
        for y in years:
            stats = stats_by_year.get(y)
            val = dict_to_line(stats[key]) if stats else "N/A"
            lines.append(f"  {y}: {val}")

    lines.append("\nPERFORMANCE")
    row("Current delinquency rate", lambda s: s["delinq_any"], fmt=fmt_pct)
    row("90+ DPD rate", lambda s: s["delinq_90p"], fmt=fmt_pct)

    lines.append("\nRISK TRENDS (vs 2007 baseline)")
    risk_table = []
    for y in years:
        stats = stats_by_year.get(y)
        if stats is None or stats_by_year["2007"] is None:
            risk_table.append((y, "N/A", [], "N/A"))
        elif y == "2007":
            risk_table.append((y, 0, [], "BASELINE"))
        else:
            score, factors, verdict = risk_score(stats, stats_by_year["2007"])
            risk_table.append((y, score, factors, verdict))
    for y, score, factors, verdict in risk_table:
        lines.append(f"{y}: score={score}, verdict={verdict}, factors={'; '.join(factors) if factors else 'None'}")

    # Trend summary
    lines.append("\nRISK TREND SUMMARY")
    trend_notes = []
    for y in ["2019", "2023", "2025"]:
        entry = next((r for r in risk_table if r[0] == y), None)
        if entry:
            trend_notes.append(f"{y}: {entry[3]}")
    lines.append(" | ".join(trend_notes))

    output_path = Path("outputs/reports/four_year_comparison.txt")
    save_report(lines, output_path)

    print("\n".join(lines))


if __name__ == "__main__":
    main()

