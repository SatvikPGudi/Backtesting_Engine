"""
Compare 2007 crisis portfolio vs 2025 sample portfolio.

Steps:
1) Load all 2007 quarterly origination/performance files and combine.
2) Load 2025 sample origination/performance files.
3) Compute side-by-side stats: credit quality, leverage, loan characteristics, performance.
4) Compute a risk score based on relative deterioration.
5) Print a clear verdict and key factors.
"""

import logging
from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd

from src.data_pipeline.loader import FreddieMacLoader
from src.data_pipeline.merger import FreddieMacMerger
from src.data_pipeline.config import setup_logging


# File paths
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

ORIG_2025_FILE = Path("data/raw/sample_orig_2025.txt")
PERF_2025_FILE = Path("data/raw/sample_svcg_2025.txt")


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
    combined = pd.concat(frames, ignore_index=True)
    logging.info(f"Combined {kind} shape: {combined.shape}")
    return combined


def coerce_numeric(df: pd.DataFrame, cols: List[str]) -> pd.DataFrame:
    for col in cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def delinquency_metrics(perf: pd.DataFrame) -> Tuple[float, float]:
    """Return (any delinquency %, 90+ DPD %)"""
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

    stats["merged_df"] = merged  # keep for further use if needed
    return stats


def risk_score(stats_2007: Dict[str, any], stats_2025: Dict[str, any]) -> Tuple[int, List[str], str, str]:
    score = 0
    factors = []

    # Credit
    if stats_2025["avg_fico"] < stats_2007["avg_fico"]:
        score += 2
        factors.append("Lower average FICO in 2025")

    # Leverage
    if stats_2025["avg_ltv"] > stats_2007["avg_ltv"]:
        score += 2
        factors.append("Higher average LTV in 2025")

    # Performance
    if stats_2025["delinq_any"] > stats_2007["delinq_any"]:
        score += 3
        factors.append("Higher delinquency in 2025")

    # Investment share (occupancy)
    invest_2007 = stats_2007["occupancy"].get("I", 0) if stats_2007.get("occupancy") else 0
    invest_2025 = stats_2025["occupancy"].get("I", 0) if stats_2025.get("occupancy") else 0
    if invest_2025 > invest_2007:
        score += 1
        factors.append("More investment properties in 2025")

    if score <= 2:
        verdict = "LOWER RISK than 2007 ✅"
        bubble = "LOW"
    elif score <= 5:
        verdict = "SIMILAR RISK to 2007 ⚠️"
        bubble = "MODERATE"
    else:
        verdict = "HIGHER RISK than 2007 🚨"
        bubble = "HIGH"

    return score, factors, verdict, bubble


def print_section(title: str):
    print(f"\n=== {title} ===")


def print_distribution(label: str, dist: Dict[str, float]):
    print(f"{label}:")
    for k, v in dist.items():
        if pd.notnull(v):
            print(f"  {k}: {v:.2f}%")
        else:
            print(f"  {k}: N/A")


def print_side_by_side(title: str, val_2007, val_2025, fmt="{:.2f}"):
    v1 = fmt.format(val_2007) if pd.notnull(val_2007) else "N/A"
    v2 = fmt.format(val_2025) if pd.notnull(val_2025) else "N/A"
    print(f"{title}: 2007={v1} | 2025={v2}")


def main():
    setup_logging(level=logging.INFO)
    loader = FreddieMacLoader(use_dask=False)

    # Load 2007
    orig_2007 = load_quarters(loader, ORIG_2007_FILES, "origination")
    perf_2007 = load_quarters(loader, PERF_2007_FILES, "performance")
    stats_2007 = collect_stats(orig_2007, perf_2007)

    # Load 2025
    if not ORIG_2025_FILE.exists() or not PERF_2025_FILE.exists():
        logging.error("2025 sample files not found. Expected sample_orig_2025.txt and sample_svcg_2025.txt under data/raw/")
        return
    logging.info("Loading 2025 sample portfolio...")
    orig_2025 = loader.load_origination_file(ORIG_2025_FILE, compute=True)
    perf_2025 = loader.load_performance_file(PERF_2025_FILE, compute=True)
    stats_2025 = collect_stats(orig_2025, perf_2025)

    print_section("CREDIT QUALITY")
    print_side_by_side("Average FICO", stats_2007["avg_fico"], stats_2025["avg_fico"])
    print_distribution("FICO Dist 2007", stats_2007["fico_dist"])
    print_distribution("FICO Dist 2025", stats_2025["fico_dist"])

    print_section("LEVERAGE")
    print_side_by_side("Average LTV", stats_2007["avg_ltv"], stats_2025["avg_ltv"])
    print_side_by_side("Average CLTV", stats_2007["avg_cltv"], stats_2025["avg_cltv"])
    print_distribution("LTV Dist 2007", stats_2007["ltv_dist"])
    print_distribution("LTV Dist 2025", stats_2025["ltv_dist"])

    print_section("LOAN CHARACTERISTICS")
    print("Property types 2007:", {k: f"{v:.2f}%" for k, v in stats_2007["property_types"].items()})
    print("Property types 2025:", {k: f"{v:.2f}%" for k, v in stats_2025["property_types"].items()})
    print("Occupancy 2007:", {k: f"{v:.2f}%" for k, v in stats_2007["occupancy"].items()})
    print("Occupancy 2025:", {k: f"{v:.2f}%" for k, v in stats_2025["occupancy"].items()})
    print("Purpose 2007:", {k: f"{v:.2f}%" for k, v in stats_2007["purpose"].items()})
    print("Purpose 2025:", {k: f"{v:.2f}%" for k, v in stats_2025["purpose"].items()})

    print_section("PERFORMANCE")
    print_side_by_side("Current delinquency rate", stats_2007["delinq_any"], stats_2025["delinq_any"])
    print_side_by_side("90+ DPD rate", stats_2007["delinq_90p"], stats_2025["delinq_90p"])

    score, factors, verdict, bubble = risk_score(stats_2007, stats_2025)
    print_section("RISK SCORE")
    print(f"Risk Score: {score}")
    print(f"2025 PORTFOLIO RISK ASSESSMENT: {verdict}")
    print(f"Key Factors: {', '.join(factors) if factors else 'None'}")
    print(f"Bubble Risk: {bubble}")


if __name__ == "__main__":
    main()

