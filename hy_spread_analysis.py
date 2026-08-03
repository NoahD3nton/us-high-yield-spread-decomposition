"""Out-of-sample decomposition of US high-yield spread changes.

The model is intentionally modest: it explains daily changes in the ICE BofA
US High Yield OAS with common credit, equity-risk and rates factors. Loadings
are estimated before 2026 and applied out of sample to 2026 year to date.

Data are downloaded from FRED at runtime and are not cached or redistributed.
See the series pages for source terms and suggested citations.
"""

from __future__ import annotations

import argparse
import io
import json
import os
from pathlib import Path
import re
import urllib.request

os.environ.setdefault("MPLCONFIGDIR", str(Path(".matplotlib-cache").resolve()))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binomtest, norm
import statsmodels.api as sm
from statsmodels.stats.diagnostic import acorr_ljungbox


DEFAULT_START = "2023-08-01"
DEFAULT_BREAK = "2026-01-01"
DEFAULT_END = "2026-07-29"
DEFAULT_OUTDIR = "output"

SERIES = {
    "HY_OAS": "BAMLH0A0HYM2",
    "IG_OAS": "BAMLC0A0CM",
    "Y10": "DGS10",
    "Y2": "DGS2",
    "VIX": "VIXCLS",
}

REGRESSORS = ["d_IG_OAS", "d_VIX", "d_Y10", "d_SLOPE"]
NONLINEAR_REGRESSORS = REGRESSORS + ["d_IG_x_HY_LEVEL"]
FACTOR_LABELS = {
    "intercept": "Historical drift",
    "d_IG_OAS": "Common credit (IG)",
    "d_VIX": "Equity risk appetite (VIX)",
    "d_Y10": "10y Treasury",
    "d_SLOPE": "2s10s curve slope",
    "d_IG_x_HY_LEVEL": "IG change × starting HY level",
    "residual": "Unexplained forecast error",
}

FRED = (
    "https://fred.stlouisfed.org/graph/fredgraph.csv"
    "?id={sid}&cosd={start}&coed={end}"
)


def fetch(series_id: str, start: str, end: str) -> pd.Series:
    """Download one FRED series as a daily pandas Series."""
    url = FRED.format(sid=series_id, start=start, end=end)
    request = urllib.request.Request(url, headers={"User-Agent": "hy-spread-research/1.0"})
    with urllib.request.urlopen(request, timeout=60) as response:
        raw = response.read().decode("utf-8")

    frame = pd.read_csv(io.StringIO(raw))
    if frame.shape[1] != 2:
        raise ValueError(f"Unexpected FRED response for {series_id}: {frame.columns.tolist()}")
    date_col, value_col = frame.columns
    frame[date_col] = pd.to_datetime(frame[date_col])
    frame[value_col] = pd.to_numeric(frame[value_col], errors="coerce")
    return frame.set_index(date_col)[value_col].rename(series_id)


def read_fred_table(path: Path, series_id: str, start: str, end: str) -> pd.Series:
    """Read a saved FRED table page, including its embedded extra rows."""
    raw = path.read_text(encoding="utf-8")
    table = pd.read_html(io.StringIO(raw))[-1].rename(
        columns={"DATE": "date", "VALUE": "value"}
    )
    extra = pd.DataFrame(
        re.findall(r"#(\d{4}-\d{2}-\d{2})\|\s*([^\n<]+)", raw),
        columns=["date", "value"],
    )
    table = pd.concat([table[["date", "value"]], extra], ignore_index=True)
    table = table.drop_duplicates("date", keep="last")
    table["date"] = pd.to_datetime(table["date"])
    table["value"] = pd.to_numeric(table["value"], errors="coerce")
    return table.set_index("date")["value"].loc[start:end].rename(series_id)


def build_dataset(start: str, end: str, fred_html_dir: Path | None = None) -> pd.DataFrame:
    """Download, align and validate the five input series."""
    columns: dict[str, pd.Series] = {}
    for name, series_id in SERIES.items():
        if fred_html_dir is None:
            print(f"  downloading {name} ({series_id}) ...", flush=True)
            columns[name] = fetch(series_id, start, end)
        else:
            path = fred_html_dir / f"{series_id}.txt"
            print(f"  reading {name} from {path} ...", flush=True)
            columns[name] = read_fred_table(path, series_id, start, end)

    frame = pd.DataFrame(columns).sort_index()
    frame["SLOPE"] = frame["Y10"] - frame["Y2"]
    frame = frame.dropna()
    if frame.empty:
        raise ValueError("No dates have observations for all five series.")

    requested_start = pd.Timestamp(start)
    if frame.index.min() > requested_start + pd.DateOffset(days=31):
        print(
            f"  warning: the common sample begins {frame.index.min().date()}, "
            f"later than the requested {requested_start.date()}.",
            flush=True,
        )
    return frame


def to_changes(frame: pd.DataFrame) -> pd.DataFrame:
    """Calculate daily changes; percentage-point inputs become basis points."""
    changes = pd.DataFrame(index=frame.index)
    for column in ["HY_OAS", "IG_OAS", "Y10", "Y2", "SLOPE"]:
        changes[f"d_{column}"] = frame[column].diff() * 100.0
    changes["d_VIX"] = frame["VIX"].diff()
    changes["HY_LEVEL_LAG"] = frame["HY_OAS"].shift(1)
    return changes.dropna()


def fit_model(changes: pd.DataFrame, regressors: list[str] = REGRESSORS):
    """Fit OLS with five-lag Newey-West (HAC) standard errors."""
    if len(changes) <= len(regressors) + 5:
        raise ValueError("The estimation sample is too short for this specification.")
    design = sm.add_constant(changes[regressors], has_constant="add")
    return sm.OLS(changes["d_HY_OAS"], design).fit(
        cov_type="HAC", cov_kwds={"maxlags": 5}
    )


def decompose(model, recent: pd.DataFrame) -> pd.DataFrame:
    """Apply historical loadings out of sample and preserve the accounting identity."""
    output = pd.DataFrame(index=recent.index)
    output["intercept"] = float(model.params["const"])
    for regressor in REGRESSORS:
        output[regressor] = model.params[regressor] * recent[regressor]
    output["factor_fitted"] = output[REGRESSORS].sum(axis=1)
    output["fitted"] = output["intercept"] + output["factor_fitted"]
    output["actual"] = recent["d_HY_OAS"]
    output["residual"] = output["actual"] - output["fitted"]
    output["factor_only_error"] = output["actual"] - output["factor_fitted"]

    reconstructed = output["fitted"] + output["residual"]
    if not np.allclose(output["actual"], reconstructed, atol=1e-10):
        raise AssertionError("Decomposition does not reconcile to the actual change.")
    return output


def loading_comparison(pre_model, recent_model) -> pd.DataFrame:
    """Compare independent-sample coefficients with an approximate z-test."""
    rows = []
    for regressor in REGRESSORS:
        pre_coef = float(pre_model.params[regressor])
        recent_coef = float(recent_model.params[regressor])
        pre_se = float(pre_model.bse[regressor])
        recent_se = float(recent_model.bse[regressor])
        difference = recent_coef - pre_coef
        difference_se = float(np.sqrt(pre_se**2 + recent_se**2))
        z_score = difference / difference_se
        rows.append(
            {
                "factor": FACTOR_LABELS[regressor],
                "pre_2026_coef": pre_coef,
                "pre_2026_hac_se": pre_se,
                "2026_coef": recent_coef,
                "2026_hac_se": recent_se,
                "difference": difference,
                "difference_z": z_score,
                "difference_p_value": 2 * norm.sf(abs(z_score)),
            }
        )
    return pd.DataFrame(rows).set_index("factor")


def decomposition_summary(daily: pd.DataFrame) -> pd.DataFrame:
    """Create an interview-readable cumulative decomposition table."""
    totals = daily.sum(numeric_only=True)
    rows = [
        ("Historical drift", totals["intercept"], "component"),
        ("Common credit (IG)", totals["d_IG_OAS"], "component"),
        ("Equity risk appetite (VIX)", totals["d_VIX"], "component"),
        ("10y Treasury", totals["d_Y10"], "component"),
        ("2s10s curve slope", totals["d_SLOPE"], "component"),
        (
            "Rates factors combined",
            totals["d_Y10"] + totals["d_SLOPE"],
            "subtotal",
        ),
        ("Observable factors combined", totals["factor_fitted"], "subtotal"),
        ("Factor-only gap", totals["factor_only_error"], "subtotal"),
        ("Model-implied move", totals["fitted"], "subtotal"),
        ("Unexplained forecast error", totals["residual"], "component"),
        ("Actual HY OAS move", totals["actual"], "total"),
    ]
    return pd.DataFrame(rows, columns=["component", "contribution_bps", "row_type"]).set_index(
        "component"
    )


def fit_metrics(pre_model, recent_model, daily: pd.DataFrame) -> pd.DataFrame:
    actual = daily["actual"]
    fitted = daily["fitted"]
    errors = actual - fitted
    sst = float(((actual - actual.mean()) ** 2).sum())
    oos_r2 = 1.0 - float((errors**2).sum()) / sst
    return pd.DataFrame(
        {
            "value": {
                "pre_2026_n": int(pre_model.nobs),
                "2026_n": int(recent_model.nobs),
                "pre_2026_adjusted_r2": float(pre_model.rsquared_adj),
                "2026_in_sample_adjusted_r2": float(recent_model.rsquared_adj),
                "2026_out_of_sample_r2": oos_r2,
                "2026_out_of_sample_rmse_bps": float(np.sqrt(np.mean(errors**2))),
                "2026_out_of_sample_mae_bps": float(np.mean(np.abs(errors))),
                "pre_2026_intercept_bps_per_day": float(pre_model.params["const"]),
                "pre_2026_intercept_hac_p_value": float(pre_model.pvalues["const"]),
            }
        }
    )


def nonlinear_beta_test(changes: pd.DataFrame, break_date: str) -> tuple[object, pd.DataFrame]:
    """Test whether the IG loading varies with the prior day's HY OAS level."""
    nonlinear = changes.copy()
    pre_mask = nonlinear.index < break_date
    centre = float(nonlinear.loc[pre_mask, "HY_LEVEL_LAG"].mean())
    nonlinear["d_IG_x_HY_LEVEL"] = nonlinear["d_IG_OAS"] * (
        nonlinear["HY_LEVEL_LAG"] - centre
    )
    pre = nonlinear.loc[pre_mask]
    recent = nonlinear.loc[~pre_mask]

    baseline_model = fit_model(pre)
    interaction_model = fit_model(pre, NONLINEAR_REGRESSORS)
    rows = []
    for label, model, regressors in [
        ("Baseline linear", baseline_model, REGRESSORS),
        ("State-dependent IG beta", interaction_model, NONLINEAR_REGRESSORS),
    ]:
        design = sm.add_constant(recent[regressors], has_constant="add")
        fitted = model.predict(design)
        errors = recent["d_HY_OAS"] - fitted
        sst = float(((recent["d_HY_OAS"] - recent["d_HY_OAS"].mean()) ** 2).sum())
        rows.append(
            {
                "model": label,
                "oos_r2": 1.0 - float((errors**2).sum()) / sst,
                "oos_rmse_bps": float(np.sqrt(np.mean(errors**2))),
                "oos_mae_bps": float(np.mean(np.abs(errors))),
                "cumulative_forecast_error_bps": float(errors.sum()),
                "interaction_coefficient": (
                    float(model.params["d_IG_x_HY_LEVEL"])
                    if "d_IG_x_HY_LEVEL" in model.params
                    else np.nan
                ),
                "interaction_hac_p_value": (
                    float(model.pvalues["d_IG_x_HY_LEVEL"])
                    if "d_IG_x_HY_LEVEL" in model.pvalues
                    else np.nan
                ),
                "hy_level_centre_pct": centre,
            }
        )
    return interaction_model, pd.DataFrame(rows).set_index("model")


def exact_sign_test(residuals: pd.Series) -> dict[str, float]:
    """Test whether positive and negative forecast errors are equally likely."""
    nonzero = residuals.dropna()
    nonzero = nonzero.loc[nonzero != 0]
    positive = int((nonzero > 0).sum())
    observations = int(len(nonzero))
    if observations == 0:
        raise ValueError("The sign test requires at least one non-zero residual.")
    return {
        "observations": observations,
        "positive_residuals": positive,
        "positive_share": positive / observations,
        "two_sided_binomial_p_value": float(
            binomtest(positive, observations, p=0.5, alternative="two-sided").pvalue
        ),
    }


def residual_diagnostics(daily: pd.DataFrame) -> pd.DataFrame:
    """Summarise sign bias and serial dependence in out-of-sample residuals."""
    residuals = daily["residual"].dropna()
    may = residuals.loc["2026-05-01":"2026-05-31"]
    may_sign = exact_sign_test(may)
    full_lb = acorr_ljungbox(residuals, lags=[1, 5, 10], return_df=True)
    may_lb = acorr_ljungbox(may, lags=[1, 5], return_df=True)
    values = {
        "oos_residual_n": int(len(residuals)),
        "oos_lag1_autocorrelation": float(residuals.autocorr(1)),
        "oos_ljung_box_p_lag1": float(full_lb.loc[1, "lb_pvalue"]),
        "oos_ljung_box_p_lag5": float(full_lb.loc[5, "lb_pvalue"]),
        "oos_ljung_box_p_lag10": float(full_lb.loc[10, "lb_pvalue"]),
        "may_residual_n": may_sign["observations"],
        "may_positive_residuals": may_sign["positive_residuals"],
        "may_positive_share": may_sign["positive_share"],
        "may_sign_test_two_sided_p": may_sign["two_sided_binomial_p_value"],
        "may_lag1_autocorrelation": float(may.autocorr(1)),
        "may_ljung_box_p_lag1": float(may_lb.loc[1, "lb_pvalue"]),
        "may_ljung_box_p_lag5": float(may_lb.loc[5, "lb_pvalue"]),
    }
    return pd.DataFrame({"value": values})


def configure_charts() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#6b7280",
            "axes.grid": True,
            "grid.color": "#e5e7eb",
            "grid.linewidth": 0.7,
            "grid.alpha": 0.8,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def chart_levels(frame: pd.DataFrame, path: Path, as_of: str) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(9, 6.2), sharex=True)
    axes[0].plot(frame.index, frame["HY_OAS"] * 100, label="US HY OAS", color="#17365d", lw=1.4)
    axes[0].plot(frame.index, frame["IG_OAS"] * 100, label="US IG OAS", color="#5b9bd5", lw=1.2)
    axes[0].set_ylabel("basis points")
    axes[0].legend(frameon=False, ncol=2)
    axes[0].set_title("Credit spreads")

    axes[1].plot(frame.index, frame["Y10"], label="10y Treasury", color="#c55a11", lw=1.3)
    axes[1].plot(frame.index, frame["SLOPE"], label="2s10s slope", color="#70ad47", lw=1.2)
    axes[1].axhline(0, color="#6b7280", lw=0.7)
    axes[1].set_ylabel("percentage points")
    axes[1].legend(frameon=False, ncol=2)
    axes[1].set_title("Rates")
    fig.suptitle(f"Market backdrop through {as_of}", x=0.06, ha="left", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def chart_waterfall(summary: pd.DataFrame, path: Path, as_of: str) -> None:
    components = [
        "Historical drift",
        "Common credit (IG)",
        "Equity risk appetite (VIX)",
        "10y Treasury",
        "2s10s curve slope",
        "Unexplained forecast error",
    ]
    values = summary.loc[components, "contribution_bps"].to_numpy()
    starts = np.r_[0.0, np.cumsum(values)[:-1]]
    colors = ["#5b9bd5" if value >= 0 else "#ed7d31" for value in values]
    colors[0] = "#7f8c8d"
    colors[-1] = "#a61b1b"
    labels = ["Drift*", "IG credit", "VIX", "10y", "2s10s", "Forecast\nerror"]
    actual = float(summary.loc["Actual HY OAS move", "contribution_bps"])

    fig, ax = plt.subplots(figsize=(8.7, 4.6))
    ax.grid(axis="x", visible=False)
    ax.bar(range(len(values)), values, bottom=starts, color=colors, width=0.68)
    for i in range(len(values) - 1):
        ax.plot([i + 0.34, i + 0.66], [starts[i] + values[i]] * 2, color="#9ca3af", lw=0.8)
    ax.bar(len(values), actual, color="#17365d", width=0.68)
    for i, (start, value) in enumerate(zip(starts, values)):
        ax.text(
            i,
            start + value + (1.1 if value >= 0 else -1.1),
            f"{value:+.1f}",
            ha="center",
            va="bottom" if value >= 0 else "top",
            fontsize=8.5,
        )
    ax.text(
        len(values),
        actual + (1.1 if actual >= 0 else -1.1),
        f"{actual:+.1f}",
        ha="center",
        va="bottom" if actual >= 0 else "top",
        fontsize=8.5,
        fontweight="bold",
    )
    ax.axhline(0, color="#4b5563", lw=0.8)
    extrema = np.r_[starts, starts + values, actual, 0.0]
    padding = max(2.5, 0.08 * (extrema.max() - extrema.min()))
    ax.set_ylim(extrema.min() - padding, extrema.max() + padding)
    ax.set_xticks(range(len(values) + 1), labels + ["Actual"])
    ax.set_ylabel("cumulative contribution (bps)")
    ax.set_title(f"Bridge from historical factors to the 2026 YTD HY OAS move\nthrough {as_of}")
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def chart_oos_path(daily: pd.DataFrame, path: Path, as_of: str) -> None:
    cumulative = daily[["actual", "fitted", "residual"]].cumsum()
    fig, axes = plt.subplots(2, 1, figsize=(8.7, 5.4), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
    axes[0].plot(cumulative.index, cumulative["actual"], color="#17365d", lw=1.6, label="Actual HY OAS move")
    axes[0].plot(cumulative.index, cumulative["fitted"], color="#5b9bd5", lw=1.4, label="Historical-factor model")
    axes[0].axhline(0, color="#6b7280", lw=0.7)
    axes[0].set_ylabel("cumulative bps")
    axes[0].legend(frameon=False, ncol=2, loc="upper left")
    axes[0].set_title(f"Out-of-sample path through {as_of}")

    axes[1].plot(cumulative.index, cumulative["residual"], color="#a61b1b", lw=1.4)
    axes[1].fill_between(cumulative.index, 0, cumulative["residual"], color="#a61b1b", alpha=0.10)
    axes[1].axhline(0, color="#6b7280", lw=0.7)
    axes[1].set_ylabel("forecast error (bps)")
    axes[1].set_xlabel("2026")
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def write_regressions(path: Path, models: list[tuple[str, object]]) -> None:
    sections = []
    for label, model in models:
        sections.append(f"{'=' * 78}\n{label} (n={int(model.nobs)})\n{'=' * 78}\n{model.summary()}\n")
    path.write_text("\n".join(sections), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", default=DEFAULT_START)
    parser.add_argument("--break-date", default=DEFAULT_BREAK)
    parser.add_argument("--end", default=DEFAULT_END)
    parser.add_argument("--output-dir", default=DEFAULT_OUTDIR)
    parser.add_argument(
        "--fred-html-dir",
        type=Path,
        help="Optional directory containing saved FRED table pages named SERIES_ID.txt.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    configure_charts()

    print("Loading data from FRED ...", flush=True)
    levels = build_dataset(args.start, args.end, args.fred_html_dir)
    changes = to_changes(levels)
    pre = changes.loc[changes.index < args.break_date]
    recent = changes.loc[changes.index >= args.break_date]
    if pre.empty or recent.empty:
        raise ValueError("Both the pre-period and out-of-sample period must contain observations.")

    actual_end = recent.index.max().date().isoformat()
    print(
        f"  common sample: {changes.index.min().date()} to {changes.index.max().date()} "
        f"(n={len(changes)})",
        flush=True,
    )

    full_model = fit_model(changes)
    pre_model = fit_model(pre)
    recent_model = fit_model(recent)
    daily = decompose(pre_model, recent)
    summary = decomposition_summary(daily)
    loadings = loading_comparison(pre_model, recent_model)
    metrics = fit_metrics(pre_model, recent_model, daily)
    nonlinear_model, nonlinear = nonlinear_beta_test(changes, args.break_date)
    residual_tests = residual_diagnostics(daily)

    summary.to_csv(output_dir / "summary.csv", float_format="%.6f")
    loadings.to_csv(output_dir / "loadings_comparison.csv", float_format="%.6f")
    metrics.to_csv(output_dir / "model_metrics.csv", float_format="%.6f")
    nonlinear.to_csv(output_dir / "nonlinear_model_comparison.csv", float_format="%.6f")
    residual_tests.to_csv(output_dir / "residual_diagnostics.csv", float_format="%.6f")
    daily.to_csv(output_dir / "daily_decomposition.csv", float_format="%.8f")
    monthly = daily.resample("ME").sum(numeric_only=True)
    monthly.to_csv(output_dir / "monthly_decomposition.csv", float_format="%.8f")
    write_regressions(
        output_dir / "regression_results.txt",
        [
            ("FULL SAMPLE", full_model),
            ("PRE-2026", pre_model),
            ("2026 IN-SAMPLE CHECK", recent_model),
            ("PRE-2026 STATE-DEPENDENT IG BETA", nonlinear_model),
        ],
    )

    snapshot = {
        "requested_as_of": args.end,
        "common_sample_end": actual_end,
        "pre_2026_observations": int(pre_model.nobs),
        "2026_observations": int(recent_model.nobs),
        "actual_move_bps": float(summary.loc["Actual HY OAS move", "contribution_bps"]),
        "model_implied_move_bps": float(summary.loc["Model-implied move", "contribution_bps"]),
        "unexplained_forecast_error_bps": float(summary.loc["Unexplained forecast error", "contribution_bps"]),
        "observable_factor_move_bps": float(summary.loc["Observable factors combined", "contribution_bps"]),
        "factor_only_gap_bps": float(summary.loc["Factor-only gap", "contribution_bps"]),
        "historical_drift_bps": float(summary.loc["Historical drift", "contribution_bps"]),
        "historical_drift_p_value": float(metrics.loc["pre_2026_intercept_hac_p_value", "value"]),
        "may_actual_move_bps": float(monthly.loc[pd.Timestamp("2026-05-31"), "actual"]),
        "may_model_implied_move_bps": float(monthly.loc[pd.Timestamp("2026-05-31"), "fitted"]),
        "may_forecast_error_bps": float(monthly.loc[pd.Timestamp("2026-05-31"), "residual"]),
        "out_of_sample_r2": float(metrics.loc["2026_out_of_sample_r2", "value"]),
        "nonlinear_out_of_sample_r2": float(
            nonlinear.loc["State-dependent IG beta", "oos_r2"]
        ),
        "nonlinear_interaction_coefficient": float(
            nonlinear.loc["State-dependent IG beta", "interaction_coefficient"]
        ),
        "nonlinear_interaction_hac_p_value": float(
            nonlinear.loc["State-dependent IG beta", "interaction_hac_p_value"]
        ),
        "nonlinear_cumulative_forecast_error_bps": float(
            nonlinear.loc[
                "State-dependent IG beta", "cumulative_forecast_error_bps"
            ]
        ),
        "may_sign_test_two_sided_p": float(
            residual_tests.loc["may_sign_test_two_sided_p", "value"]
        ),
        "oos_lag1_autocorrelation": float(
            residual_tests.loc["oos_lag1_autocorrelation", "value"]
        ),
        "oos_ljung_box_p_lag5": float(
            residual_tests.loc["oos_ljung_box_p_lag5", "value"]
        ),
    }
    (output_dir / "analysis_snapshot.json").write_text(json.dumps(snapshot, indent=2), encoding="utf-8")

    chart_levels(levels, output_dir / "fig1_levels.png", actual_end)
    chart_waterfall(summary, output_dir / "fig2_contributions.png", actual_end)
    chart_oos_path(daily, output_dir / "fig3_oos_path.png", actual_end)

    print("\n2026 YTD OUT-OF-SAMPLE DECOMPOSITION", flush=True)
    print(summary.round(1).to_string(), flush=True)
    print("\nMODEL METRICS", flush=True)
    print(metrics.round(3).to_string(), flush=True)
    print("\nNONLINEAR ROBUSTNESS TEST", flush=True)
    print(nonlinear.round(3).to_string(), flush=True)
    print("\nRESIDUAL DIAGNOSTICS", flush=True)
    print(residual_tests.round(3).to_string(), flush=True)
    print(f"\nWritten to {output_dir.resolve()}", flush=True)


if __name__ == "__main__":
    main()
