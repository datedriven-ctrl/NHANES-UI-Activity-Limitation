"""
Step 6: Subgroup & Fairness Analyses, Comprehensive Sensitivity Analyses
(KIQ052>=3, Survey-Weighted Metrics, Complete-Case, Incl. KIQ046, Non-Urologic-Only),
and Cross-Validated Intercept-Only Calibration Updating for Val 2 (2021-2023 ACASI).

Outputs:
  code/results/step6_subgroups_sensitivity/
    - Table3_Subgroups_and_Sensitivity.xlsx
    - Figure8_Subgroup_Forest_Plot.png / .pdf
    - Figure9_Sensitivity_and_Recalibration.png / .pdf
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from scipy import stats
from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, f1_score, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT / "code" / "dataset" / "processed" / "nhanes_ui_cohort_2007_2023.xlsx"
SENS_K46_CSV = PROJECT_ROOT / "code" / "dataset" / "processed" / "nhanes_ui_sens_incl_kiq046_2007_2020.csv"
SENS_K46_XLSX = PROJECT_ROOT / "code" / "dataset" / "processed" / "nhanes_ui_sens_incl_kiq046_2007_2020.xlsx"
STEP4_DIR = PROJECT_ROOT / "code" / "results" / "step4_modeling"
OUT_DIR = PROJECT_ROOT / "code" / "results" / "step6_subgroups_sensitivity"

RANDOM_STATE = 42
TARGET_PRIMARY = "y_any_limit"
TARGET_MODSEV = "y_mod_sev_limit"


def safe_log1p(X: np.ndarray) -> np.ndarray:
    """Needed for unpickling Model B inside Step 4 joblib artifacts."""
    return np.log1p(np.maximum(X, 0.0))


# ---------------------------------------------------------------------------
# Fast DeLong AUROC + 95% CI & Calibration Utilities
# ---------------------------------------------------------------------------
def _compute_midrank(x: np.ndarray) -> np.ndarray:
    J = np.argsort(x)
    Z = x[J]
    N = len(x)
    T = np.zeros(N, dtype=float)
    i = 0
    while i < N:
        j = i
        while j < N and Z[j] == Z[i]:
            j += 1
        T[i:j] = 0.5 * (i + j - 1) + 1.0
        i = j
    T2 = np.empty(N, dtype=float)
    T2[J] = T
    return T2


def delong_auc_ci(y_true: np.ndarray, y_prob: np.ndarray, alpha: float = 0.95) -> Tuple[float, float, float]:
    m = int(y_true.sum())
    n = len(y_true) - m
    if m < 2 or n < 2:
        return np.nan, np.nan, np.nan
    order = np.argsort(-y_true)
    preds_sorted = y_prob[order]
    tx = _compute_midrank(preds_sorted[:m])
    ty = _compute_midrank(preds_sorted[m:])
    tz = _compute_midrank(preds_sorted)
    auc = float(tz[:m].sum() / (m * n) - (m + 1.0) / (2.0 * n))
    v01 = (tz[:m] - tx) / n
    v10 = 1.0 - (tz[m:] - ty) / m
    var = float(np.var(v01, ddof=1) / m + np.var(v10, ddof=1) / n)
    se = np.sqrt(max(var, 0.0))
    z = stats.norm.ppf(1.0 - (1.0 - alpha) / 2.0)
    return auc, max(0.0, auc - z * se), min(1.0, auc + z * se)


def calibration_intercept_slope(y_true: np.ndarray, y_prob: np.ndarray) -> Tuple[float, float]:
    p = np.clip(y_prob, 1e-6, 1.0 - 1e-6)
    logit_p = np.log(p / (1.0 - p))
    lr = LogisticRegression(C=1e9, solver="lbfgs", max_iter=1000)
    lr.fit(logit_p.reshape(-1, 1), y_true)
    slope = float(lr.coef_[0, 0])
    a = 0.0
    for _ in range(20):
        pr = 1.0 / (1.0 + np.exp(-(a + logit_p)))
        grad = np.sum(y_true - pr)
        hess = np.sum(pr * (1.0 - pr))
        if hess < 1e-12:
            break
        a += grad / hess
    return float(a), slope


def find_youden_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    fpr, tpr, thresholds = roc_curve(y_true, y_prob)
    return float(thresholds[int(np.argmax(tpr - fpr))])


def build_preprocessor(feats: List[str], nominal_cols: List[str]) -> ColumnTransformer:
    nom = [f for f in feats if f in nominal_cols]
    num = [f for f in feats if f not in nominal_cols]
    transformers = []
    if num:
        transformers.append(
            ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num)
        )
    if nom:
        transformers.append(
            (
                "cat",
                Pipeline(
                    [
                        ("imp", SimpleImputer(strategy="most_frequent")),
                        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                nom,
            )
        )
    return ColumnTransformer(transformers=transformers, remainder="drop")


def make_catboost() -> CatBoostClassifier:
    return CatBoostClassifier(
        iterations=500,
        learning_rate=0.03,
        depth=5,
        l2_leaf_reg=5.0,
        random_seed=RANDOM_STATE,
        verbose=0,
        thread_count=-1,
    )


def eval_subgroup_slice(y: np.ndarray, p: np.ndarray, thr: float) -> Dict[str, object]:
    auc, lo, hi = delong_auc_ci(y, p)
    yp = (p >= thr).astype(int)
    tp = int(((yp == 1) & (y == 1)).sum())
    tn = int(((yp == 0) & (y == 0)).sum())
    fp = int(((yp == 1) & (y == 0)).sum())
    fn = int(((yp == 0) & (y == 1)).sum())
    return {
        "N": len(y),
        "Events_n": int(y.sum()),
        "Event_Rate_Pct": round(float(y.mean() * 100.0), 1),
        "AUROC": round(auc, 4),
        "AUROC_lo": round(lo, 4),
        "AUROC_hi": round(hi, 4),
        "AUROC_95CI": f"{auc:.4f} ({lo:.4f}–{hi:.4f})",
        "Accuracy": round(accuracy_score(y, yp), 4),
        "Sensitivity": round(tp / (tp + fn), 4) if (tp + fn) else np.nan,
        "Specificity": round(tn / (tn + fp), 4) if (tn + fp) else np.nan,
        "F1": round(f1_score(y, yp, zero_division=0), 4),
        "Brier": round(brier_score_loss(y, p), 4),
    }


def run_subgroup_analyses(
    val1: pd.DataFrame,
    val2: pd.DataFrame,
    p_v1: np.ndarray,
    p_v2: np.ndarray,
    thr: float,
) -> pd.DataFrame:
    subgroup_defs = [
        ("Overall", "All Patients", lambda d: np.ones(len(d), dtype=bool)),
        ("Sex", "Male", lambda d: (d["sex_female"] == 0).to_numpy()),
        ("Sex", "Female", lambda d: (d["sex_female"] == 1).to_numpy()),
        ("Age Group", "20–64 years (Working-age)", lambda d: (d["age"] < 65).to_numpy()),
        ("Age Group", "≥65 years (Older adults)", lambda d: (d["age"] >= 65).to_numpy()),
        ("UI Subtype", "Pure Stress UI (SUI)", lambda d: (d["ui_subtype"] == 1).to_numpy()),
        ("UI Subtype", "Pure Urge UI (UUI)", lambda d: (d["ui_subtype"] == 2).to_numpy()),
        ("UI Subtype", "Mixed UI (MUI)", lambda d: (d["ui_subtype"] == 3).to_numpy()),
        ("Race/Ethnicity", "Non-Hispanic White", lambda d: (d["race_eth"] == 3).to_numpy()),
        ("Race/Ethnicity", "Non-Hispanic Black", lambda d: (d["race_eth"] == 4).to_numpy()),
        ("Race/Ethnicity", "Mexican American", lambda d: (d["race_eth"] == 1).to_numpy()),
        ("Race/Ethnicity", "Other Hispanic", lambda d: (d["race_eth"] == 2).to_numpy()),
        ("Race/Ethnicity", "Other / Multiracial", lambda d: (d["race_eth"] == 5).to_numpy()),
    ]

    rows = []
    for cname, d, probs in [
        ("Val1_2017_2020", val1, p_v1),
        ("Val2_2021_2023", val2, p_v2),
    ]:
        y_all = d[TARGET_PRIMARY].to_numpy(int)
        for grp, sub_lbl, fn in subgroup_defs:
            m = fn(d)
            res = eval_subgroup_slice(y_all[m], probs[m], thr)
            rows.append({"Cohort": cname, "Subgroup_Category": grp, "Subgroup": sub_lbl, **res})
    return pd.DataFrame(rows)


def run_cv_and_external(
    dev: pd.DataFrame,
    val1: pd.DataFrame,
    val2: pd.DataFrame | None,
    feats: List[str],
    nominal_cols: List[str],
    target_col: str,
    label: str,
) -> List[Dict[str, object]]:
    skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=RANDOM_STATE)
    y_dev = dev[target_col].to_numpy(int)
    oof = np.zeros(len(dev), dtype=float)
    for tr, va in skf.split(dev[feats], y_dev):
        pipe = Pipeline([("prep", build_preprocessor(feats, nominal_cols)), ("clf", make_catboost())])
        pipe.fit(dev[feats].iloc[tr], y_dev[tr])
        oof[va] = pipe.predict_proba(dev[feats].iloc[va])[:, 1]

    pipe_full = Pipeline([("prep", build_preprocessor(feats, nominal_cols)), ("clf", make_catboost())])
    pipe_full.fit(dev[feats], y_dev)
    thr = find_youden_threshold(y_dev, oof)

    out_rows = []
    for cname, d, probs in [
        ("Dev_2007_2016", dev, oof),
        ("Val1_2017_2020", val1, pipe_full.predict_proba(val1[feats])[:, 1]),
    ] + ([("Val2_2021_2023", val2, pipe_full.predict_proba(val2[feats])[:, 1])] if val2 is not None else []):
        m = eval_subgroup_slice(d[target_col].to_numpy(int), probs, thr)
        out_rows.append({"Analysis": label, "Cohort": cname, **m})
    return out_rows


def run_val2_intercept_recalibration(y_v2: np.ndarray, p_v2: np.ndarray, thr_dev: float) -> Tuple[np.ndarray, pd.DataFrame]:
    """
    TRIPOD Level-1 Updating (Intercept-only recalibration) using 5-fold stratified CV
    on Val 2 so recalibrated probabilities are strictly out-of-fold (zero optimism).
    """
    p_clip = np.clip(p_v2, 1e-6, 1.0 - 1e-6)
    logit_p = np.log(p_clip / (1.0 - p_clip))
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    p_recal = np.zeros_like(p_v2)
    alphas = []

    for tr, va in skf.split(logit_p.reshape(-1, 1), y_v2):
        # Solve scalar intercept a on tr fold only: logit(P) = a + logit_p
        a = 0.0
        for _ in range(20):
            pr = 1.0 / (1.0 + np.exp(-(a + logit_p[tr])))
            grad = np.sum(y_v2[tr] - pr)
            hess = np.sum(pr * (1.0 - pr))
            if hess < 1e-12:
                break
            a += grad / hess
        alphas.append(a)
        p_recal[va] = 1.0 / (1.0 + np.exp(-(a + logit_p[va])))

    mean_alpha = float(np.mean(alphas))
    citl_before, slope_before = calibration_intercept_slope(y_v2, p_v2)
    citl_after, slope_after = calibration_intercept_slope(y_v2, p_recal)

    auc_b, lo_b, hi_b = delong_auc_ci(y_v2, p_v2)
    auc_a, lo_a, hi_a = delong_auc_ci(y_v2, p_recal)
    # Re-center decision threshold on log-odds scale by same mean_alpha
    thr_logit = np.log(thr_dev / (1.0 - thr_dev))
    thr_recal = float(1.0 / (1.0 + np.exp(-(thr_logit + mean_alpha))))

    rows = [
        {
            "Stage": "Before Recalibration (Frozen Dev Model)",
            "Intercept_Shift_Alpha": 0.0,
            "AUROC_95CI": f"{auc_b:.4f} ({lo_b:.4f}–{hi_b:.4f})",
            "Brier_Score": round(brier_score_loss(y_v2, p_v2), 4),
            "Cal_Intercept_CITL": round(citl_before, 4),
            "Cal_Slope": round(slope_before, 4),
            "Mean_Pred_Prob_Pct": round(float(p_v2.mean() * 100), 2),
            "Observed_Rate_Pct": round(float(y_v2.mean() * 100), 2),
            "Accuracy_at_DevThr": round(accuracy_score(y_v2, (p_v2 >= thr_dev).astype(int)), 4),
        },
        {
            "Stage": "After Intercept-Only Updating (5-fold OOF)",
            "Intercept_Shift_Alpha": round(mean_alpha, 4),
            "AUROC_95CI": f"{auc_a:.4f} ({lo_a:.4f}–{hi_a:.4f})",
            "Brier_Score": round(brier_score_loss(y_v2, p_recal), 4),
            "Cal_Intercept_CITL": round(citl_after, 4),
            "Cal_Slope": round(slope_after, 4),
            "Mean_Pred_Prob_Pct": round(float(p_recal.mean() * 100), 2),
            "Observed_Rate_Pct": round(float(y_v2.mean() * 100), 2),
            "Accuracy_at_ShiftedThr": round(accuracy_score(y_v2, (p_recal >= thr_recal).astype(int)), 4),
        },
    ]
    return p_recal, pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def plot_figure8_forest(sub_df: pd.DataFrame) -> None:
    setup_style()
    v1 = sub_df[sub_df["Cohort"] == "Val1_2017_2020"].reset_index(drop=True)
    v2 = sub_df[sub_df["Cohort"] == "Val2_2021_2023"].reset_index(drop=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 7.6), dpi=300, sharey=True)
    y_pos = np.arange(len(v1))

    for ax, d, col, title in [
        (ax1, v1, "#2CA02C", "A. Temporal Val 1 (2017–2020, Interviewer-Administered)"),
        (ax2, v2, "#D62728", "B. Temporal Val 2 (2021–2023, Self-Administered)"),
    ]:
        overall_auc = float(d.loc[0, "AUROC"])
        ax.axvline(overall_auc, color=col, ls="--", lw=1.2, alpha=0.65, label=f"Overall AUROC ({overall_auc:.3f})")
        for i, r in d.iterrows():
            au, lo, hi = r["AUROC"], r["AUROC_lo"], r["AUROC_hi"]
            ms = 7.5 if i == 0 else 5.8
            ax.errorbar(
                au, i, xerr=[[au - lo], [hi - au]],
                fmt="D" if i == 0 else "o",
                color="#111111" if i == 0 else col,
                ecolor="#444444" if i == 0 else col,
                elinewidth=1.7, capsize=3.5, markersize=ms,
            )
            ax.text(
                hi + 0.008, i,
                f"{au:.3f} ({lo:.3f}–{hi:.3f})  [n={int(r['N'])}]",
                va="center", fontsize=8.0, fontweight="bold" if i == 0 else "normal",
            )
        ax.set_xlim(0.64, 1.00)
        ax.set_ylim(-0.7, len(v1) + 0.15)
        ax.set_xlabel("AUROC (95% CI)")
        ax.set_title(title, pad=10)
        ax.grid(axis="x", alpha=0.22)
        ax.legend(loc="lower left", fontsize=8.3, frameon=True, framealpha=0.95)

    # Custom y-tick labels with category prefixes
    ylabels = []
    for _, r in v1.iterrows():
        if r["Subgroup_Category"] == "Overall":
            ylabels.append("OVERALL COHORT")
        else:
            ylabels.append(f"{r['Subgroup_Category']}: {r['Subgroup']}")
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(ylabels, fontsize=9.0)
    ax1.invert_yaxis()
    # Horizontal separators between categories
    for sep in [0.5, 2.5, 4.5, 7.5]:
        ax1.axhline(sep, color="#dddddd", lw=1.0)
        ax2.axhline(sep, color="#dddddd", lw=1.0)

    fig.suptitle("Subgroup Performance and Algorithmic Fairness Across External Validation Cohorts (CatBoost Model A)", fontsize=12, fontweight="bold", y=1.01)
    plt.tight_layout()
    fig.savefig(OUT_DIR / "Figure8_Subgroup_Forest_Plot.png", dpi=300, bbox_inches="tight")
    fig.savefig(OUT_DIR / "Figure8_Subgroup_Forest_Plot.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_figure9_sensitivity_recal(
    y_v2: np.ndarray,
    p_v2: np.ndarray,
    p_v2_recal: np.ndarray,
    sens_df: pd.DataFrame,
) -> None:
    setup_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.2, 5.8), dpi=300, gridspec_kw={"width_ratios": [1.0, 1.35]})

    # Panel A: Val 2 Calibration Before vs After Intercept Updating
    fp_b, mp_b = calibration_curve(y_v2, p_v2, n_bins=10, strategy="quantile")
    fp_a, mp_a = calibration_curve(y_v2, p_v2_recal, n_bins=10, strategy="quantile")
    brier_b = brier_score_loss(y_v2, p_v2)
    brier_a = brier_score_loss(y_v2, p_v2_recal)

    ax1.plot([0, 1], [0, 1], "--", color="gray", lw=1.2, label="Perfect Calibration")
    ax1.plot(mp_b, fp_b, marker="^", lw=2.2, ms=6, color="#D62728", label=f"Before Updating (Brier={brier_b:.3f})")
    ax1.plot(mp_a, fp_a, marker="o", lw=2.2, ms=6, color="#2CA02C", label=f"After Intercept Updating (Brier={brier_a:.3f})")
    ax1.set_title("A. Val 2 (2021–2023 Self-Administered) Intercept Recalibration", pad=10)
    ax1.set_xlabel("Mean Predicted Probability")
    ax1.set_ylabel("Observed Event Frequency")
    ax1.set_xlim(-0.02, 1.02)
    ax1.set_ylim(-0.02, 1.02)
    ax1.legend(loc="upper left", frameon=True, framealpha=0.95)
    ax1.grid(alpha=0.22)

    # Panel B: Sensitivity Analysis AUROC Grouped Bar Chart
    analyses = list(dict.fromkeys(sens_df["Analysis"]))
    y_pos = np.arange(len(analyses))
    h = 0.25
    cohort_cfg = [
        ("Dev_2007_2016", -h, "#4E79A7", "Dev 2007–2016 (CV)"),
        ("Val1_2017_2020", 0.0, "#59A14F", "Val 1: 2017–2020"),
        ("Val2_2021_2023", +h, "#E15759", "Val 2: 2021–2023"),
    ]
    for cname, offset, col, lbl in cohort_cfg:
        vals = []
        for an in analyses:
            m = sens_df[(sens_df["Analysis"] == an) & (sens_df["Cohort"] == cname)]
            vals.append(float(m["AUROC"].iloc[0]) if len(m) else np.nan)
        bars = ax2.barh(y_pos + offset, vals, height=h, color=col, alpha=0.9, label=lbl)
        for b, v in zip(bars, vals):
            if np.isfinite(v):
                ax2.text(v + 0.004, b.get_y() + b.get_height() / 2, f"{v:.3f}", va="center", fontsize=7.6)

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(analyses, fontsize=8.8)
    ax2.invert_yaxis()
    ax2.set_xlim(0.60, 0.92)
    ax2.set_xlabel("AUROC")
    ax2.set_title("B. Comprehensive Sensitivity Analyses (CatBoost)", pad=10)
    ax2.legend(loc="lower right", fontsize=8.2, frameon=True, framealpha=0.95)
    ax2.grid(axis="x", alpha=0.22)

    plt.tight_layout(pad=1.8)
    fig.savefig(OUT_DIR / "Figure9_Sensitivity_and_Recalibration.png", dpi=300, bbox_inches="tight")
    fig.savefig(OUT_DIR / "Figure9_Sensitivity_and_Recalibration.pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_excel(DATA_PATH, sheet_name="All_UI_Patients")
    art = joblib.load(STEP4_DIR / "best_model_artifacts.joblib")
    pred_dev_df = pd.read_excel(STEP4_DIR / "predictions_all_models.xlsx", sheet_name="Dev_OOF_Preds")
    pred_v1_df = pd.read_excel(STEP4_DIR / "predictions_all_models.xlsx", sheet_name="Val1_Preds")
    pred_v2_df = pd.read_excel(STEP4_DIR / "predictions_all_models.xlsx", sheet_name="Val2_Preds")

    tier1_features = art["tier1_features"]
    nominal_cols = art["nominal_cols"]
    best_name = art["best_model_name"]
    thr_primary = float(art["thresholds_model_a"][best_name])

    dev = df[df["cohort"] == "Dev_2007_2016"].reset_index(drop=True)
    val1 = df[df["cohort"] == "Val1_2017_2020"].reset_index(drop=True)
    val2 = df[df["cohort"] == "Val2_2021_2023"].reset_index(drop=True)

    p_dev = pred_dev_df["probA_CatBoost"].to_numpy(float)
    p_v1 = pred_v1_df["probA_CatBoost"].to_numpy(float)
    p_v2 = pred_v2_df["probA_CatBoost"].to_numpy(float)

    # 1. Subgroup & Fairness Analyses
    print("Running Subgroup & Fairness Analyses on Val 1 & Val 2...")
    sub_df = run_subgroup_analyses(val1, val2, p_v1, p_v2, thr_primary)
    print("\n=== SUBGROUP AUROC SUMMARY (VAL 1 vs VAL 2) ===")
    piv = sub_df.pivot(index=["Subgroup_Category", "Subgroup"], columns="Cohort", values="AUROC_95CI")
    print(piv.to_string())

    # 2. Sensitivity Analyses
    sens_rows: List[Dict[str, object]] = []

    # 2.0 Primary Reference (Unweighted KIQ052 >= 2)
    for cname, d, p in [("Dev_2007_2016", dev, p_dev), ("Val1_2017_2020", val1, p_v1), ("Val2_2021_2023", val2, p_v2)]:
        m = eval_subgroup_slice(d[TARGET_PRIMARY].to_numpy(int), p, thr_primary)
        sens_rows.append({"Analysis": "1. Primary Model (KIQ052 ≥ 2)", "Cohort": cname, **m})

    # 2.1 Complex Survey-Weighted Evaluation
    print("\nComputing NHANES Survey-Weighted AUROC & Brier Score...")
    for cname, d, p in [("Dev_2007_2016", dev, p_dev), ("Val1_2017_2020", val1, p_v1), ("Val2_2021_2023", val2, p_v2)]:
        y = d[TARGET_PRIMARY].to_numpy(int)
        w = d["wt_mec"].to_numpy(float)
        valid_w = np.isfinite(w) & (w > 0)
        w_auc = roc_auc_score(y[valid_w], p[valid_w], sample_weight=w[valid_w])
        w_brier = brier_score_loss(y[valid_w], p[valid_w], sample_weight=w[valid_w])
        yp = (p[valid_w] >= thr_primary).astype(int)
        w_acc = accuracy_score(y[valid_w], yp, sample_weight=w[valid_w])
        sens_rows.append(
            {
                "Analysis": "2. Survey-Weighted Metrics",
                "Cohort": cname,
                "N": int(valid_w.sum()),
                "Events_n": int(y[valid_w].sum()),
                "Event_Rate_Pct": round(float(np.average(y[valid_w], weights=w[valid_w]) * 100), 1),
                "AUROC": round(float(w_auc), 4),
                "AUROC_lo": np.nan,
                "AUROC_hi": np.nan,
                "AUROC_95CI": f"{w_auc:.4f} (weighted)",
                "Accuracy": round(float(w_acc), 4),
                "Sensitivity": np.nan,
                "Specificity": np.nan,
                "F1": np.nan,
                "Brier": round(float(w_brier), 4),
            }
        )

    # 2.2 Alternative Outcome Cutoff: Moderate-to-Severe Limitation (KIQ052 >= 3)
    print("Running Sensitivity 3: Moderate-to-Severe Outcome (KIQ052 >= 3)...")
    sens_rows.extend(
        run_cv_and_external(dev, val1, val2, tier1_features, nominal_cols, TARGET_MODSEV, "3. Alt Outcome: Mod-Sev (KIQ052 ≥ 3)")
    )

    # 2.3 Complete-Case Analysis (No Imputation)
    print("Running Sensitivity 4: Complete-Case Analysis (Zero Missing Values)...")
    dev_cc = dev.dropna(subset=tier1_features).reset_index(drop=True)
    v1_cc = val1.dropna(subset=tier1_features).reset_index(drop=True)
    v2_cc = val2.dropna(subset=tier1_features).reset_index(drop=True)
    sens_rows.extend(
        run_cv_and_external(dev_cc, v1_cc, v2_cc, tier1_features, nominal_cols, TARGET_PRIMARY, "4. Complete-Case (No Imputation)")
    )

    # 2.4 Include Isolated KIQ046=1 (2007-2020)
    print("Running Sensitivity 5: Including Isolated KIQ046=1 (2007-2020)...")
    if SENS_K46_XLSX.exists():
        df_k46 = pd.read_excel(SENS_K46_XLSX)
    elif SENS_K46_CSV.exists():
        df_k46 = pd.read_csv(SENS_K46_CSV)
    else:
        df_k46 = None

    if df_k46 is not None:
        dev_k46 = df_k46[df_k46["cohort"] == "Dev_2007_2016"].reset_index(drop=True)
        v1_k46 = df_k46[df_k46["cohort"] == "Val1_2017_2020"].reset_index(drop=True)
        sens_rows.extend(
            run_cv_and_external(dev_k46, v1_k46, None, tier1_features, nominal_cols, TARGET_PRIMARY, "5. Incl. Other-Leakage UI (07–20)")
        )

    # 2.5 Non-Urologic-Only Clinical Model (Excluding all 5 Urologic Symptom Features)
    print("Running Sensitivity 6: Non-Urologic Factors Only (28 features)...")
    uro_feats = {"ui_subtype", "ui_freq", "ui_amount", "sandvik_ssi", "nocturia_n"}
    non_uro_feats = [f for f in tier1_features if f not in uro_feats]
    sens_rows.extend(
        run_cv_and_external(dev, val1, val2, non_uro_feats, nominal_cols, TARGET_PRIMARY, "6. Non-Urologic Factors Only (28)")
    )

    sens_df = pd.DataFrame(sens_rows)
    print("\n=== SENSITIVITY ANALYSES SUMMARY ===")
    print(sens_df[["Analysis", "Cohort", "N", "AUROC_95CI", "Accuracy", "Brier"]].to_string(index=False))

    # 3. Val 2 Intercept-Only Calibration Updating
    print("\nRunning TRIPOD Level-1 Intercept Updating on Val 2 (2021-2023 ACASI)...")
    y_v2 = val2[TARGET_PRIMARY].to_numpy(int)
    p_v2_recal, recal_df = run_val2_intercept_recalibration(y_v2, p_v2, thr_primary)
    print("\n=== VAL 2 INTERCEPT RECALIBRATION AUDIT ===")
    print(recal_df.to_string(index=False))

    # Export Excel
    out_xlsx = OUT_DIR / "Table3_Subgroups_and_Sensitivity.xlsx"
    with pd.ExcelWriter(out_xlsx, engine="openpyxl") as writer:
        sub_df.to_excel(writer, sheet_name="Table3A_Subgroups_Val1_Val2", index=False)
        sens_df.to_excel(writer, sheet_name="Table3B_Sensitivity_Summary", index=False)
        recal_df.to_excel(writer, sheet_name="Val2_Recalibration_Audit", index=False)

    # Plots
    plot_figure8_forest(sub_df)
    plot_figure9_sensitivity_recal(y_v2, p_v2, p_v2_recal, sens_df)
    print(f"\nAll Step 6 outputs saved to: {OUT_DIR}")


if __name__ == "__main__":
    main()
