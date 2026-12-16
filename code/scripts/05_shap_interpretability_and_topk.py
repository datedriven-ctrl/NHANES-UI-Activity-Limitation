"""
Step 5: Exact CatBoost TreeSHAP Interpretability Analysis (Global Importance, Beeswarm,
Non-Linear Dependence/Interactions, Local Patient Waterfalls) & Parsimonious Top-K
Clinical Screening Model Evaluation.

Run with:
  python code/scripts/05_shap_interpretability_and_topk.py

Outputs:
  code/results/step5_shap/
    - Step5_SHAP_and_TopK_Summary.xlsx
    - Figure4_SHAP_Global_Importance.png / .pdf
    - Figure5_SHAP_Dependence_Nonlinear.png / .pdf
    - Figure6_SHAP_Patient_Waterfalls.png / .pdf
    - Figure7_Parsimonious_TopK_Curve.png / .pdf
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from scipy import stats
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT / "code" / "dataset" / "processed" / "nhanes_ui_cohort_2007_2023.xlsx"
STEP4_DIR = PROJECT_ROOT / "code" / "results" / "step4_modeling"
OUT_DIR = PROJECT_ROOT / "code" / "results" / "step5_shap"

RANDOM_STATE = 42
TARGET_COL = "y_any_limit"


def safe_log1p(X: np.ndarray) -> np.ndarray:
    """Needed for unpickling Model B FunctionTransformer inside joblib artifacts."""
    return np.log1p(np.maximum(X, 0.0))

PRETTY_NAMES: Dict[str, str] = {
    "ui_freq": "Leakage Frequency",
    "ui_amount": "Leakage Amount",
    "sandvik_ssi": "Sandvik Severity Index",
    "ui_subtype": "UI Subtype (SUI/UUI/MUI)",
    "nocturia_n": "Nocturia Episodes/Night",
    "ckd_self": "Kidney Disease History",
    "phq9_score": "PHQ-9 Depression Score",
    "gen_health": "Self-Rated General Health",
    "mental_health_visit": "Mental Health Visit (12 mo)",
    "age": "Age (years)",
    "sex_female": "Sex (Female)",
    "race_eth": "Race / Ethnicity",
    "education": "Education Level",
    "marital": "Marital Status",
    "pir": "Family Poverty-Income Ratio",
    "bmi": "BMI (kg/m²)",
    "waist_cm": "Waist Circumference (cm)",
    "smoking_status": "Smoking Status",
    "alcohol_use": "Alcohol Use",
    "sedentary_min": "Sedentary Time (min/day)",
    "sleep_hours": "Weekday Sleep (hours)",
    "hx_hypertension": "Hypertension",
    "hx_hyperchol": "Hypercholesterolemia",
    "hx_diabetes": "Diabetes",
    "hx_arthritis": "Arthritis",
    "hx_asthma": "Asthma",
    "hx_copd": "COPD / Chronic Bronchitis",
    "hx_cvd": "Cardiovascular Disease",
    "hx_stroke": "Stroke",
    "hx_thyroid": "Thyroid Disease",
    "hx_liver": "Liver Condition",
    "hx_cancer": "History of Malignancy",
    "rx_count_cat": "Prescription Med Count (0–5+)",
}

DOMAIN_MAP: Dict[str, str] = {
    "ui_freq": "Urologic Symptoms",
    "ui_amount": "Urologic Symptoms",
    "sandvik_ssi": "Urologic Symptoms",
    "ui_subtype": "Urologic Symptoms",
    "nocturia_n": "Urologic Symptoms",
    "ckd_self": "Comorbidities & Meds",
    "phq9_score": "Mental & General Health",
    "gen_health": "Mental & General Health",
    "mental_health_visit": "Mental & General Health",
    "age": "Demographics & SES",
    "sex_female": "Demographics & SES",
    "race_eth": "Demographics & SES",
    "education": "Demographics & SES",
    "marital": "Demographics & SES",
    "pir": "Demographics & SES",
    "bmi": "Lifestyle & Anthropometrics",
    "waist_cm": "Lifestyle & Anthropometrics",
    "smoking_status": "Lifestyle & Anthropometrics",
    "alcohol_use": "Lifestyle & Anthropometrics",
    "sedentary_min": "Lifestyle & Anthropometrics",
    "sleep_hours": "Lifestyle & Anthropometrics",
    "hx_hypertension": "Comorbidities & Meds",
    "hx_hyperchol": "Comorbidities & Meds",
    "hx_diabetes": "Comorbidities & Meds",
    "hx_arthritis": "Comorbidities & Meds",
    "hx_asthma": "Comorbidities & Meds",
    "hx_copd": "Comorbidities & Meds",
    "hx_cvd": "Comorbidities & Meds",
    "hx_stroke": "Comorbidities & Meds",
    "hx_thyroid": "Comorbidities & Meds",
    "hx_liver": "Comorbidities & Meds",
    "hx_cancer": "Comorbidities & Meds",
    "rx_count_cat": "Comorbidities & Meds",
}

DOMAIN_COLORS: Dict[str, str] = {
    "Urologic Symptoms": "#D62728",
    "Mental & General Health": "#9467BD",
    "Demographics & SES": "#1F77B4",
    "Lifestyle & Anthropometrics": "#2CA02C",
    "Comorbidities & Meds": "#FF7F0E",
}


# ---------------------------------------------------------------------------
# Fast Paired DeLong Test (for Top-K vs Full 33 comparison)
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


def delong_paired_p(y_true: np.ndarray, prob1: np.ndarray, prob2: np.ndarray) -> float:
    order = np.argsort(-y_true)
    m = int(y_true.sum())
    n = len(y_true) - m
    preds_sorted = np.vstack([prob1[order], prob2[order]])
    pos, neg = preds_sorted[:, :m], preds_sorted[:, m:]
    tx = np.vstack([_compute_midrank(pos[r]) for r in range(2)])
    ty = np.vstack([_compute_midrank(neg[r]) for r in range(2)])
    tz = np.vstack([_compute_midrank(preds_sorted[r]) for r in range(2)])
    aucs = tz[:, :m].sum(axis=1) / (m * n) - (m + 1.0) / (2.0 * n)
    v01 = (tz[:, :m] - tx) / n
    v10 = 1.0 - (tz[:, m:] - ty) / m
    cov = np.cov(v01) / m + np.cov(v10) / n
    var_diff = float(cov[0, 0] + cov[1, 1] - 2.0 * cov[0, 1])
    if var_diff <= 1e-15:
        return 1.0
    z = float(aucs[1] - aucs[0]) / np.sqrt(var_diff)
    return float(2.0 * (1.0 - stats.norm.cdf(abs(z))))


# ---------------------------------------------------------------------------
# Exact CatBoost TreeSHAP + Additive Aggregation to Base Features
# ---------------------------------------------------------------------------
def compute_aggregated_shap(
    pipe: Pipeline,
    X_df: pd.DataFrame,
    base_features: List[str],
    nominal_cols: List[str],
) -> Tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """
    Compute exact TreeSHAP values from fitted CatBoost pipeline and sum one-hot
    dummy SHAP contributions back to their parent original clinical feature.
    Returns: (shap_base_df, base_values, pred_probs)
    """
    prep = pipe.named_steps["prep"]
    cb: CatBoostClassifier = pipe.named_steps["clf"]

    X_trans = prep.transform(X_df)
    trans_names = list(prep.get_feature_names_out())
    shap_raw = cb.get_feature_importance(Pool(X_trans), type="ShapValues")
    shap_vals = shap_raw[:, :-1]
    base_vals = shap_raw[:, -1]

    # Verify exact additivity against CatBoost raw margin
    raw_margin = cb.predict(X_trans, prediction_type="RawFormulaVal")
    max_err = float(np.max(np.abs((shap_vals.sum(axis=1) + base_vals) - raw_margin)))
    assert max_err < 1e-4, f"SHAP additivity error too large: {max_err}"
    probs = cb.predict_proba(X_trans)[:, 1]

    # Map transformed column names back to base clinical feature names
    agg = {f: np.zeros(len(X_df), dtype=float) for f in base_features}
    for j, tname in enumerate(trans_names):
        # ColumnTransformer names look like 'num__age' or 'cat__ui_subtype_3.0'
        clean = tname.split("__", 1)[1] if "__" in tname else tname
        matched = None
        if clean in agg:
            matched = clean
        else:
            for nom in nominal_cols:
                if clean.startswith(f"{nom}_"):
                    matched = nom
                    break
        assert matched is not None, f"Unmapped transformed feature: {tname}"
        agg[matched] += shap_vals[:, j]

    return pd.DataFrame(agg, index=X_df.index), base_vals, probs


# ---------------------------------------------------------------------------
# Publication Figures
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


def plot_figure4_global_shap(
    shap_ext: pd.DataFrame,
    X_ext: pd.DataFrame,
    imp_df: pd.DataFrame,
) -> None:
    setup_style()
    top15 = imp_df.head(15).copy()
    feats = list(top15["feature"])

    fig, (ax_bar, ax_bee) = plt.subplots(
        1, 2, figsize=(15.5, 7.2), dpi=300, gridspec_kw={"width_ratios": [1.0, 1.25]}
    )

    # Panel A: Mean |SHAP| horizontal bars colored by clinical domain
    y_pos = np.arange(len(feats))
    bar_colors = [DOMAIN_COLORS[DOMAIN_MAP[f]] for f in feats]
    ax_bar.barh(y_pos, top15["Ext_MeanAbsSHAP"], color=bar_colors, height=0.68, alpha=0.9)
    for i, val in enumerate(top15["Ext_MeanAbsSHAP"]):
        ax_bar.text(val + 0.008, i, f"{val:.3f}", va="center", fontsize=8.5, fontweight="bold")
    ax_bar.set_yticks(y_pos)
    ax_bar.set_yticklabels([PRETTY_NAMES[f] for f in feats], fontsize=9.5)
    ax_bar.invert_yaxis()
    ax_bar.set_xlabel("Mean |SHAP Value| (Log-Odds Impact)")
    ax_bar.set_title("A. Global Feature Importance (Top 15 Predictors)", pad=10)
    ax_bar.set_xlim(0, float(top15["Ext_MeanAbsSHAP"].max()) * 1.18)
    ax_bar.grid(axis="x", alpha=0.25)

    # Domain legend inside Panel A (bottom right)
    domain_shares = (
        imp_df.groupby("domain")["Ext_MeanAbsSHAP"].sum()
        / imp_df["Ext_MeanAbsSHAP"].sum()
        * 100.0
    ).sort_values(ascending=False)
    handles = [
        plt.Rectangle((0, 0), 1, 1, color=DOMAIN_COLORS[d], alpha=0.9)
        for d in domain_shares.index
    ]
    labels = [f"{d} ({domain_shares[d]:.1f}%)" for d in domain_shares.index]
    ax_bar.legend(handles, labels, title="Clinical Domain Share (All 33)", loc="lower right", fontsize=7.8, title_fontsize=8.2, frameon=True, framealpha=0.95)

    # Panel B: Beeswarm Summary Plot (subsample 1,800 external patients for clean visual density)
    rng = np.random.default_rng(RANDOM_STATE)
    sub_idx = rng.choice(len(shap_ext), size=min(1800, len(shap_ext)), replace=False)
    cmap = plt.cm.coolwarm

    for i, f in enumerate(feats):
        sv = shap_ext[f].to_numpy()[sub_idx]
        fv = X_ext[f].to_numpy(dtype=float)[sub_idx]
        # Robust percentile normalization for color mapping (5th to 95th percentile)
        valid = np.isfinite(fv)
        if valid.any():
            lo, hi = np.nanpercentile(fv, [5, 95])
            if hi <= lo:
                lo, hi = np.nanmin(fv), np.nanmax(fv)
            denom = (hi - lo) if hi > lo else 1.0
            norm_v = np.clip((fv - lo) / denom, 0.0, 1.0)
            norm_v = np.where(valid, norm_v, 0.5)
        else:
            norm_v = np.full_like(sv, 0.5)

        # Density-proportional vertical jitter (beeswarm effect)
        bins = np.linspace(np.percentile(sv, 1), np.percentile(sv, 99), 40)
        if bins[-1] <= bins[0]:
            jitter = rng.uniform(-0.18, 0.18, size=len(sv))
        else:
            b_idx = np.digitize(sv, bins)
            counts = np.bincount(b_idx, minlength=len(bins) + 2)
            rel_d = counts[b_idx] / max(counts.max(), 1)
            jitter = rng.uniform(-0.32, 0.32, size=len(sv)) * np.sqrt(rel_d)

        # Sort by abs(norm_v - 0.5) so extreme colors stay crisp on top
        order = np.argsort(np.abs(norm_v - 0.5))
        ax_bee.scatter(
            sv[order],
            i + jitter[order],
            c=norm_v[order],
            cmap=cmap,
            vmin=0.0,
            vmax=1.0,
            s=8.5,
            alpha=0.72,
            edgecolors="none",
            rasterized=True,
        )

    ax_bee.axvline(0.0, color="#333333", lw=1.0, ls="--", alpha=0.8)
    ax_bee.set_yticks(y_pos)
    ax_bee.set_yticklabels(["" for _ in feats])
    ax_bee.invert_yaxis()
    ax_bee.set_xlabel("SHAP Value (Impact on Log-Odds of Activity Limitation)")
    ax_bee.set_title("B. SHAP Beeswarm Summary (External Validation, n=5,694)", pad=10)
    ax_bee.grid(axis="x", alpha=0.25)

    sm = plt.cm.ScalarMappable(cmap=cmap, norm=mcolors.Normalize(vmin=0, vmax=1))
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax_bee, pad=0.02, fraction=0.035)
    cbar.set_ticks([0.05, 0.95])
    cbar.set_ticklabels(["Low", "High"])
    cbar.set_label("Feature Value", fontsize=9)

    plt.tight_layout(pad=1.8)
    fig.savefig(OUT_DIR / "Figure4_SHAP_Global_Importance.png", dpi=300, bbox_inches="tight")
    fig.savefig(OUT_DIR / "Figure4_SHAP_Global_Importance.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_figure5_dependence(shap_ext: pd.DataFrame, X_ext: pd.DataFrame) -> None:
    setup_style()
    rng = np.random.default_rng(RANDOM_STATE)
    fig, axes = plt.subplots(2, 3, figsize=(16.0, 9.6), dpi=300)

    # Panel A: Sandvik Severity Index colored by PHQ-9
    ax = axes[0, 0]
    m = X_ext["sandvik_ssi"].notna() & X_ext["phq9_score"].notna()
    x = X_ext.loc[m, "sandvik_ssi"].to_numpy()
    y = shap_ext.loc[m, "sandvik_ssi"].to_numpy()
    c = np.clip(X_ext.loc[m, "phq9_score"].to_numpy(), 0, 15)
    xj = x + rng.uniform(-0.22, 0.22, size=len(x))
    sc = ax.scatter(xj, y, c=c, cmap="viridis", s=10, alpha=0.55, edgecolors="none", rasterized=True)
    # Trend median per integer level
    grp = pd.DataFrame({"x": x, "y": y}).groupby("x")["y"].median()
    ax.plot(grp.index, grp.values, color="#D62728", lw=2.3, marker="o", ms=5, label="Median SHAP")
    ax.axhline(0, color="gray", ls="--", lw=1)
    ax.set_title("A. Sandvik Severity Index (Colored by PHQ-9)")
    ax.set_xlabel("Sandvik Incontinence Severity Index (0–12)")
    ax.set_ylabel("SHAP Value (Log-Odds)")
    cb = fig.colorbar(sc, ax=ax, pad=0.02, fraction=0.045)
    cb.set_label("PHQ-9 Score (capped 15)", fontsize=8)
    ax.grid(alpha=0.2)

    # Panel B: PHQ-9 Depression Score colored by UI Subtype
    ax = axes[0, 1]
    m = X_ext["phq9_score"].notna()
    x = X_ext.loc[m, "phq9_score"].to_numpy()
    y = shap_ext.loc[m, "phq9_score"].to_numpy()
    sub_t = X_ext.loc[m, "ui_subtype"].to_numpy()
    sub_colors = {1: "#1F77B4", 2: "#2CA02C", 3: "#D62728"}
    sub_labels = {1: "SUI only", 2: "UUI only", 3: "Mixed UI"}
    for k in [1, 2, 3]:
        mk = sub_t == k
        ax.scatter(
            x[mk] + rng.uniform(-0.2, 0.2, size=mk.sum()),
            y[mk],
            color=sub_colors[k],
            s=9,
            alpha=0.35,
            edgecolors="none",
            label=sub_labels[k],
            rasterized=True,
        )
    grp = pd.DataFrame({"x": np.round(x), "y": y}).groupby("x")["y"].median()
    grp = grp[grp.index <= 22]
    ax.plot(grp.index, grp.values, color="black", lw=2.3, label="Median SHAP")
    ax.axvline(10, color="#9467BD", ls=":", lw=1.6, label="Clinical Depression (PHQ-9 ≥ 10)")
    ax.axhline(0, color="gray", ls="--", lw=1)
    ax.set_title("B. PHQ-9 Depression Score")
    ax.set_xlabel("PHQ-9 Total Score (0–27)")
    ax.set_ylabel("SHAP Value (Log-Odds)")
    ax.set_xlim(-0.8, 24)
    ax.legend(loc="lower right", fontsize=7.5, frameon=True)
    ax.grid(alpha=0.2)

    # Panel C: UI Subtype (SUI vs UUI vs MUI) boxplot + strip
    ax = axes[0, 2]
    data_sub = [shap_ext.loc[X_ext["ui_subtype"] == k, "ui_subtype"].to_numpy() for k in [1, 2, 3]]
    bp = ax.boxplot(data_sub, positions=[1, 2, 3], widths=0.45, patch_artist=True, showfliers=False)
    for patch, col in zip(bp["boxes"], ["#4E79A7", "#59A14F", "#E15759"]):
        patch.set_facecolor(col)
        patch.set_alpha(0.75)
    for k, vals in enumerate(data_sub, start=1):
        samp = rng.choice(vals, size=min(400, len(vals)), replace=False)
        ax.scatter(k + rng.uniform(-0.14, 0.14, size=len(samp)), samp, color="#222222", s=5, alpha=0.25, rasterized=True)
        y_top = float(np.percentile(vals, 97)) + 0.045
        ax.text(
            k, y_top, f"Median: {np.median(vals):+.2f}",
            ha="center", va="bottom", fontsize=8.3, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="#cccccc", alpha=0.9),
        )
    ax.set_ylim(-0.48, 0.72)
    ax.axhline(0, color="gray", ls="--", lw=1)
    ax.set_xticks([1, 2, 3])
    ax.set_xticklabels(["Pure SUI\n(Stress)", "Pure UUI\n(Urge)", "Mixed UI\n(MUI)"])
    ax.set_title("C. Urinary Incontinence Subtype")
    ax.set_ylabel("SHAP Value (Log-Odds)")
    ax.grid(axis="y", alpha=0.2)

    # Panel D: Nocturia episodes/night
    ax = axes[1, 0]
    m = X_ext["nocturia_n"].notna()
    x = X_ext.loc[m, "nocturia_n"].to_numpy()
    y = shap_ext.loc[m, "nocturia_n"].to_numpy()
    data_noc = [y[x == k] for k in range(6)]
    bp = ax.boxplot(data_noc, positions=list(range(6)), widths=0.5, patch_artist=True, showfliers=False)
    for k, patch in enumerate(bp["boxes"]):
        patch.set_facecolor("#4E79A7" if k < 2 else "#E15759")
        patch.set_alpha(0.75)
    meds = [np.median(v) for v in data_noc]
    ax.plot(range(6), meds, color="black", lw=2.0, marker="o", ms=4.5)
    ax.axvline(1.5, color="#D62728", ls=":", lw=1.4, label="Clinical Nocturia (≥2/night)")
    ax.axhline(0, color="gray", ls="--", lw=1)
    ax.set_xticks(range(6))
    ax.set_xticklabels(["0", "1", "2", "3", "4", "≥5"])
    ax.set_title("D. Nocturia Frequency")
    ax.set_xlabel("Nocturia Episodes per Night")
    ax.set_ylabel("SHAP Value (Log-Odds)")
    ax.legend(loc="upper left", fontsize=8, frameon=True)
    ax.grid(axis="y", alpha=0.2)

    # Panel E: Self-Rated General Health
    ax = axes[1, 1]
    m = X_ext["gen_health"].notna()
    x = X_ext.loc[m, "gen_health"].to_numpy()
    y = shap_ext.loc[m, "gen_health"].to_numpy()
    data_gh = [y[x == k] for k in [1, 2, 3, 4, 5]]
    bp = ax.boxplot(data_gh, positions=[1, 2, 3, 4, 5], widths=0.5, patch_artist=True, showfliers=False)
    gh_cols = ["#2CA02C", "#8CD17D", "#F1CE63", "#F28E2B", "#E15759"]
    for patch, col in zip(bp["boxes"], gh_cols):
        patch.set_facecolor(col)
        patch.set_alpha(0.8)
    ax.plot([1, 2, 3, 4, 5], [np.median(v) for v in data_gh], color="black", lw=2.0, marker="o", ms=4.5)
    ax.axhline(0, color="gray", ls="--", lw=1)
    ax.set_xticks([1, 2, 3, 4, 5])
    ax.set_xticklabels(["Excellent", "Very\nGood", "Good", "Fair", "Poor"])
    ax.set_title("E. Self-Rated General Health")
    ax.set_xlabel("Self-Rated General Health Condition")
    ax.set_ylabel("SHAP Value (Log-Odds)")
    ax.grid(axis="y", alpha=0.2)

    # Panel F: Age colored by Sex
    ax = axes[1, 2]
    x = X_ext["age"].to_numpy()
    y = shap_ext["age"].to_numpy()
    sex = X_ext["sex_female"].to_numpy()
    for sv_val, col, lbl in [(0, "#1F77B4", "Male"), (1, "#E15759", "Female")]:
        mk = sex == sv_val
        ax.scatter(x[mk], y[mk], color=col, s=8, alpha=0.30, edgecolors="none", label=lbl, rasterized=True)
        # Binned trend line (5-year bins)
        bins = np.arange(20, 86, 5)
        df_b = pd.DataFrame({"age": x[mk], "y": y[mk]})
        df_b["bin"] = pd.cut(df_b["age"], bins=bins)
        tr = df_b.groupby("bin", observed=True).agg(age_m=("age", "mean"), y_m=("y", "median")).dropna()
        ax.plot(tr["age_m"], tr["y_m"], color=col, lw=2.2)
    ax.axhline(0, color="gray", ls="--", lw=1)
    ax.set_title("F. Age (Stratified by Sex)")
    ax.set_xlabel("Age (years)")
    ax.set_ylabel("SHAP Value (Log-Odds)")
    ax.legend(loc="upper right", fontsize=8.5, frameon=True)
    ax.grid(alpha=0.2)

    fig.suptitle("Non-Linear Effects and Clinical Thresholds of Top Predictors (SHAP Dependence Plots)", fontsize=12.5, fontweight="bold", y=1.01)
    plt.tight_layout(pad=1.6)
    fig.savefig(OUT_DIR / "Figure5_SHAP_Dependence_Nonlinear.png", dpi=300, bbox_inches="tight")
    fig.savefig(OUT_DIR / "Figure5_SHAP_Dependence_Nonlinear.pdf", bbox_inches="tight")
    plt.close(fig)


def select_representative_cases(
    val2: pd.DataFrame, shap_v2: pd.DataFrame, prob_v2: np.ndarray
) -> List[Tuple[str, int]]:
    """Select 4 clinically illustrative cases from the latest Val 2 (2021-2023) cohort."""
    df = val2.copy()
    df["prob"] = prob_v2
    df["shap_phq9"] = shap_v2["phq9_score"].to_numpy()

    cases: List[Tuple[str, int]] = []
    # Case 1: High-risk True Positive (Severe MUI + high depression)
    c1 = df[(df[TARGET_COL] == 1) & (df["ui_subtype"] == 3) & (df["sandvik_ssi"] >= 6) & (df["phq9_score"] >= 10)].sort_values("prob", ascending=False)
    cases.append(("A. High-Risk True Positive (Severe MUI + Depression)", int(c1.index[0])))

    # Case 2: Low-risk True Negative (Mild SUI + low PHQ-9 + good health)
    c2 = df[(df[TARGET_COL] == 0) & (df["ui_subtype"] == 1) & (df["sandvik_ssi"] <= 2) & (df["phq9_score"] <= 2) & (df["gen_health"] <= 2)].sort_values("prob", ascending=True)
    cases.append(("B. Low-Risk True Negative (Mild SUI, Good Health)", int(c2.index[0])))

    # Case 3: Psychological-Driver Case (Mild leakage SSI<=2, yet PHQ-9>=12 drives risk -> True Positive)
    c3 = df[(df[TARGET_COL] == 1) & (df["sandvik_ssi"] <= 2) & (df["phq9_score"] >= 12) & (df["prob"] >= 0.35)].sort_values("shap_phq9", ascending=False)
    if len(c3) == 0:
        c3 = df[(df[TARGET_COL] == 1) & (df["sandvik_ssi"] <= 3) & (df["phq9_score"] >= 10)].sort_values("shap_phq9", ascending=False)
    cases.append(("C. Depression-Driven Risk (Mild Leakage, High PHQ-9)", int(c3.index[0])))

    # Case 4: Resilient Moderate-Leakage Case (MUI/UUI SSI 3-6, low PHQ-9 & good health -> No Limitation)
    c4 = df[(df[TARGET_COL] == 0) & (df["sandvik_ssi"] >= 3) & (df["sandvik_ssi"] <= 6) & (df["phq9_score"] <= 2) & (df["gen_health"] <= 2)].sort_values("prob", ascending=True)
    if len(c4) == 0:
        c4 = df[(df[TARGET_COL] == 0) & (df["sandvik_ssi"] >= 3)].sort_values("prob", ascending=True)
    cases.append(("D. Psychologically Resilient Case (Moderate Leakage, No Limitation)", int(c4.index[0])))
    return cases


def format_val_short(feat: str, val: float) -> str:
    if pd.isna(val):
        return "Missing"
    if feat == "ui_subtype":
        return {1: "SUI", 2: "UUI", 3: "MUI"}.get(int(val), str(val))
    if feat == "sex_female":
        return "Female" if int(val) == 1 else "Male"
    if feat == "gen_health":
        return {1: "Excell.", 2: "V.Good", 3: "Good", 4: "Fair", 5: "Poor"}.get(int(val), str(val))
    if feat == "ui_freq":
        return {1: "Never", 2: "<1/mo", 3: "Few/mo", 4: "Few/wk", 5: "Daily"}.get(int(val), str(val))
    if feat == "ui_amount":
        return {0: "None", 1: "Drops", 2: "Splash", 3: "More"}.get(int(val), str(val))
    if feat == "race_eth":
        return {1: "Mexican American", 2: "Other Hispanic", 3: "Non-Hispanic White", 4: "Non-Hispanic Black", 5: "Other"}.get(int(val), str(val))
    if feat in {"bmi", "waist_cm", "pir", "sleep_hours"}:
        return f"{val:.1f}"
    return f"{int(round(val))}"


def plot_figure6_waterfalls(
    val2: pd.DataFrame,
    shap_v2: pd.DataFrame,
    base_v2: np.ndarray,
    prob_v2: np.ndarray,
    cases: List[Tuple[str, int]],
) -> pd.DataFrame:
    setup_style()
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.0), dpi=300)
    case_records = []

    for ax, (title, idx) in zip(axes.flat, cases):
        row_x = val2.loc[idx]
        row_s = shap_v2.loc[idx]
        base = float(base_v2[idx])
        prob = float(prob_v2[idx])
        obs = int(row_x[TARGET_COL])

        # Top 8 contributors by |SHAP| + sum of remaining 25 features
        abs_ord = row_s.abs().sort_values(ascending=False)
        top8 = list(abs_ord.index[:8])
        other_sum = float(row_s.drop(index=top8).sum())

        items = [(f"{PRETTY_NAMES[f]} = {format_val_short(f, row_x[f])}", float(row_s[f])) for f in top8]
        items.append(("Other 25 Features (Combined)", other_sum))
        # Plot bottom-up so largest contributor is at top
        items_rev = list(reversed(items))

        # Compute cumulative waterfall positions from base -> final f(x)
        # Order from bottom (Other) upward to top feature
        starts = []
        vals = []
        labels = []
        cur = base
        for lbl, v in items_rev:
            starts.append(cur)
            vals.append(v)
            labels.append(lbl)
            cur += v

        y_pos = np.arange(len(items_rev))
        bar_cols = ["#D62728" if v > 0 else "#1F77B4" for v in vals]
        ax.barh(y_pos, vals, left=starts, height=0.62, color=bar_cols, alpha=0.88, edgecolor="white", lw=0.6)

        # Compute x bounds with generous margins so text labels never touch axes
        all_edges = [base, cur] + starts + [st + v for st, v in zip(starts, vals)]
        xmin, xmax = min(all_edges), max(all_edges)
        x_span = max(xmax - xmin, 1.2)
        ax.set_xlim(xmin - 0.18 * x_span, xmax + 0.18 * x_span)

        # Annotate exact SHAP value
        for yp, st, v in zip(y_pos, starts, vals):
            end = st + v
            ha = "left" if v >= 0 else "right"
            offset = 0.02 * x_span if v >= 0 else -0.02 * x_span
            ax.text(end + offset, yp, f"{v:+.2f}", va="center", ha=ha, fontsize=8.0, fontweight="bold", color="#222222")

        ax.axvline(base, color="gray", ls="--", lw=1.1, label=f"Base E[f(x)] = {base:.2f}")
        ax.axvline(cur, color="black", ls="-", lw=1.3, label=f"Final f(x) = {cur:.2f} (Prob = {prob*100:.1f}%)")
        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels, fontsize=8.4)
        ax.set_xlabel("Log-Odds Contribution (SHAP Waterfall)")
        obs_str = "Activity Limited" if obs == 1 else "No Limitation"
        ax.set_title(f"{title}\nParticipant {int(row_x['SEQN'])} | Pred Prob={prob*100:.1f}% | Observed: {obs_str}", fontsize=9.8, pad=8)
        ax.legend(loc="lower right", fontsize=7.6, frameon=True, framealpha=0.92)
        ax.grid(axis="x", alpha=0.2)

        case_records.append(
            {
                "Case_Label": title,
                "SEQN": int(row_x["SEQN"]),
                "Observed_KIQ052": int(row_x["kiq052_raw"]),
                "Observed_Y": obs,
                "Pred_Prob": round(prob, 4),
                "Age": row_x["age"],
                "Sex": "Female" if row_x["sex_female"] == 1 else "Male",
                "UI_Subtype": format_val_short("ui_subtype", row_x["ui_subtype"]),
                "Sandvik_SSI": row_x["sandvik_ssi"],
                "PHQ9_Score": row_x["phq9_score"],
                "Nocturia": row_x["nocturia_n"],
                "Gen_Health": format_val_short("gen_health", row_x["gen_health"]),
                "Top1_Driver": f"{top8[0]} ({row_s[top8[0]]:+.3f})",
                "Top2_Driver": f"{top8[1]} ({row_s[top8[1]]:+.3f})",
                "Top3_Driver": f"{top8[2]} ({row_s[top8[2]]:+.3f})",
            }
        )

    plt.tight_layout(pad=2.0)
    fig.savefig(OUT_DIR / "Figure6_SHAP_Patient_Waterfalls.png", dpi=300, bbox_inches="tight")
    fig.savefig(OUT_DIR / "Figure6_SHAP_Patient_Waterfalls.pdf", bbox_inches="tight")
    plt.close(fig)
    return pd.DataFrame(case_records)


# ---------------------------------------------------------------------------
# Parsimonious Top-K Clinical Screening Model Analysis
# ---------------------------------------------------------------------------
def build_subset_preprocessor(feats: List[str], nominal_cols: List[str]) -> ColumnTransformer:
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


def run_parsimonious_topk(
    dev: pd.DataFrame,
    val1: pd.DataFrame,
    val2: pd.DataFrame,
    ranked_features_dev: List[str],
    nominal_cols: List[str],
) -> Tuple[pd.DataFrame, Dict[int, Dict[str, np.ndarray]]]:
    """
    Evaluate CatBoost trained on Top-K features (ranked strictly on Dev SHAP)
    for K in [3, 5, 6, 8, 10, 12, 15, 20, 25, 33].
    """
    ks = [3, 5, 6, 8, 10, 12, 15, 20, 25, 33]
    y_dev = dev[TARGET_COL].to_numpy(int)
    y_v1 = val1[TARGET_COL].to_numpy(int)
    y_v2 = val2[TARGET_COL].to_numpy(int)
    skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=RANDOM_STATE)

    cb_params = dict(
        iterations=500,
        learning_rate=0.03,
        depth=5,
        l2_leaf_reg=5.0,
        random_seed=RANDOM_STATE,
        verbose=0,
        thread_count=-1,
    )

    preds_by_k: Dict[int, Dict[str, np.ndarray]] = {}
    rows = []

    print("\n=== Parsimonious Top-K Clinical Model Curve (CatBoost, Ranked Strictly on Dev SHAP) ===")
    for k in ks:
        feats = ranked_features_dev[:k]
        oof = np.zeros(len(dev), dtype=float)
        for tr, va in skf.split(dev[feats], y_dev):
            p = Pipeline([("prep", build_subset_preprocessor(feats, nominal_cols)), ("clf", CatBoostClassifier(**cb_params))])
            p.fit(dev[feats].iloc[tr], y_dev[tr])
            oof[va] = p.predict_proba(dev[feats].iloc[va])[:, 1]

        p_full = Pipeline([("prep", build_subset_preprocessor(feats, nominal_cols)), ("clf", CatBoostClassifier(**cb_params))])
        p_full.fit(dev[feats], y_dev)
        pv1 = p_full.predict_proba(val1[feats])[:, 1]
        pv2 = p_full.predict_proba(val2[feats])[:, 1]

        preds_by_k[k] = {"Dev": oof, "Val1": pv1, "Val2": pv2}
        auc_d = roc_auc_score(y_dev, oof)
        auc_1 = roc_auc_score(y_v1, pv1)
        auc_2 = roc_auc_score(y_v2, pv2)
        rows.append(
            {
                "Top_K": k,
                "Features_Included": ", ".join(feats),
                "Dev_CV_AUROC": round(auc_d, 4),
                "Val1_AUROC": round(auc_1, 4),
                "Val2_AUROC": round(auc_2, 4),
                "Dev_Brier": round(brier_score_loss(y_dev, oof), 4),
                "Val1_Brier": round(brier_score_loss(y_v1, pv1), 4),
                "Val2_Brier": round(brier_score_loss(y_v2, pv2), 4),
            }
        )
        print(f"  Top-{k:2d} | Dev={auc_d:.4f} | Val1={auc_1:.4f} | Val2={auc_2:.4f}")

    df_k = pd.DataFrame(rows)
    # Add paired DeLong P-value comparing each Top-K vs Full 33
    p_dev, p_v1, p_v2 = [], [], []
    for k in ks:
        if k == 33:
            p_dev.append(1.0)
            p_v1.append(1.0)
            p_v2.append(1.0)
        else:
            p_dev.append(round(delong_paired_p(y_dev, preds_by_k[33]["Dev"], preds_by_k[k]["Dev"]), 4))
            p_v1.append(round(delong_paired_p(y_v1, preds_by_k[33]["Val1"], preds_by_k[k]["Val1"]), 4))
            p_v2.append(round(delong_paired_p(y_v2, preds_by_k[33]["Val2"], preds_by_k[k]["Val2"]), 4))
    df_k["DeLong_P_vs33_Dev"] = p_dev
    df_k["DeLong_P_vs33_Val1"] = p_v1
    df_k["DeLong_P_vs33_Val2"] = p_v2
    return df_k, preds_by_k


def plot_figure7_topk(df_k: pd.DataFrame) -> None:
    setup_style()
    fig, ax = plt.subplots(figsize=(8.8, 5.4), dpi=300)
    ks = df_k["Top_K"].to_numpy()
    ax.plot(ks, df_k["Dev_CV_AUROC"], marker="o", lw=2.2, color="#1F77B4", label="Dev 2007–2016 (10-fold CV)")
    ax.plot(ks, df_k["Val1_AUROC"], marker="s", lw=2.2, color="#2CA02C", label="Val 1: 2017–2020 (Interviewer-Administered)")
    ax.plot(ks, df_k["Val2_AUROC"], marker="^", lw=2.2, color="#D62728", label="Val 2: 2021–2023 (Self-Administered)")

    # Highlight sweet spot (smallest K where Val1 & Val2 are within 0.005 of Full-33 and P>=0.05)
    full_v1 = float(df_k.loc[df_k["Top_K"] == 33, "Val1_AUROC"].iloc[0])
    full_v2 = float(df_k.loc[df_k["Top_K"] == 33, "Val2_AUROC"].iloc[0])
    cand = df_k[
        (df_k["Top_K"] < 33)
        & (df_k["Val1_AUROC"] >= full_v1 - 0.005)
        & (df_k["Val2_AUROC"] >= full_v2 - 0.005)
    ]
    if len(cand) > 0:
        best_k = int(cand.iloc[0]["Top_K"])
        ax.axvline(best_k, color="#9467BD", ls="--", lw=1.6, label=f"Parsimonious Sweet Spot (Top {best_k} Features)")

    ax.set_xticks(ks)
    ax.set_xlabel("Number of Top Clinical Features Included (Ranked by Dev SHAP)")
    ax.set_ylabel("AUROC")
    ax.set_title("Parsimonious Feature Selection Curve (CatBoost Clinical Model)", pad=10)
    ax.set_ylim(0.75, 0.845)
    ax.legend(loc="lower right", frameon=True, framealpha=0.95)
    ax.grid(alpha=0.25)

    plt.tight_layout()
    fig.savefig(OUT_DIR / "Figure7_Parsimonious_TopK_Curve.png", dpi=300, bbox_inches="tight")
    fig.savefig(OUT_DIR / "Figure7_Parsimonious_TopK_Curve.pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_excel(DATA_PATH, sheet_name="All_UI_Patients")
    art = joblib.load(STEP4_DIR / "best_model_artifacts.joblib")

    best_name = art["best_model_name"]  # CatBoost
    tier1_features = art["tier1_features"]
    nominal_cols = art["nominal_cols"]
    cb_pipe: Pipeline = art["pipes_model_a"][best_name]

    dev = df[df["cohort"] == "Dev_2007_2016"].reset_index(drop=True)
    val1 = df[df["cohort"] == "Val1_2017_2020"].reset_index(drop=True)
    val2 = df[df["cohort"] == "Val2_2021_2023"].reset_index(drop=True)

    print(f"Computing exact CatBoost TreeSHAP for {best_name} (Model A, 33 clinical features)...")
    shap_dev, base_dev, prob_dev = compute_aggregated_shap(cb_pipe, dev[tier1_features], tier1_features, nominal_cols)
    shap_v1, base_v1, prob_v1 = compute_aggregated_shap(cb_pipe, val1[tier1_features], tier1_features, nominal_cols)
    shap_v2, base_v2, prob_v2 = compute_aggregated_shap(cb_pipe, val2[tier1_features], tier1_features, nominal_cols)

    shap_ext = pd.concat([shap_v1, shap_v2], ignore_index=True)
    X_ext = pd.concat([val1[tier1_features], val2[tier1_features]], ignore_index=True)

    # Global SHAP importance table across Dev, Val1, Val2, and Combined External
    imp_df = pd.DataFrame(
        {
            "feature": tier1_features,
            "pretty_name": [PRETTY_NAMES[f] for f in tier1_features],
            "domain": [DOMAIN_MAP[f] for f in tier1_features],
            "Dev_MeanAbsSHAP": [round(float(shap_dev[f].abs().mean()), 5) for f in tier1_features],
            "Val1_MeanAbsSHAP": [round(float(shap_v1[f].abs().mean()), 5) for f in tier1_features],
            "Val2_MeanAbsSHAP": [round(float(shap_v2[f].abs().mean()), 5) for f in tier1_features],
            "Ext_MeanAbsSHAP": [round(float(shap_ext[f].abs().mean()), 5) for f in tier1_features],
        }
    ).sort_values("Dev_MeanAbsSHAP", ascending=False).reset_index(drop=True)
    imp_df["Dev_Rank"] = np.arange(1, len(imp_df) + 1)

    rho_d_v1, _ = stats.spearmanr(imp_df["Dev_MeanAbsSHAP"], imp_df["Val1_MeanAbsSHAP"])
    rho_d_v2, _ = stats.spearmanr(imp_df["Dev_MeanAbsSHAP"], imp_df["Val2_MeanAbsSHAP"])
    rho_v1_v2, _ = stats.spearmanr(imp_df["Val1_MeanAbsSHAP"], imp_df["Val2_MeanAbsSHAP"])
    print(f"\nSHAP Feature Importance Rank Stability (Spearman rho): Dev-Val1={rho_d_v1:.4f}, Dev-Val2={rho_d_v2:.4f}, Val1-Val2={rho_v1_v2:.4f}")
    print("\n=== TOP 15 FEATURES BY EXACT TREESHAP ===")
    print(imp_df.head(15)[["Dev_Rank", "pretty_name", "domain", "Dev_MeanAbsSHAP", "Val1_MeanAbsSHAP", "Val2_MeanAbsSHAP"]].to_string(index=False))

    # Plots: Figure 4, Figure 5, Figure 6
    plot_figure4_global_shap(shap_ext, X_ext, imp_df)
    plot_figure5_dependence(shap_ext, X_ext)
    cases = select_representative_cases(val2, shap_v2, prob_v2)
    case_df = plot_figure6_waterfalls(val2, shap_v2, base_v2, prob_v2, cases)

    # Parsimonious Top-K model evaluation (ranked strictly by Dev SHAP)
    ranked_dev = list(imp_df["feature"])
    topk_df, _ = run_parsimonious_topk(dev, val1, val2, ranked_dev, nominal_cols)
    plot_figure7_topk(topk_df)

    # Domain contribution table
    dom_df = (
        imp_df.groupby("domain", as_index=False)[["Dev_MeanAbsSHAP", "Val1_MeanAbsSHAP", "Val2_MeanAbsSHAP", "Ext_MeanAbsSHAP"]]
        .sum()
        .sort_values("Ext_MeanAbsSHAP", ascending=False)
    )
    for c in ["Dev_MeanAbsSHAP", "Val1_MeanAbsSHAP", "Val2_MeanAbsSHAP", "Ext_MeanAbsSHAP"]:
        dom_df[c.replace("MeanAbsSHAP", "Share_Pct")] = np.round(dom_df[c] / dom_df[c].sum() * 100.0, 2)

    out_xlsx = OUT_DIR / "Step5_SHAP_and_TopK_Summary.xlsx"
    with pd.ExcelWriter(out_xlsx, engine="openpyxl") as writer:
        imp_df.to_excel(writer, sheet_name="SHAP_Global_Importance", index=False)
        dom_df.to_excel(writer, sheet_name="SHAP_Domain_Share", index=False)
        topk_df.to_excel(writer, sheet_name="Parsimonious_TopK_Curve", index=False)
        case_df.to_excel(writer, sheet_name="Case_Study_Patients", index=False)

    print("\n=== DOMAIN CONTRIBUTION SHARE (%) ===")
    print(dom_df[["domain", "Dev_Share_Pct", "Val1_Share_Pct", "Val2_Share_Pct"]].to_string(index=False))
    print("\n=== CASE STUDY PATIENTS (VAL 2: 2021-2023) ===")
    print(case_df[["Case_Label", "SEQN", "Pred_Prob", "Observed_KIQ052", "Sandvik_SSI", "PHQ9_Score", "Top1_Driver", "Top2_Driver"]].to_string(index=False))
    print(f"\nAll Step 5 outputs saved to: {OUT_DIR}")


if __name__ == "__main__":
    main()
