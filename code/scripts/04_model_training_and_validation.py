"""
Step 4: Multi-Model Machine Learning Benchmarking, Clinical-Only (Model A) vs.
Clinical+Labs (Model B) DeLong Comparison, Dual Temporal External Validation
(Val1: 2017-2020 Pre-pandemic; Val2: 2021-2023 Post-pandemic ACASI), and
Publication-Ready Figures.

Run with: python code/scripts/04_model_training_and_validation.py

Outputs:
  code/results/step4_modeling/
    - Table2_Model_Comparison.xlsx
        * Table2_Main_Tier1_Clinical (6 core metrics: AUROC [95% CI], Accuracy, Sens, Spec, F1, Brier)
        * Table2_Full_With_Labs      (6 core metrics for Model B: Clinical + Labs)
        * DeLong_ModelA_vs_ModelB    (Paired DeLong test comparing Non-Invasive vs +Labs)
        * DeLong_Best_vs_LR          (Paired DeLong test comparing Best ML vs LR baseline)
        * TableS2_Extended_Metrics   (AUPRC, Cal_Intercept, Cal_Slope, PPV, NPV, Threshold)
    - predictions_all_models.xlsx    (Patient-level predicted probabilities for Dev OOF, Val1, Val2)
    - best_model_artifacts.joblib    (Fitted pipelines & metadata for Step 5 SHAP & Step 6 Subgroups)
    - Figure2_Model_Performance_6Panel.png / .pdf
    - Figure3_ModelA_vs_ModelB_DeLong.png / .pdf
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
from lightgbm import LGBMClassifier
from scipy import stats
from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT / "code" / "dataset" / "processed" / "nhanes_ui_cohort_2007_2023.xlsx"
OUT_DIR = PROJECT_ROOT / "code" / "results" / "step4_modeling"

RANDOM_STATE = 42
TARGET_COL = "y_any_limit"  # Locked primary outcome: KIQ052 >= 2

# Feature Definitions (Strictly anti-leakage: KIQ050 excluded; mvpa_active excluded)
NOMINAL_COLS = ["ui_subtype", "race_eth", "marital", "smoking_status", "alcohol_use"]

TIER1_NUM_COLS = [
    "ui_freq", "ui_amount", "sandvik_ssi", "nocturia_n", "ckd_self",
    "age", "sex_female", "education", "pir",
    "bmi", "waist_cm", "sedentary_min", "sleep_hours",
    "phq9_score", "gen_health", "mental_health_visit",
    "hx_hypertension", "hx_hyperchol", "hx_diabetes", "hx_arthritis",
    "hx_asthma", "hx_copd", "hx_cvd", "hx_stroke",
    "hx_thyroid", "hx_liver", "hx_cancer", "rx_count_cat",
]
TIER1_FEATURES = TIER1_NUM_COLS + NOMINAL_COLS  # 33 non-invasive clinical features

TIER2_LAB_NORM = ["egfr", "hba1c", "hemoglobin", "albumin", "uric_acid"]
TIER2_LAB_SKEW = ["uacr", "nlr", "sii"]
TIER2_FEATURES = TIER1_FEATURES + TIER2_LAB_NORM + TIER2_LAB_SKEW  # 41 features


# ---------------------------------------------------------------------------
# Fast Exact DeLong Test (Sun & Xu, 2014)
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


def _fast_delong(preds_sorted: np.ndarray, label_1_count: int) -> Tuple[np.ndarray, np.ndarray]:
    m = label_1_count
    n = preds_sorted.shape[1] - m
    pos = preds_sorted[:, :m]
    neg = preds_sorted[:, m:]
    k = preds_sorted.shape[0]

    tx = np.empty([k, m], dtype=float)
    ty = np.empty([k, n], dtype=float)
    tz = np.empty([k, m + n], dtype=float)
    for r in range(k):
        tx[r, :] = _compute_midrank(pos[r, :])
        ty[r, :] = _compute_midrank(neg[r, :])
        tz[r, :] = _compute_midrank(preds_sorted[r, :])

    aucs = tz[:, :m].sum(axis=1) / (m * n) - (m + 1.0) / (2.0 * n)
    v01 = (tz[:, :m] - tx) / n
    v10 = 1.0 - (tz[:, m:] - ty) / m
    sx = np.cov(v01)
    sy = np.cov(v10)
    delongcov = sx / m + sy / n
    return aucs, delongcov


def delong_auc_ci(y_true: np.ndarray, y_prob: np.ndarray, alpha: float = 0.95) -> Tuple[float, float, float]:
    order = np.argsort(-y_true)
    label_1_count = int(y_true.sum())
    preds_sorted = y_prob[order][np.newaxis, :]
    aucs, cov = _fast_delong(preds_sorted, label_1_count)
    auc = float(aucs[0])
    var = float(np.atleast_1d(cov)[0])
    se = np.sqrt(max(var, 0.0))
    z = stats.norm.ppf(1.0 - (1.0 - alpha) / 2.0)
    lo = max(0.0, auc - z * se)
    hi = min(1.0, auc + z * se)
    return auc, lo, hi


def delong_paired_test(y_true: np.ndarray, prob1: np.ndarray, prob2: np.ndarray) -> Tuple[float, float, float, float]:
    """Return (auc1, auc2, diff=auc2-auc1, p_value) for paired DeLong test."""
    order = np.argsort(-y_true)
    label_1_count = int(y_true.sum())
    preds_sorted = np.vstack([prob1[order], prob2[order]])
    aucs, cov = _fast_delong(preds_sorted, label_1_count)
    diff = float(aucs[1] - aucs[0])
    var_diff = float(cov[0, 0] + cov[1, 1] - 2.0 * cov[0, 1])
    if var_diff <= 1e-15:
        return float(aucs[0]), float(aucs[1]), diff, 1.0
    z = diff / np.sqrt(var_diff)
    p = float(2.0 * (1.0 - stats.norm.cdf(abs(z))))
    return float(aucs[0]), float(aucs[1]), diff, p


# ---------------------------------------------------------------------------
# Calibration & Clinical Utility Metrics
# ---------------------------------------------------------------------------
def calibration_intercept_slope(y_true: np.ndarray, y_prob: np.ndarray) -> Tuple[float, float]:
    p = np.clip(y_prob, 1e-6, 1.0 - 1e-6)
    logit_p = np.log(p / (1.0 - p))
    lr = LogisticRegression(C=1e9, solver="lbfgs", max_iter=1000)
    lr.fit(logit_p.reshape(-1, 1), y_true)
    slope = float(lr.coef_[0, 0])
    # Calibration-in-the-large (intercept with fixed slope=1) approximated via mean offset
    lr_int = LogisticRegression(C=1e9, solver="lbfgs", max_iter=1000)
    # Solve intercept a in logit(y) = a + 1*logit_p via Newton step
    a = 0.0
    for _ in range(15):
        pr = 1.0 / (1.0 + np.exp(-(a + logit_p)))
        grad = np.sum(y_true - pr)
        hess = np.sum(pr * (1.0 - pr))
        if hess < 1e-12:
            break
        a += grad / hess
    return float(a), slope


def find_youden_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    fpr, tpr, thresholds = roc_curve(y_true, y_prob)
    j = tpr - fpr
    idx = int(np.argmax(j))
    return float(thresholds[idx])


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> Dict[str, float]:
    auc, lo, hi = delong_auc_ci(y_true, y_prob)
    y_pred = (y_prob >= threshold).astype(int)
    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    tn = int(((y_pred == 0) & (y_true == 0)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum())

    acc = accuracy_score(y_true, y_pred)
    sens = tp / (tp + fn) if (tp + fn) > 0 else np.nan
    spec = tn / (tn + fp) if (tn + fp) > 0 else np.nan
    ppv = tp / (tp + fp) if (tp + fp) > 0 else np.nan
    npv = tn / (tn + fn) if (tn + fn) > 0 else np.nan
    f1 = f1_score(y_true, y_pred, zero_division=0)
    brier = brier_score_loss(y_true, y_prob)
    auprc = average_precision_score(y_true, y_prob)
    cal_int, cal_slope = calibration_intercept_slope(y_true, y_prob)

    return {
        "AUROC": auc,
        "AUROC_lo": lo,
        "AUROC_hi": hi,
        "AUROC_95CI": f"{auc:.4f} ({lo:.4f}–{hi:.4f})",
        "Accuracy": acc,
        "Sensitivity": sens,
        "Specificity": spec,
        "F1": f1,
        "Brier": brier,
        "AUPRC": auprc,
        "PPV": ppv,
        "NPV": npv,
        "Cal_Intercept": cal_int,
        "Cal_Slope": cal_slope,
        "Threshold": threshold,
    }


def compute_dca(y_true: np.ndarray, y_prob: np.ndarray, thresholds: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    n = len(y_true)
    prev = float(y_true.mean())
    nb_model = []
    nb_all = []
    for pt in thresholds:
        pred = y_prob >= pt
        tp = ((pred == 1) & (y_true == 1)).sum()
        fp = ((pred == 1) & (y_true == 0)).sum()
        w = pt / (1.0 - pt)
        nb_model.append(tp / n - (fp / n) * w)
        nb_all.append(prev - (1.0 - prev) * w)
    return np.array(nb_model), np.array(nb_all)


# ---------------------------------------------------------------------------
# Preprocessing & Model Zoo
# ---------------------------------------------------------------------------
def safe_log1p(X: np.ndarray) -> np.ndarray:
    return np.log1p(np.maximum(X, 0.0))


def build_preprocessor(include_labs: bool) -> ColumnTransformer:
    num_cols = TIER1_NUM_COLS + (TIER2_LAB_NORM if include_labs else [])
    transformers = [
        (
            "num",
            Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]),
            num_cols,
        ),
        (
            "cat",
            Pipeline(
                [
                    ("imp", SimpleImputer(strategy="most_frequent")),
                    ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                ]
            ),
            NOMINAL_COLS,
        ),
    ]
    if include_labs:
        transformers.append(
            (
                "skew",
                Pipeline(
                    [
                        ("imp", SimpleImputer(strategy="median")),
                        ("log", FunctionTransformer(safe_log1p, feature_names_out="one-to-one")),
                        ("sc", StandardScaler()),
                    ]
                ),
                TIER2_LAB_SKEW,
            )
        )
    return ColumnTransformer(transformers=transformers, remainder="drop")


def get_models() -> Dict[str, object]:
    return {
        "Logistic Regression": LogisticRegression(
            C=0.5, penalty="l2", solver="lbfgs", max_iter=1500, random_state=RANDOM_STATE
        ),
        "Elastic Net": LogisticRegression(
            C=0.2, penalty="elasticnet", l1_ratio=0.5, solver="saga", max_iter=2000, random_state=RANDOM_STATE
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=400,
            max_depth=10,
            min_samples_leaf=15,
            max_features="sqrt",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=300,
            learning_rate=0.03,
            max_depth=4,
            min_child_weight=10,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=2.0,
            eval_metric="logloss",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "LightGBM": LGBMClassifier(
            n_estimators=300,
            learning_rate=0.03,
            num_leaves=15,
            max_depth=5,
            min_child_samples=30,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            reg_lambda=2.0,
            random_state=RANDOM_STATE,
            n_jobs=-1,
            verbose=-1,
        ),
        "CatBoost": CatBoostClassifier(
            iterations=500,
            learning_rate=0.03,
            depth=5,
            l2_leaf_reg=5.0,
            random_seed=RANDOM_STATE,
            verbose=0,
            thread_count=-1,
        ),
        "MLP": MLPClassifier(
            hidden_layer_sizes=(64, 32),
            activation="relu",
            alpha=0.1,
            learning_rate_init=0.001,
            early_stopping=True,
            validation_fraction=0.15,
            n_iter_no_change=15,
            max_iter=300,
            random_state=RANDOM_STATE,
        ),
    }


def evaluate_feature_tier(
    dev: pd.DataFrame,
    val1: pd.DataFrame,
    val2: pd.DataFrame,
    include_labs: bool,
    tier_label: str,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Dict[str, np.ndarray]], Dict[str, Pipeline], Dict[str, float]]:
    feat_cols = TIER2_FEATURES if include_labs else TIER1_FEATURES
    X_dev, y_dev = dev[feat_cols], dev[TARGET_COL].to_numpy(int)
    X_v1, y_v1 = val1[feat_cols], val1[TARGET_COL].to_numpy(int)
    X_v2, y_v2 = val2[feat_cols], val2[TARGET_COL].to_numpy(int)

    skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=RANDOM_STATE)
    models = get_models()

    main_rows = []
    ext_rows = []
    preds_store: Dict[str, Dict[str, np.ndarray]] = {}
    fitted_pipes: Dict[str, Pipeline] = {}
    thresholds_store: Dict[str, float] = {}

    print(f"\n================ {tier_label} ({len(feat_cols)} features) ================")
    for name, clf in models.items():
        oof_prob = np.zeros(len(dev), dtype=float)
        for tr_idx, va_idx in skf.split(X_dev, y_dev):
            pipe_fold = Pipeline([("prep", build_preprocessor(include_labs)), ("clf", clone_estimator(clf))])
            pipe_fold.fit(X_dev.iloc[tr_idx], y_dev[tr_idx])
            oof_prob[va_idx] = pipe_fold.predict_proba(X_dev.iloc[va_idx])[:, 1]

        # Fit final pipeline on full Dev_2007_2016 and predict on Val1 & Val2
        pipe_full = Pipeline([("prep", build_preprocessor(include_labs)), ("clf", clone_estimator(clf))])
        pipe_full.fit(X_dev, y_dev)
        v1_prob = pipe_full.predict_proba(X_v1)[:, 1]
        v2_prob = pipe_full.predict_proba(X_v2)[:, 1]

        # Lock threshold strictly on Dev OOF (zero external leakage)
        thr = find_youden_threshold(y_dev, oof_prob)
        thresholds_store[name] = thr
        fitted_pipes[name] = pipe_full
        preds_store[name] = {"Dev_OOF": oof_prob, "Val1": v1_prob, "Val2": v2_prob}

        m_dev = compute_metrics(y_dev, oof_prob, thr)
        m_v1 = compute_metrics(y_v1, v1_prob, thr)
        m_v2 = compute_metrics(y_v2, v2_prob, thr)

        print(
            f"  {name:<20} | Dev AUC={m_dev['AUROC']:.4f} | "
            f"Val1 AUC={m_v1['AUROC']:.4f} (Acc={m_v1['Accuracy']:.3f}, Brier={m_v1['Brier']:.4f}) | "
            f"Val2 AUC={m_v2['AUROC']:.4f} (Acc={m_v2['Accuracy']:.3f}, Brier={m_v2['Brier']:.4f})"
        )

        for cname, m in [("Dev_2007_2016 (10-fold CV)", m_dev), ("Val1_2017_2020 (Pre-pandemic)", m_v1), ("Val2_2021_2023 (Post-pandemic)", m_v2)]:
            main_rows.append(
                {
                    "Feature_Set": tier_label,
                    "Model": name,
                    "Cohort": cname,
                    "AUROC (95% CI)": m["AUROC_95CI"],
                    "Accuracy": round(m["Accuracy"], 4),
                    "Sensitivity": round(m["Sensitivity"], 4),
                    "Specificity": round(m["Specificity"], 4),
                    "F1_Score": round(m["F1"], 4),
                    "Brier_Score": round(m["Brier"], 4),
                    "AUROC_num": round(m["AUROC"], 5),
                }
            )
            ext_rows.append(
                {
                    "Feature_Set": tier_label,
                    "Model": name,
                    "Cohort": cname,
                    "Threshold_Dev_Youden": round(m["Threshold"], 4),
                    "AUPRC": round(m["AUPRC"], 4),
                    "PPV": round(m["PPV"], 4),
                    "NPV": round(m["NPV"], 4),
                    "Cal_Intercept": round(m["Cal_Intercept"], 4),
                    "Cal_Slope": round(m["Cal_Slope"], 4),
                }
            )

    return pd.DataFrame(main_rows), pd.DataFrame(ext_rows), preds_store, fitted_pipes, thresholds_store


def clone_estimator(est):
    from sklearn.base import clone
    return clone(est)


# ---------------------------------------------------------------------------
# Publication-Grade Figures
# ---------------------------------------------------------------------------
def plot_figure2_performance(
    y_dev: np.ndarray,
    y_v1: np.ndarray,
    y_v2: np.ndarray,
    preds_a: Dict[str, Dict[str, np.ndarray]],
    best_model_name: str,
) -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9.5,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "legend.fontsize": 8.0,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    colors = {
        "Logistic Regression": "#4E79A7",
        "Elastic Net": "#76B7B2",
        "Random Forest": "#59A14F",
        "XGBoost": "#F28E2B",
        "LightGBM": "#E15759",
        "CatBoost": "#B07AA1",
        "MLP": "#9C755F",
    }

    fig, axes = plt.subplots(2, 3, figsize=(16.5, 10.0), dpi=300)

    # Panels A, B, C: ROC Curves for Dev, Val1, Val2
    cohort_specs = [
        (axes[0, 0], "A. Development Cohort (2007–2016, 10-fold CV)", y_dev, "Dev_OOF"),
        (axes[0, 1], "B. Temporal Val 1 (2017–2020, Interviewer-Administered)", y_v1, "Val1"),
        (axes[0, 2], "C. Temporal Val 2 (2021–2023, Self-Administered)", y_v2, "Val2"),
    ]
    for ax, title, y_t, key in cohort_specs:
        for mname, d in preds_a.items():
            fpr, tpr, _ = roc_curve(y_t, d[key])
            auc_val = roc_auc_score(y_t, d[key])
            lw = 2.4 if mname == best_model_name else 1.4
            alpha = 1.0 if mname == best_model_name else 0.8
            ax.plot(fpr, tpr, label=f"{mname} ({auc_val:.3f})", color=colors[mname], lw=lw, alpha=alpha)
        ax.plot([0, 1], [0, 1], "--", color="gray", lw=1.0, alpha=0.7)
        ax.set_title(title, pad=8)
        ax.set_xlabel("1 − Specificity (False Positive Rate)")
        ax.set_ylabel("Sensitivity (True Positive Rate)")
        ax.set_xlim(-0.01, 1.01)
        ax.set_ylim(-0.01, 1.01)
        ax.legend(loc="lower right", frameon=True, framealpha=0.9)
        ax.grid(alpha=0.2)

    # Panel D: Calibration Curves for Best Model across all 3 cohorts
    ax_cal = axes[1, 0]
    cal_specs = [
        ("Dev 2007–2016 (10-fold CV)", y_dev, preds_a[best_model_name]["Dev_OOF"], "#1F77B4", "o"),
        ("Val 1: 2017–2020 (Interview)", y_v1, preds_a[best_model_name]["Val1"], "#2CA02C", "s"),
        ("Val 2: 2021–2023 (Self-Admin.)", y_v2, preds_a[best_model_name]["Val2"], "#D62728", "^"),
    ]
    for lbl, yt, yp, col, mk in cal_specs:
        frac_pos, mean_pred = calibration_curve(yt, yp, n_bins=10, strategy="quantile")
        brier = brier_score_loss(yt, yp)
        ax_cal.plot(mean_pred, frac_pos, marker=mk, lw=2.0, ms=5.5, color=col, label=f"{lbl} (Brier={brier:.3f})")
    ax_cal.plot([0, 1], [0, 1], "--", color="gray", lw=1.2, label="Perfect Calibration")
    ax_cal.set_title(f"D. Calibration Curves ({best_model_name})", pad=8)
    ax_cal.set_xlabel("Mean Predicted Probability")
    ax_cal.set_ylabel("Observed Event Frequency")
    ax_cal.set_xlim(-0.02, 1.02)
    ax_cal.set_ylim(-0.02, 1.02)
    ax_cal.legend(loc="upper left", frameon=True, framealpha=0.9)
    ax_cal.grid(alpha=0.2)

    # Panels E & F: Decision Curve Analysis (Val1 & Val2)
    thrs = np.linspace(0.05, 0.75, 71)
    for ax_dca, title, yt, key in [
        (axes[1, 1], "E. Decision Curve Analysis — Val 1 (2017–2020)", y_v1, "Val1"),
        (axes[1, 2], "F. Decision Curve Analysis — Val 2 (2021–2023)", y_v2, "Val2"),
    ]:
        nb_best, nb_all = compute_dca(yt, preds_a[best_model_name][key], thrs)
        nb_lr, _ = compute_dca(yt, preds_a["Logistic Regression"][key], thrs)
        ax_dca.plot(thrs, nb_best, color="#D62728", lw=2.3, label=f"{best_model_name}")
        ax_dca.plot(thrs, nb_lr, color="#4E79A7", lw=1.8, ls="-.", label="Logistic Regression")
        ax_dca.plot(thrs, nb_all, color="#555555", lw=1.3, ls="--", label="Treat All")
        ax_dca.axhline(0.0, color="black", lw=1.1, ls=":", label="Treat None")
        ax_dca.set_title(title, pad=8)
        ax_dca.set_xlabel("Threshold Probability")
        ax_dca.set_ylabel("Net Benefit")
        ax_dca.set_xlim(0.05, 0.75)
        ax_dca.set_ylim(-0.05, max(float(yt.mean()) + 0.05, 0.35))
        ax_dca.legend(loc="upper right", frameon=True, framealpha=0.9)
        ax_dca.grid(alpha=0.2)

    plt.tight_layout(pad=2.0)
    fig.savefig(OUT_DIR / "Figure2_Model_Performance_6Panel.png", dpi=300, bbox_inches="tight")
    fig.savefig(OUT_DIR / "Figure2_Model_Performance_6Panel.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_figure3_model_a_vs_b(delong_ab: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.2), dpi=300, sharey=True)
    cohorts = [
        ("Dev_2007_2016 (10-fold CV)", "Dev (2007–2016, CV)"),
        ("Val1_2017_2020 (Pre-pandemic)", "Val 1 (2017–2020)"),
        ("Val2_2021_2023 (Post-pandemic)", "Val 2 (2021–2023)"),
    ]
    for ax, (cname, short_title) in zip(axes, cohorts):
        sub = delong_ab[delong_ab["Cohort"] == cname].copy()
        y_pos = np.arange(len(sub))
        h = 0.36
        ax.barh(y_pos + h / 2, sub["AUROC_ModelA_Clinical"], height=h, color="#4E79A7", label="Model A: Clinical Non-Invasive (33)")
        ax.barh(y_pos - h / 2, sub["AUROC_ModelB_PlusLabs"], height=h, color="#F28E2B", label="Model B: Clinical + Labs (41)")
        for idx, (_, r) in enumerate(sub.iterrows()):
            p_txt = "P<0.001" if r["DeLong_P"] < 0.001 else f"P={r['DeLong_P']:.3f}"
            max_x = max(r["AUROC_ModelA_Clinical"], r["AUROC_ModelB_PlusLabs"])
            ax.text(max_x + 0.003, idx, f"Δ={r['Diff_B_minus_A']:+.4f} ({p_txt})", va="center", fontsize=8.0)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(sub["Model"])
        ax.invert_yaxis()
        ax.set_xlim(0.70, 0.895)
        ax.set_xlabel("AUROC")
        ax.set_title(short_title, fontweight="bold")
        ax.grid(axis="x", alpha=0.25)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.96), ncol=2, frameon=True, fontsize=9.0)
    fig.suptitle("Incremental Predictive Value of Routine Labs (Model A vs. Model B, Paired DeLong Test)", fontsize=12, fontweight="bold", y=1.03)
    plt.tight_layout(rect=[0, 0, 1, 0.91])
    fig.savefig(OUT_DIR / "Figure3_ModelA_vs_ModelB_DeLong.png", dpi=300, bbox_inches="tight")
    fig.savefig(OUT_DIR / "Figure3_ModelA_vs_ModelB_DeLong.pdf", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_excel(DATA_PATH, sheet_name="All_UI_Patients")
    dev = df[df["cohort"] == "Dev_2007_2016"].reset_index(drop=True)
    val1 = df[df["cohort"] == "Val1_2017_2020"].reset_index(drop=True)
    val2 = df[df["cohort"] == "Val2_2021_2023"].reset_index(drop=True)

    y_dev = dev[TARGET_COL].to_numpy(int)
    y_v1 = val1[TARGET_COL].to_numpy(int)
    y_v2 = val2[TARGET_COL].to_numpy(int)

    # 1. Train & Evaluate Model A (Tier 1 Clinical Non-Invasive: 33 features)
    main_a, ext_a, preds_a, pipes_a, thrs_a = evaluate_feature_tier(
        dev, val1, val2, include_labs=False, tier_label="ModelA_Clinical_33"
    )

    # 2. Train & Evaluate Model B (Clinical + Routine Labs: 41 features)
    main_b, ext_b, preds_b, pipes_b, thrs_b = evaluate_feature_tier(
        dev, val1, val2, include_labs=True, tier_label="ModelB_PlusLabs_41"
    )

    # 3. Paired DeLong Test: Model A vs. Model B
    delong_ab_rows = []
    for mname in get_models().keys():
        for cname, y_t, key in [
            ("Dev_2007_2016 (10-fold CV)", y_dev, "Dev_OOF"),
            ("Val1_2017_2020 (Pre-pandemic)", y_v1, "Val1"),
            ("Val2_2021_2023 (Post-pandemic)", y_v2, "Val2"),
        ]:
            auc_a, auc_b, diff, p = delong_paired_test(y_t, preds_a[mname][key], preds_b[mname][key])
            delong_ab_rows.append(
                {
                    "Model": mname,
                    "Cohort": cname,
                    "AUROC_ModelA_Clinical": round(auc_a, 4),
                    "AUROC_ModelB_PlusLabs": round(auc_b, 4),
                    "Diff_B_minus_A": round(diff, 4),
                    "DeLong_P": round(p, 4),
                    "Significant_0.05": "YES" if p < 0.05 else "NO",
                }
            )
    delong_ab_df = pd.DataFrame(delong_ab_rows)

    # Identify best model in Model A by Dev 10-fold CV AUROC
    dev_a_rank = main_a[main_a["Cohort"] == "Dev_2007_2016 (10-fold CV)"].sort_values("AUROC_num", ascending=False)
    best_model_name = str(dev_a_rank.iloc[0]["Model"])
    print(f"\n>>> Best Model on Dev 10-fold CV (Model A Clinical): {best_model_name} (AUROC={dev_a_rank.iloc[0]['AUROC_num']:.4f})")

    # 4. Paired DeLong Test: Every Model vs. Logistic Regression baseline (within Model A)
    delong_vs_lr_rows = []
    for mname in get_models().keys():
        if mname == "Logistic Regression":
            continue
        for cname, y_t, key in [
            ("Dev_2007_2016 (10-fold CV)", y_dev, "Dev_OOF"),
            ("Val1_2017_2020 (Pre-pandemic)", y_v1, "Val1"),
            ("Val2_2021_2023 (Post-pandemic)", y_v2, "Val2"),
        ]:
            auc_lr, auc_m, diff, p = delong_paired_test(
                y_t, preds_a["Logistic Regression"][key], preds_a[mname][key]
            )
            delong_vs_lr_rows.append(
                {
                    "Model": mname,
                    "Cohort": cname,
                    "AUROC_LR": round(auc_lr, 4),
                    "AUROC_Model": round(auc_m, 4),
                    "Diff_vs_LR": round(diff, 4),
                    "DeLong_P": round(p, 4),
                    "Significant_0.05": "YES" if p < 0.05 else "NO",
                }
            )
    delong_vs_lr_df = pd.DataFrame(delong_vs_lr_rows)

    # 5. Export Table 2 Workbook (clean 6 core metrics in main sheets)
    clean_cols = ["Model", "Cohort", "AUROC (95% CI)", "Accuracy", "Sensitivity", "Specificity", "F1_Score", "Brier_Score"]
    out_xlsx = OUT_DIR / "Table2_Model_Comparison.xlsx"
    with pd.ExcelWriter(out_xlsx, engine="openpyxl") as writer:
        main_a[clean_cols].to_excel(writer, sheet_name="Table2_ModelA_Clinical", index=False)
        main_b[clean_cols].to_excel(writer, sheet_name="Table2_ModelB_PlusLabs", index=False)
        delong_ab_df.to_excel(writer, sheet_name="DeLong_ModelA_vs_ModelB", index=False)
        delong_vs_lr_df.to_excel(writer, sheet_name="DeLong_Models_vs_LR", index=False)
        pd.concat([ext_a, ext_b], ignore_index=True).to_excel(writer, sheet_name="TableS2_Extended_Metrics", index=False)

    # 6. Export Patient-Level Predictions & Fitted Artifacts (for Step 5 SHAP & Step 6 Subgroups)
    pred_dev = dev[["SEQN", "cohort", "cycle", "wt_mec", TARGET_COL, "y_mod_sev_limit"]].copy()
    pred_v1 = val1[["SEQN", "cohort", "cycle", "wt_mec", TARGET_COL, "y_mod_sev_limit"]].copy()
    pred_v2 = val2[["SEQN", "cohort", "cycle", "wt_mec", TARGET_COL, "y_mod_sev_limit"]].copy()
    for mname in get_models().keys():
        slug = mname.replace(" ", "_")
        pred_dev[f"probA_{slug}"] = np.round(preds_a[mname]["Dev_OOF"], 6)
        pred_v1[f"probA_{slug}"] = np.round(preds_a[mname]["Val1"], 6)
        pred_v2[f"probA_{slug}"] = np.round(preds_a[mname]["Val2"], 6)
        pred_dev[f"probB_{slug}"] = np.round(preds_b[mname]["Dev_OOF"], 6)
        pred_v1[f"probB_{slug}"] = np.round(preds_b[mname]["Val1"], 6)
        pred_v2[f"probB_{slug}"] = np.round(preds_b[mname]["Val2"], 6)

    with pd.ExcelWriter(OUT_DIR / "predictions_all_models.xlsx", engine="openpyxl") as writer:
        pred_dev.to_excel(writer, sheet_name="Dev_OOF_Preds", index=False)
        pred_v1.to_excel(writer, sheet_name="Val1_Preds", index=False)
        pred_v2.to_excel(writer, sheet_name="Val2_Preds", index=False)

    joblib.dump(
        {
            "best_model_name": best_model_name,
            "tier1_features": TIER1_FEATURES,
            "tier2_features": TIER2_FEATURES,
            "nominal_cols": NOMINAL_COLS,
            "tier1_num_cols": TIER1_NUM_COLS,
            "pipes_model_a": pipes_a,
            "pipes_model_b": pipes_b,
            "thresholds_model_a": thrs_a,
            "thresholds_model_b": thrs_b,
        },
        OUT_DIR / "best_model_artifacts.joblib",
    )

    # 7. Generate Publication Figures
    plot_figure2_performance(y_dev, y_v1, y_v2, preds_a, best_model_name)
    plot_figure3_model_a_vs_b(delong_ab_df)

    print("\n=== DeLong Summary: Model A (Clinical 33) vs Model B (+Labs 41) ===")
    print(delong_ab_df.to_string(index=False))

    print(f"\nAll Step 4 outputs saved to: {OUT_DIR}")


if __name__ == "__main__":
    main()
