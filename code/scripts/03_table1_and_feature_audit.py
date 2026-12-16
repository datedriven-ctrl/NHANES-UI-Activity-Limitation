"""
Step 3: Survey-weighted Table 1 (Complex Survey Design: SDMVSTRA, SDMVPSU, wt_mec),
Three-Cohort Comparison (Table S1), and Development-Set-Only Feature Collinearity (VIF)
& Preliminary Univariate / LASSO Screening Audit.

Locked Decisions:
  - Primary outcome: y_any_limit (KIQ052 >= 2)
  - Sensitivity outcome: y_mod_sev_limit (KIQ052 >= 3)
  - Excluded due to 2021-2023 questionnaire shift: leisure_mvpa_min_wk, mvpa_active
  - Strictly excluded for anti-leakage: KIQ050

Outputs:
  code/results/step3_table1_features/Table1_Baseline_Characteristics.xlsx
    - Table1_Dev_by_Outcome (Dev 2007-2016: Overall vs No Limitation vs Activity Limitation, weighted + P)
    - TableS1_Three_Cohorts (Dev 2007-2016 vs Val1 2017-2020 vs Val2 2021-2023, weighted)
    - Feature_VIF_Audit (multicollinearity check on Dev set)
    - Feature_Screening_Dev (univariate AUROC + 10-fold LASSO on Dev set only)
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegressionCV
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = PROJECT_ROOT / "code" / "dataset" / "processed" / "nhanes_ui_cohort_2007_2023.xlsx"
DATA_SHEET = "All_UI_Patients"
OUT_DIR = PROJECT_ROOT / "code" / "results" / "step3_table1_features"


# ---------------------------------------------------------------------------
# Complex Survey Design Utilities (Taylor Series Linearization)
# ---------------------------------------------------------------------------
def weighted_mean_se_taylor(
    y: np.ndarray, w: np.ndarray, strata: np.ndarray, psu: np.ndarray
) -> Tuple[float, float, float]:
    """
    Compute complex survey weighted mean, Taylor-linearized SE, and weighted SD.
    Handles single-PSU strata gracefully by skipping single-PSU variance contribution
    (standard lonely-PSU conservative handling).
    """
    mask = np.isfinite(y) & np.isfinite(w) & (w > 0) & np.isfinite(strata) & np.isfinite(psu)
    if mask.sum() < 2:
        return np.nan, np.nan, np.nan

    yv, wv, sv, pv = y[mask], w[mask], strata[mask], psu[mask]
    w_sum = wv.sum()
    mu = float(np.sum(wv * yv) / w_sum)
    var_w = float(np.sum(wv * (yv - mu) ** 2) / w_sum)
    sd_w = float(np.sqrt(max(var_w, 0.0)))

    # Taylor linearized residuals: z_i = w_i * (y_i - mu) / sum(w)
    z = wv * (yv - mu) / w_sum
    df_tmp = pd.DataFrame({"s": sv, "p": pv, "z": z})
    psu_totals = df_tmp.groupby(["s", "p"], sort=False)["z"].sum().reset_index()

    var_mu = 0.0
    for _, grp in psu_totals.groupby("s", sort=False):
        m = len(grp)
        if m >= 2:
            vals = grp["z"].to_numpy()
            var_mu += (m / (m - 1.0)) * np.sum((vals - vals.mean()) ** 2)

    se = float(np.sqrt(max(var_mu, 0.0)))
    return mu, se, sd_w


def weighted_quantile(y: np.ndarray, w: np.ndarray, qs: List[float]) -> List[float]:
    mask = np.isfinite(y) & np.isfinite(w) & (w > 0)
    if mask.sum() == 0:
        return [np.nan for _ in qs]
    yv, wv = y[mask], w[mask]
    order = np.argsort(yv)
    yv, wv = yv[order], wv[order]
    cdf = np.cumsum(wv) / np.sum(wv)
    return [float(np.interp(q, cdf, yv)) for q in qs]


def survey_two_group_p_continuous(
    y: np.ndarray, g: np.ndarray, w: np.ndarray, strata: np.ndarray, psu: np.ndarray
) -> float:
    """Design-based Wald t-test comparing weighted means between g==0 and g==1."""
    m0 = g == 0
    m1 = g == 1
    mu0, se0, _ = weighted_mean_se_taylor(y[m0], w[m0], strata[m0], psu[m0])
    mu1, se1, _ = weighted_mean_se_taylor(y[m1], w[m1], strata[m1], psu[m1])
    denom = np.sqrt(se0**2 + se1**2)
    if not np.isfinite(denom) or denom <= 0:
        return np.nan
    z_stat = (mu1 - mu0) / denom
    # Degrees of freedom = #PSUs - #Strata
    valid = np.isfinite(y) & np.isfinite(g) & np.isfinite(w) & (w > 0)
    n_strata = len(np.unique(strata[valid]))
    n_psu = len(pd.DataFrame({"s": strata[valid], "p": psu[valid]}).drop_duplicates())
    dof = max(n_psu - n_strata, 1)
    p = 2.0 * (1.0 - stats.t.cdf(abs(z_stat), df=dof))
    return float(p)


def survey_categorical_p(
    x: np.ndarray, g: np.ndarray, w: np.ndarray, strata: np.ndarray, psu: np.ndarray
) -> float:
    """
    Rao-Scott first-order design-adjusted chi-square test using average design effect
    across category proportions.
    """
    valid = np.isfinite(x) & np.isfinite(g) & np.isfinite(w) & (w > 0) & np.isfinite(strata) & np.isfinite(psu)
    if valid.sum() < 10:
        return np.nan
    xv, gv, wv, sv, pv = x[valid], g[valid], w[valid], strata[valid], psu[valid]
    cats = np.unique(xv)
    grps = np.unique(gv)
    if len(cats) < 2 or len(grps) < 2:
        return np.nan

    # Effective sample size scaling via normalized weights (sum to N)
    n = len(xv)
    w_norm = wv * (n / wv.sum())
    obs = np.zeros((len(cats), len(grps)), dtype=float)
    for i, c in enumerate(cats):
        for j, gr in enumerate(grps):
            obs[i, j] = w_norm[(xv == c) & (gv == gr)].sum()

    row_sums = obs.sum(axis=1, keepdims=True)
    col_sums = obs.sum(axis=0, keepdims=True)
    exp = row_sums @ col_sums / obs.sum()
    if (exp <= 0).any():
        return np.nan
    chi2_raw = float(np.sum((obs - exp) ** 2 / exp))

    # Estimate mean design effect (DEFF) across cells
    deffs = []
    for c in cats:
        ind = (xv == c).astype(float)
        p_hat, se_hat, _ = weighted_mean_se_taylor(ind, wv, sv, pv)
        srs_var = p_hat * (1.0 - p_hat) / n
        if srs_var > 0 and np.isfinite(se_hat):
            deffs.append((se_hat**2) / srs_var)
    mean_deff = float(np.mean(deffs)) if deffs else 1.0
    mean_deff = max(mean_deff, 1.0)

    df_chi = (len(cats) - 1) * (len(grps) - 1)
    f_stat = (chi2_raw / mean_deff) / df_chi
    n_strata = len(np.unique(sv))
    n_psu = len(pd.DataFrame({"s": sv, "p": pv}).drop_duplicates())
    dof2 = max((n_psu - n_strata) * df_chi, 1)
    p = float(1.0 - stats.f.cdf(f_stat, df_chi, dof2))
    return p


def fmt_p(p: float) -> str:
    if pd.isna(p):
        return "-"
    if p < 0.001:
        return "<0.001"
    return f"{p:.3f}"


# ---------------------------------------------------------------------------
# Table 1 Specification
# ---------------------------------------------------------------------------
CONTINUOUS_VARS = [
    ("age", "Age (years), mean ± SE", "mean"),
    ("pir", "Family PIR, mean ± SE", "mean"),
    ("bmi", "BMI (kg/m²), mean ± SE", "mean"),
    ("waist_cm", "Waist circumference (cm), mean ± SE", "mean"),
    ("sandvik_ssi", "Sandvik Severity Index (0–12), median (IQR)", "median"),
    ("nocturia_n", "Nocturia episodes/night (0–5+), mean ± SE", "mean"),
    ("sedentary_min", "Sedentary time (min/day), median (IQR)", "median"),
    ("sleep_hours", "Weekday sleep duration (hours), mean ± SE", "mean"),
    ("phq9_score", "PHQ-9 depression score (0–27), median (IQR)", "median"),
    ("comorbidity_count", "Comorbidity count (0–11), mean ± SE", "mean"),
    ("rx_count_cat", "Prescription medications (0–5+), mean ± SE", "mean"),
    ("egfr", "eGFR (CKD-EPI 2021, mL/min/1.73m²), mean ± SE", "mean"),
    ("uacr", "Urine ACR (mg/g), median (IQR)", "median"),
    ("hba1c", "HbA1c (%), mean ± SE", "mean"),
    ("hemoglobin", "Hemoglobin (g/dL), mean ± SE", "mean"),
    ("albumin", "Serum albumin (g/dL), mean ± SE", "mean"),
    ("uric_acid", "Serum uric acid (mg/dL), mean ± SE", "mean"),
    ("nlr", "Neutrophil-to-lymphocyte ratio (NLR), median (IQR)", "median"),
    ("sii", "Systemic immune-inflammation index (SII), median (IQR)", "median"),
]

CATEGORICAL_VARS = [
    ("sex_female", "Sex", {0: "Male", 1: "Female"}),
    ("race_eth", "Race/Ethnicity", {
        1: "Mexican American",
        2: "Other Hispanic",
        3: "Non-Hispanic White",
        4: "Non-Hispanic Black",
        5: "Other / Multiracial",
    }),
    ("education", "Education Level", {0: "Less than high school", 1: "High school / GED", 2: "Some college or above"}),
    ("marital", "Marital Status", {1: "Married / Living with partner", 2: "Widowed / Divorced / Separated", 3: "Never married"}),
    ("ui_subtype", "Urinary Incontinence Subtype", {1: "Stress UI (SUI) only", 2: "Urge UI (UUI) only", 3: "Mixed UI (MUI)"}),
    ("ui_freq", "Leakage Frequency (KIQ005)", {
        1: "Never (rare/isolated)",
        2: "<1 time/month",
        3: "A few times/month",
        4: "A few times/week",
        5: "Every day and/or night",
    }),
    ("ui_amount", "Leakage Amount (KIQ010)", {0: "None (skipped)", 1: "Drops", 2: "Small splashes", 3: "More"}),
    ("smoking_status", "Smoking Status", {0: "Never", 1: "Former", 2: "Current"}),
    ("alcohol_use", "Alcohol Use (Past 12 mo)", {0: "Non-drinker", 1: "Light-to-moderate", 2: "Heavy"}),
    ("gen_health", "Self-Rated General Health", {1: "Excellent", 2: "Very good", 3: "Good", 4: "Fair", 5: "Poor"}),
    ("mental_health_visit", "Mental Health Visit (Past 12 mo)", {1: "Yes"}),
    ("ckd_self", "Self-Reported Weak/Failing Kidneys", {1: "Yes"}),
    ("hx_hypertension", "Hypertension", {1: "Yes"}),
    ("hx_hyperchol", "Hypercholesterolemia", {1: "Yes"}),
    ("hx_diabetes", "Diabetes", {1: "Yes"}),
    ("hx_arthritis", "Arthritis", {1: "Yes"}),
    ("hx_asthma", "Asthma", {1: "Yes"}),
    ("hx_copd", "COPD / Emphysema / Chronic Bronchitis", {1: "Yes"}),
    ("hx_cvd", "Cardiovascular Disease (CHF/CHD/Angina/MI)", {1: "Yes"}),
    ("hx_stroke", "Stroke", {1: "Yes"}),
    ("hx_thyroid", "Thyroid Disease", {1: "Yes"}),
    ("hx_liver", "Liver Condition", {1: "Yes"}),
    ("hx_cancer", "History of Malignancy", {1: "Yes"}),
    ("polypharmacy", "Polypharmacy (≥5 Prescription Meds)", {1: "Yes"}),
]


def summarize_continuous(df: pd.DataFrame, col: str, kind: str) -> str:
    y = df[col].to_numpy(dtype=float)
    w = df["wt_mec"].to_numpy(dtype=float)
    s = df["SDMVSTRA"].to_numpy(dtype=float)
    p = df["SDMVPSU"].to_numpy(dtype=float)
    if kind == "mean":
        mu, se, _ = weighted_mean_se_taylor(y, w, s, p)
        return f"{mu:.2f} ± {se:.2f}" if np.isfinite(mu) else "-"
    q25, q50, q75 = weighted_quantile(y, w, [0.25, 0.50, 0.75])
    return f"{q50:.2f} ({q25:.2f}–{q75:.2f})" if np.isfinite(q50) else "-"


def summarize_cat_level(df: pd.DataFrame, col: str, level: float) -> str:
    valid = df[col].notna() & df["wt_mec"].notna() & (df["wt_mec"] > 0)
    if not valid.any():
        return "-"
    sub = df.loc[valid]
    n_lvl = int((sub[col] == level).sum())
    pct_w = float(sub.loc[sub[col] == level, "wt_mec"].sum() / sub["wt_mec"].sum() * 100.0)
    return f"{n_lvl:,} ({pct_w:.1f}%)"


def build_table1_dev_by_outcome(dev: pd.DataFrame) -> pd.DataFrame:
    d0 = dev[dev["y_any_limit"] == 0]
    d1 = dev[dev["y_any_limit"] == 1]

    rows = [
        {
            "Characteristic": "Unweighted N (Weighted %)",
            "Dev_Overall": f"{len(dev):,} (100.0%)",
            "No_Limitation_KIQ052_1": f"{len(d0):,} ({d0['wt_mec'].sum()/dev['wt_mec'].sum()*100:.1f}%)",
            "Activity_Limitation_KIQ052_ge2": f"{len(d1):,} ({d1['wt_mec'].sum()/dev['wt_mec'].sum()*100:.1f}%)",
            "P_value": "-",
        }
    ]

    for col, label, kind in CONTINUOUS_VARS:
        p = survey_two_group_p_continuous(
            dev[col].to_numpy(float),
            dev["y_any_limit"].to_numpy(float),
            dev["wt_mec"].to_numpy(float),
            dev["SDMVSTRA"].to_numpy(float),
            dev["SDMVPSU"].to_numpy(float),
        )
        rows.append(
            {
                "Characteristic": label,
                "Dev_Overall": summarize_continuous(dev, col, kind),
                "No_Limitation_KIQ052_1": summarize_continuous(d0, col, kind),
                "Activity_Limitation_KIQ052_ge2": summarize_continuous(d1, col, kind),
                "P_value": fmt_p(p),
            }
        )

    for col, label, mapping in CATEGORICAL_VARS:
        p = survey_categorical_p(
            dev[col].to_numpy(float),
            dev["y_any_limit"].to_numpy(float),
            dev["wt_mec"].to_numpy(float),
            dev["SDMVSTRA"].to_numpy(float),
            dev["SDMVPSU"].to_numpy(float),
        )
        if len(mapping) == 1:
            lvl = next(iter(mapping.keys()))
            rows.append(
                {
                    "Characteristic": f"{label}, n (weighted %)",
                    "Dev_Overall": summarize_cat_level(dev, col, lvl),
                    "No_Limitation_KIQ052_1": summarize_cat_level(d0, col, lvl),
                    "Activity_Limitation_KIQ052_ge2": summarize_cat_level(d1, col, lvl),
                    "P_value": fmt_p(p),
                }
            )
        else:
            rows.append(
                {
                    "Characteristic": f"{label}, n (weighted %)",
                    "Dev_Overall": "",
                    "No_Limitation_KIQ052_1": "",
                    "Activity_Limitation_KIQ052_ge2": "",
                    "P_value": fmt_p(p),
                }
            )
            for lvl, lvl_name in mapping.items():
                rows.append(
                    {
                        "Characteristic": f"    {lvl_name}",
                        "Dev_Overall": summarize_cat_level(dev, col, lvl),
                        "No_Limitation_KIQ052_1": summarize_cat_level(d0, col, lvl),
                        "Activity_Limitation_KIQ052_ge2": summarize_cat_level(d1, col, lvl),
                        "P_value": "",
                    }
                )
    return pd.DataFrame(rows)


def build_table_s1_three_cohorts(df: pd.DataFrame) -> pd.DataFrame:
    c_dev = df[df["cohort"] == "Dev_2007_2016"]
    c_v1 = df[df["cohort"] == "Val1_2017_2020"]
    c_v2 = df[df["cohort"] == "Val2_2021_2023"]

    rows = [
        {
            "Characteristic": "Unweighted N",
            "Dev_2007_2016": f"{len(c_dev):,}",
            "Val1_2017_2020": f"{len(c_v1):,}",
            "Val2_2021_2023": f"{len(c_v2):,}",
        },
        {
            "Characteristic": "Primary Outcome: Any Activity Limitation (KIQ052 ≥ 2), n (weighted %)",
            "Dev_2007_2016": summarize_cat_level(c_dev, "y_any_limit", 1),
            "Val1_2017_2020": summarize_cat_level(c_v1, "y_any_limit", 1),
            "Val2_2021_2023": summarize_cat_level(c_v2, "y_any_limit", 1),
        },
        {
            "Characteristic": "Sensitivity Outcome: Moderate-to-Severe Limitation (KIQ052 ≥ 3), n (weighted %)",
            "Dev_2007_2016": summarize_cat_level(c_dev, "y_mod_sev_limit", 1),
            "Val1_2017_2020": summarize_cat_level(c_v1, "y_mod_sev_limit", 1),
            "Val2_2021_2023": summarize_cat_level(c_v2, "y_mod_sev_limit", 1),
        },
    ]

    for col, label, kind in CONTINUOUS_VARS:
        rows.append(
            {
                "Characteristic": label,
                "Dev_2007_2016": summarize_continuous(c_dev, col, kind),
                "Val1_2017_2020": summarize_continuous(c_v1, col, kind),
                "Val2_2021_2023": summarize_continuous(c_v2, col, kind),
            }
        )

    for col, label, mapping in CATEGORICAL_VARS:
        if len(mapping) == 1:
            lvl = next(iter(mapping.keys()))
            rows.append(
                {
                    "Characteristic": f"{label}, n (weighted %)",
                    "Dev_2007_2016": summarize_cat_level(c_dev, col, lvl),
                    "Val1_2017_2020": summarize_cat_level(c_v1, col, lvl),
                    "Val2_2021_2023": summarize_cat_level(c_v2, col, lvl),
                }
            )
        else:
            rows.append(
                {
                    "Characteristic": f"{label}, n (weighted %)",
                    "Dev_2007_2016": "",
                    "Val1_2017_2020": "",
                    "Val2_2021_2023": "",
                }
            )
            for lvl, lvl_name in mapping.items():
                rows.append(
                    {
                        "Characteristic": f"    {lvl_name}",
                        "Dev_2007_2016": summarize_cat_level(c_dev, col, lvl),
                        "Val1_2017_2020": summarize_cat_level(c_v1, col, lvl),
                        "Val2_2021_2023": summarize_cat_level(c_v2, col, lvl),
                    }
                )
    return pd.DataFrame(rows)


def compute_vif_table(X_df: pd.DataFrame) -> pd.DataFrame:
    """Compute Variance Inflation Factor for every column using inverse correlation matrix."""
    imp = SimpleImputer(strategy="median")
    X = imp.fit_transform(X_df)
    X = StandardScaler().fit_transform(X)
    corr = np.corrcoef(X, rowvar=False)
    # Use pinv to remain stable if near-exact collinearity exists
    inv_corr = np.linalg.pinv(corr)
    vifs = np.diag(inv_corr)
    out = pd.DataFrame({"feature": X_df.columns, "VIF": np.round(vifs, 2)})
    out["flag"] = np.where(out["VIF"] >= 10, "HIGH (>=10)", np.where(out["VIF"] >= 5, "MODERATE (5-10)", "OK (<5)"))
    return out.sort_values("VIF", ascending=False).reset_index(drop=True)


def run_feature_screening_dev(dev: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Evaluate multicollinearity (VIF) BEFORE and AFTER dropping structural redundant pairs,
    plus univariate AUROC and 10-fold LASSO on Dev_2007_2016 ONLY (zero external leakage).
    """
    # Full candidate pool (excluding mvpa_active & leisure_mvpa_min_wk as decided)
    raw_candidates = [
        "ui_sui", "ui_uui", "ui_subtype", "ui_freq", "ui_amount", "sandvik_ssi",
        "nocturia_n", "ckd_self",
        "age", "sex_female", "race_eth", "education", "marital", "pir",
        "bmi", "waist_cm", "smoking_status", "alcohol_use", "sedentary_min", "sleep_hours",
        "phq9_score", "gen_health", "mental_health_visit",
        "hx_hypertension", "hx_hyperchol", "hx_diabetes", "hx_arthritis",
        "hx_asthma", "hx_copd", "hx_cvd", "hx_stroke", "hx_thyroid", "hx_liver", "hx_cancer",
        "comorbidity_count", "rx_count_cat", "polypharmacy",
        "egfr", "uacr", "hba1c", "hemoglobin", "albumin", "uric_acid", "nlr", "sii",
    ]
    vif_before = compute_vif_table(dev[raw_candidates])

    # Structurally non-redundant clean modeling feature set (resolving deterministic collinearity):
    # - Keep ui_sui & ui_uui (which define SUI/UUI/MUI uniquely; drop redundant integer ui_subtype or one-hot ui_subtype)
    #   Actually keeping ui_subtype (one-hot in linear / categorical in tree) is cleaner clinically than raw ui_sui+ui_uui,
    #   OR keep ui_freq + ui_amount + sandvik_ssi? Wait: check VIF before/after!
    # - Drop comorbidity_count (exact linear sum of the 11 hx_* indicators!)
    # - Drop polypharmacy (thresholded indicator of rx_count_cat!)
    # - Drop waist_cm vs bmi check (let's see exact VIF of bmi & waist_cm first!)
    clean_candidates = [
        "ui_subtype", "ui_freq", "ui_amount", "sandvik_ssi",
        "nocturia_n", "ckd_self",
        "age", "sex_female", "race_eth", "education", "marital", "pir",
        "bmi", "waist_cm", "smoking_status", "alcohol_use", "sedentary_min", "sleep_hours",
        "phq9_score", "gen_health", "mental_health_visit",
        "hx_hypertension", "hx_hyperchol", "hx_diabetes", "hx_arthritis",
        "hx_asthma", "hx_copd", "hx_cvd", "hx_stroke", "hx_thyroid", "hx_liver", "hx_cancer",
        "rx_count_cat",
        "egfr", "uacr", "hba1c", "hemoglobin", "albumin", "uric_acid", "nlr", "sii",
    ]
    vif_after = compute_vif_table(dev[clean_candidates])

    # Univariate AUROC + LASSO screening (on Dev_2007_2016 only)
    y = dev["y_any_limit"].to_numpy(int)
    uni_rows = []
    for col in clean_candidates:
        s = dev[col]
        m = s.notna()
        auc_raw = roc_auc_score(y[m], s[m])
        direction = "+" if auc_raw >= 0.5 else "-"
        auc_abs = max(auc_raw, 1.0 - auc_raw)
        uni_rows.append(
            {
                "feature": col,
                "tier": "Tier2_Lab" if col in {"egfr", "uacr", "hba1c", "hemoglobin", "albumin", "uric_acid", "nlr", "sii"} else "Tier1_Clinical",
                "dev_miss_pct": round(s.isna().mean() * 100, 2),
                "univariate_auroc": round(auc_abs, 4),
                "direction": direction,
            }
        )
    screen_df = pd.DataFrame(uni_rows)

    # One-hot nominal features for LASSO screening
    X_lasso = dev[clean_candidates].copy()
    # Log-transform heavily skewed lab features for linear LASSO
    for sk_col in ["uacr", "nlr", "sii"]:
        X_lasso[sk_col] = np.log1p(np.maximum(X_lasso[sk_col], 0))
    nom_cols = ["ui_subtype", "race_eth", "marital", "smoking_status", "alcohol_use"]
    for c in nom_cols:
        X_lasso[c] = X_lasso[c].fillna(X_lasso[c].mode()[0]).astype(int).astype(str)
    X_enc = pd.get_dummies(X_lasso, columns=nom_cols, drop_first=True, dtype=float)
    imp = SimpleImputer(strategy="median")
    X_mat = StandardScaler().fit_transform(imp.fit_transform(X_enc))

    lasso = LogisticRegressionCV(
        Cs=np.logspace(-3, 1, 30),
        cv=10,
        penalty="l1",
        solver="saga",
        scoring="roc_auc",
        max_iter=3000,
        random_state=42,
        n_jobs=-1,
    )
    lasso.fit(X_mat, y)
    coefs = pd.Series(lasso.coef_[0], index=X_enc.columns)

    # Aggregate max |coef| back to base feature name
    base_max_coef = {}
    for col in clean_candidates:
        matched = [c for c in coefs.index if c == col or c.startswith(f"{col}_")]
        best_c = max(matched, key=lambda k: abs(coefs[k]))
        base_max_coef[col] = round(float(coefs[best_c]), 4)

    screen_df["lasso_std_coef"] = screen_df["feature"].map(base_max_coef)
    screen_df["lasso_abs_coef"] = screen_df["lasso_std_coef"].abs()
    screen_df["lasso_selected"] = np.where(screen_df["lasso_abs_coef"] > 0.001, "YES", "NO")
    screen_df = screen_df.sort_values(["lasso_abs_coef", "univariate_auroc"], ascending=False).reset_index(drop=True)

    return vif_before, vif_after, screen_df


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_excel(DATA_PATH, sheet_name=DATA_SHEET)
    dev = df[df["cohort"] == "Dev_2007_2016"].copy()

    print("Building Survey-Weighted Table 1 (Dev 2007-2016 by KIQ052 >= 2)...")
    t1_dev = build_table1_dev_by_outcome(dev)

    print("Building Survey-Weighted Table S1 (Three-Cohort Comparison)...")
    ts1_cohorts = build_table_s1_three_cohorts(df)

    print("Running VIF multicollinearity audit & 10-fold LASSO screening on Dev cohort...")
    vif_before, vif_after, screen_df = run_feature_screening_dev(dev)

    out_xlsx = OUT_DIR / "Table1_Baseline_Characteristics.xlsx"
    with pd.ExcelWriter(out_xlsx, engine="openpyxl") as writer:
        t1_dev.to_excel(writer, sheet_name="Table1_Dev_by_Outcome", index=False)
        ts1_cohorts.to_excel(writer, sheet_name="TableS1_Three_Cohorts", index=False)
        vif_before.to_excel(writer, sheet_name="VIF_Before_Cleanup", index=False)
        vif_after.to_excel(writer, sheet_name="VIF_After_Cleanup", index=False)
        screen_df.to_excel(writer, sheet_name="Dev_Feature_Screening", index=False)

    print("\n=== HIGH / MODERATE VIF BEFORE CLEANUP ===")
    print(vif_before[vif_before["VIF"] >= 5].to_string(index=False))

    print("\n=== HIGH / MODERATE VIF AFTER STRUCTURAL CLEANUP ===")
    print(vif_after[vif_after["VIF"] >= 5].to_string(index=False))

    print("\n=== TOP 20 PREDICTORS ON DEV (10-FOLD LASSO & UNIVARIATE AUROC) ===")
    print(screen_df.head(20).to_string(index=False))

    print("\n=== KEY TABLE 1 HIGHLIGHTS (DEV 2007-2016, SURVEY-WEIGHTED) ===")
    key_rows = t1_dev[
        t1_dev["Characteristic"].str.contains(
            "Unweighted N|Age|BMI|Sandvik|Nocturia|PHQ-9|Comorbidity|Prescription|eGFR|Stress UI|Urge UI|Mixed UI|Female|Poor",
            case=False,
            na=False,
        )
    ]
    print(key_rows.to_string(index=False))
    print(f"\nSaved Step 3 workbook to: {out_xlsx}")


if __name__ == "__main__":
    main()
