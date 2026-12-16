"""
Step 2: Clean, harmonize, merge, and audit NHANES 2007-2023 (7 non-overlapping cycles)
into a patient-level (1 row = 1 SEQN) Excel workbook and comprehensive audit report.

Outputs:
  1. code/dataset/processed/nhanes_ui_cohort_2007_2023.xlsx
       - All_UI_Patients (primary harmonized cohort: age>=20, MEC, non-pregnant, SUI/UUI, valid KIQ052)
       - Dev_2007_2016
       - Val1_2017_2020
       - Val2_2021_2023
       - Variable_Guide
  2. code/dataset/processed/nhanes_ui_cohort_2007_2023.csv (exact mirror for fast ML scripts)
  3. code/dataset/processed/nhanes_ui_sens_incl_kiq046_2007_2020.csv (sensitivity cohort incl. isolated KIQ046=1)
  4. code/dataset/processed/cohort_audit_report.xlsx
       - Flowchart_Counts
       - KIQ052_Outcome_Rates
       - Missingness_Audit
       - Cycle_Drift_Audit
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_ROOT = PROJECT_ROOT / "code" / "dataset" / "official_raw"
OUT_ROOT = PROJECT_ROOT / "code" / "dataset" / "processed"

CYCLES: List[Dict[str, str]] = [
    {"folder": "2007-2008_E", "label": "2007-2008", "mode": "suffix", "tag": "_E", "cohort": "Dev_2007_2016"},
    {"folder": "2009-2010_F", "label": "2009-2010", "mode": "suffix", "tag": "_F", "cohort": "Dev_2007_2016"},
    {"folder": "2011-2012_G", "label": "2011-2012", "mode": "suffix", "tag": "_G", "cohort": "Dev_2007_2016"},
    {"folder": "2013-2014_H", "label": "2013-2014", "mode": "suffix", "tag": "_H", "cohort": "Dev_2007_2016"},
    {"folder": "2015-2016_I", "label": "2015-2016", "mode": "suffix", "tag": "_I", "cohort": "Dev_2007_2016"},
    {"folder": "2017-2020_P", "label": "2017-2020", "mode": "prefix", "tag": "P_", "cohort": "Val1_2017_2020"},
    {"folder": "2021-2023_L", "label": "2021-2023", "mode": "suffix", "tag": "_L", "cohort": "Val2_2021_2023"},
]

SAS_ZERO_EPS = 1e-12


def load_xpt(folder: str, module: str, mode: str, tag: str) -> pd.DataFrame:
    fname = f"{tag}{module}.xpt" if mode == "prefix" else f"{module}{tag}.xpt"
    df = pd.read_sas(RAW_ROOT / folder / fname, format="xport")
    # Fix SAS XPORT zero representation (~5.3976e-79 -> exact 0.0)
    num_cols = df.select_dtypes(include=[np.number]).columns
    for c in num_cols:
        arr = df[c].to_numpy(dtype="float64", copy=True)
        mask = np.isfinite(arr) & (np.abs(arr) < SAS_ZERO_EPS)
        if mask.any():
            arr[mask] = 0.0
            df[c] = arr
    df["SEQN"] = df["SEQN"].round().astype("Int64")
    return df


def clean_codes(series: pd.Series, missing_codes: Tuple[float, ...]) -> pd.Series:
    s = pd.to_numeric(series, errors="coerce")
    return s.where(~s.isin(missing_codes), np.nan)


def map_yes_no(series: pd.Series) -> pd.Series:
    """NHANES 1=Yes -> 1, 2=No -> 0, others (7, 9, NaN) -> NaN."""
    s = pd.to_numeric(series, errors="coerce")
    out = pd.Series(np.nan, index=s.index, dtype="float64")
    out[s == 1] = 1.0
    out[s == 2] = 0.0
    return out


def compute_egfr_ckdepi_2021(scr: pd.Series, age: pd.Series, sex_female: pd.Series) -> pd.Series:
    """
    2021 CKD-EPI Creatinine (race-free) equation (mL/min/1.73m^2).
    sex_female: 1 = Female, 0 = Male.
    """
    valid = scr.notna() & (scr > 0) & age.notna() & sex_female.notna()
    egfr = pd.Series(np.nan, index=scr.index, dtype="float64")
    if not valid.any():
        return egfr

    k = np.where(sex_female[valid] == 1, 0.7, 0.9)
    alpha = np.where(sex_female[valid] == 1, -0.241, -0.302)
    sex_mult = np.where(sex_female[valid] == 1, 1.012, 1.0)
    ratio = scr[valid].to_numpy() / k
    val = (
        142.0
        * np.power(np.minimum(ratio, 1.0), alpha)
        * np.power(np.maximum(ratio, 1.0), -1.200)
        * np.power(0.9938, age[valid].to_numpy())
        * sex_mult
    )
    egfr.loc[valid] = np.round(val, 2)
    return egfr


def decode_bytes_col(s: pd.Series) -> pd.Series:
    return s.apply(lambda v: v.decode("utf-8").strip() if isinstance(v, (bytes, bytearray)) else ("" if pd.isna(v) else str(v).strip()))


def compute_leisure_mvpa(df: pd.DataFrame, cycle_label: str) -> pd.Series:
    """
    Harmonize weekly leisure-time moderate-to-vigorous physical activity (MVPA equivalent minutes/week):
        MVPA_eq = moderate_min_per_week + 2 * vigorous_min_per_week
    2007-2020 (GPAQ): PAQ650/655/PAD660 (vigorous) + PAQ665/670/PAD675 (moderate)
    2021-2023 (PAQ_L): PAD790Q/U + PAD800 (moderate) + PAD810Q/U + PAD820 (vigorous)
    """
    idx = df.index
    if cycle_label != "2021-2023":
        vig_yn = clean_codes(df["PAQ650"], (7, 9))
        vig_days = clean_codes(df["PAQ655"], (77, 99))
        vig_min = clean_codes(df["PAD660"], (7777, 9999))
        vig_wk = pd.Series(np.nan, index=idx, dtype="float64")
        vig_wk[vig_yn == 2] = 0.0
        m_v = (vig_yn == 1) & vig_days.notna() & vig_min.notna() & (vig_days <= 7) & (vig_min <= 960)
        vig_wk[m_v] = vig_days[m_v] * vig_min[m_v]

        mod_yn = clean_codes(df["PAQ665"], (7, 9))
        mod_days = clean_codes(df["PAQ670"], (77, 99))
        mod_min = clean_codes(df["PAD675"], (7777, 9999))
        mod_wk = pd.Series(np.nan, index=idx, dtype="float64")
        mod_wk[mod_yn == 2] = 0.0
        m_m = (mod_yn == 1) & mod_days.notna() & mod_min.notna() & (mod_days <= 7) & (mod_min <= 960)
        mod_wk[m_m] = mod_days[m_m] * mod_min[m_m]
    else:
        unit_mult = {"D": 7.0, "W": 1.0, "M": 12.0 / 52.0, "Y": 1.0 / 52.0}

        def calc_paq_l(q_col: str, u_col: str, dur_col: str) -> pd.Series:
            q = clean_codes(df[q_col], (7777, 9999))
            u = decode_bytes_col(df[u_col]).map(unit_mult)
            dur = clean_codes(df[dur_col], (7777, 9999))
            out = pd.Series(np.nan, index=idx, dtype="float64")
            out[q == 0] = 0.0
            valid = (q > 0) & u.notna() & dur.notna() & (dur <= 960)
            out[valid] = q[valid] * u[valid] * dur[valid]
            return out

        mod_wk = calc_paq_l("PAD790Q", "PAD790U", "PAD800")
        vig_wk = calc_paq_l("PAD810Q", "PAD810U", "PAD820")

    mvpa = mod_wk + 2.0 * vig_wk
    # Cap implausible > 5040 eq min/wk (12h/day every day) to NaN
    mvpa = mvpa.where(mvpa <= 5040, np.nan)
    return np.round(mvpa, 1)


def harmonize_alcohol(df: pd.DataFrame, cycle_label: str, sex_female: pd.Series) -> pd.Series:
    """
    Harmonize past-12-month alcohol drinking category across 2007-2023:
        0 = Non-drinker in past 12 months
        1 = Light-to-moderate drinker
        2 = Heavy drinker (weekly drinks >14 M / >7 F, OR >=5 M / >=4 F drinks per drinking day)
    """
    idx = df.index
    days_yr = pd.Series(np.nan, index=idx, dtype="float64")
    drinks_day = clean_codes(df["ALQ130"], (777, 999))

    if cycle_label in ("2017-2020", "2021-2023"):
        ever = clean_codes(df["ALQ111"], (7, 9))
        freq = clean_codes(df["ALQ121"], (77, 99))
        freq_to_days = {
            0: 0.0,
            1: 365.0,
            2: 300.0,
            3: 182.0,
            4: 104.0,
            5: 52.0,
            6: 30.0,
            7: 12.0,
            8: 9.0,
            9: 4.5,
            10: 1.5,
        }
        days_yr = freq.map(freq_to_days)
        days_yr[ever == 2] = 0.0
    else:
        a101 = clean_codes(df["ALQ101"], (7, 9))
        a110 = clean_codes(df["ALQ110"], (7, 9))
        q = clean_codes(df["ALQ120Q"], (777, 999))
        u = clean_codes(df["ALQ120U"], (7, 9))
        u_mult = u.map({1: 52.0, 2: 12.0, 3: 1.0})
        days_yr[q == 0] = 0.0
        valid_q = (q > 0) & u_mult.notna()
        days_yr[valid_q] = np.minimum(q[valid_q] * u_mult[valid_q], 365.0)
        # Lifetime non-drinkers (<12 drinks ever) skipped ALQ120Q -> 0 days/year
        days_yr[(a101 == 2) & (a110 == 2) & days_yr.isna()] = 0.0

    out = pd.Series(np.nan, index=idx, dtype="float64")
    out[days_yr == 0] = 0.0

    active = days_yr > 0
    weekly_drinks = (days_yr * drinks_day) / 52.0
    heavy_wk = np.where(sex_female == 1, weekly_drinks > 7.0, weekly_drinks > 14.0)
    heavy_occ = np.where(sex_female == 1, drinks_day >= 4.0, drinks_day >= 5.0)
    is_heavy = active & drinks_day.notna() & (heavy_wk | heavy_occ)
    is_mod = active & drinks_day.notna() & (~is_heavy)

    out[is_mod] = 1.0
    out[is_heavy] = 2.0
    return out


def process_cycle(cyc: Dict[str, str]) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, int]]:
    folder, label, mode, tag, cohort = (
        cyc["folder"],
        cyc["label"],
        cyc["mode"],
        cyc["tag"],
        cyc["cohort"],
    )

    demo = load_xpt(folder, "DEMO", mode, tag)
    kiq = load_xpt(folder, "KIQ_U", mode, tag)
    bmx = load_xpt(folder, "BMX", mode, tag)
    dpq = load_xpt(folder, "DPQ", mode, tag)
    huq = load_xpt(folder, "HUQ", mode, tag)
    paq = load_xpt(folder, "PAQ", mode, tag)
    slq = load_xpt(folder, "SLQ", mode, tag)
    smq = load_xpt(folder, "SMQ", mode, tag)
    alq = load_xpt(folder, "ALQ", mode, tag)
    mcq = load_xpt(folder, "MCQ", mode, tag)
    diq = load_xpt(folder, "DIQ", mode, tag)
    bpq = load_xpt(folder, "BPQ", mode, tag)
    rxq = load_xpt(folder, "RXQ_RX", mode, tag)
    biopro = load_xpt(folder, "BIOPRO", mode, tag)
    cbc = load_xpt(folder, "CBC", mode, tag)
    ghb = load_xpt(folder, "GHB", mode, tag)
    alb_cr = load_xpt(folder, "ALB_CR", mode, tag)

    # Collapse RXQ_RX to 1 row per SEQN
    if label != "2021-2023":
        rx_1row = rxq.groupby("SEQN", as_index=False).agg(
            RXDUSE=("RXDUSE", "first"),
            RXDCOUNT=("RXDCOUNT", "first"),
        )
    else:
        rx_1row = rxq[["SEQN", "RXQ033", "RXQ050"]].drop_duplicates(subset=["SEQN"])

    # Drop duplicate weight cols from lab tables before merge (keep WTPH2YR separately for 2021-2023)
    if "WTPH2YR" in biopro.columns:
        biopro = biopro.rename(columns={"WTPH2YR": "WTPH2YR_BIOPRO"})
    if "WTPH2YR" in cbc.columns:
        cbc = cbc.rename(columns={"WTPH2YR": "WTPH2YR_CBC"})
    if "WTPH2YR" in ghb.columns:
        ghb = ghb.rename(columns={"WTPH2YR": "WTPH2YR_GHB"})

    # Sequential left merge onto DEMO (assert 1:1 on SEQN)
    df = demo.copy()
    for name, tbl in [
        ("KIQ_U", kiq),
        ("BMX", bmx),
        ("DPQ", dpq),
        ("HUQ", huq),
        ("PAQ", paq),
        ("SLQ", slq),
        ("SMQ", smq),
        ("ALQ", alq),
        ("MCQ", mcq),
        ("DIQ", diq),
        ("BPQ", bpq),
        ("RXQ_RX", rx_1row),
        ("BIOPRO", biopro),
        ("CBC", cbc),
        ("GHB", ghb),
        ("ALB_CR", alb_cr),
    ]:
        assert tbl["SEQN"].is_unique, f"Duplicate SEQN in {folder}/{name}"
        df = df.merge(tbl, on="SEQN", how="left")

    # ---- Step-by-step Flowchart Tracking ----
    n_total = len(df)
    df_adult_mec = df[(df["RIDAGEYR"] >= 20) & (df["RIDSTATR"] == 2)].copy()
    n_adult_mec = len(df_adult_mec)

    df_nonpreg = df_adult_mec[df_adult_mec["RIDEXPRG"] != 1].copy()
    n_nonpreg = len(df_nonpreg)

    # SUI / UUI / Other UI flags
    sui = map_yes_no(df_nonpreg["KIQ042"])
    uui = map_yes_no(df_nonpreg["KIQ044"])
    has_sui_uui = (sui == 1) | (uui == 1)
    n_sui_uui = int(has_sui_uui.sum())

    kiq052 = clean_codes(df_nonpreg["KIQ052"], (7, 9))
    valid_kiq052 = kiq052.isin([1, 2, 3, 4, 5])

    primary_mask = has_sui_uui & valid_kiq052
    n_primary = int(primary_mask.sum())

    # Sensitivity mask: also include isolated KIQ046=1 (only exists in 2007-2020)
    if "KIQ046" in df_nonpreg.columns:
        other_ui = map_yes_no(df_nonpreg["KIQ046"])
        isolated_other_mask = (~has_sui_uui) & (other_ui == 1) & valid_kiq052
        n_isolated_other = int(isolated_other_mask.sum())
        sens_mask = (has_sui_uui | (other_ui == 1)) & valid_kiq052
    else:
        n_isolated_other = 0
        sens_mask = primary_mask

    flow = {
        "cohort": cohort,
        "cycle": label,
        "n_total_nhanes": n_total,
        "n_adult_ge20_mec": n_adult_mec,
        "n_excl_pregnant": n_adult_mec - n_nonpreg,
        "n_nonpreg_adult_mec": n_nonpreg,
        "n_sui_or_uui": n_sui_uui,
        "n_excl_missing_kiq052": n_sui_uui - n_primary,
        "n_final_primary": n_primary,
        "n_isolated_kiq046_valid_kiq052": n_isolated_other,
    }

    def build_clean_table(sub: pd.DataFrame) -> pd.DataFrame:
        out = pd.DataFrame(index=sub.index)
        out["SEQN"] = sub["SEQN"].astype("int64")
        out["cohort"] = cohort
        out["cycle"] = label
        out["SDMVSTRA"] = sub["SDMVSTRA"].astype("float64")
        out["SDMVPSU"] = sub["SDMVPSU"].astype("float64")

        # Weights
        if cohort == "Dev_2007_2016":
            out["wt_mec"] = sub["WTMEC2YR"] / 5.0
            out["wt_phleb_2021"] = np.nan
        elif cohort == "Val1_2017_2020":
            out["wt_mec"] = sub["WTMECPRP"]
            out["wt_phleb_2021"] = np.nan
        else:
            out["wt_mec"] = sub["WTMEC2YR"]
            out["wt_phleb_2021"] = sub["WTPH2YR_BIOPRO"]

        # Outcome (KIQ052)
        k52 = clean_codes(sub["KIQ052"], (7, 9))
        out["kiq052_raw"] = k52.astype("Int64")
        out["y_any_limit"] = (k52 >= 2).astype("int64")
        out["y_mod_sev_limit"] = (k52 >= 3).astype("int64")

        # ---- Tier 1A: Urologic symptoms (strictly excluding KIQ050!) ----
        s_sui = map_yes_no(sub["KIQ042"])
        s_uui = map_yes_no(sub["KIQ044"])
        out["ui_sui"] = s_sui
        out["ui_uui"] = s_uui
        # 1=SUI only, 2=UUI only, 3=MUI (both), 4=Other only (sensitivity only)
        subtype = pd.Series(np.nan, index=sub.index, dtype="float64")
        subtype[(s_sui == 1) & (s_uui != 1)] = 1.0
        subtype[(s_sui != 1) & (s_uui == 1)] = 2.0
        subtype[(s_sui == 1) & (s_uui == 1)] = 3.0
        subtype[(s_sui != 1) & (s_uui != 1)] = 4.0
        out["ui_subtype"] = subtype

        k005 = clean_codes(sub["KIQ005"], (7, 9))
        k010 = clean_codes(sub["KIQ010"], (7, 9))
        out["ui_freq"] = k005  # 1..5
        # If KIQ005==1 (Never), KIQ010 is legitimately skipped -> code amount as 0
        amt = k010.copy()
        amt[(k005 == 1) & amt.isna()] = 0.0
        out["ui_amount"] = amt  # 0..3

        # Sandvik Severity Index: (KIQ005 - 1) * KIQ010 -> range 0..12
        freq_0_4 = k005 - 1.0
        ssi = pd.Series(np.nan, index=sub.index, dtype="float64")
        ssi[freq_0_4 == 0] = 0.0
        valid_ssi = (freq_0_4 > 0) & k010.isin([1, 2, 3])
        ssi[valid_ssi] = freq_0_4[valid_ssi] * k010[valid_ssi]
        out["sandvik_ssi"] = ssi

        noc_col = "KIQ481" if label == "2021-2023" else "KIQ480"
        out["nocturia_n"] = clean_codes(sub[noc_col], (7, 9))  # 0..5 (5 = 5+)
        out["ckd_self"] = map_yes_no(sub["KIQ022"])

        # ---- Tier 1B: Demographics & SES ----
        out["age"] = pd.to_numeric(sub["RIDAGEYR"], errors="coerce")
        out["sex_female"] = (sub["RIAGENDR"] == 2).astype("float64")
        out["race_eth"] = pd.to_numeric(sub["RIDRETH1"], errors="coerce")  # 1..5

        edu = clean_codes(sub["DMDEDUC2"], (7, 9))
        out["education"] = edu.map({1: 0.0, 2: 0.0, 3: 1.0, 4: 2.0, 5: 2.0})  # 0:<HS, 1:HS, 2:>HS

        if "DMDMARTL" in sub.columns:
            mar = clean_codes(sub["DMDMARTL"], (77, 99))
            # 1/6 Married/Partner -> 1; 2/3/4 Widowed/Divorced/Separated -> 2; 5 Never married -> 3
            out["marital"] = mar.map({1: 1.0, 6: 1.0, 2: 2.0, 3: 2.0, 4: 2.0, 5: 3.0})
        else:
            mar = clean_codes(sub["DMDMARTZ"], (77, 99))
            # 1 Married/Partner, 2 Widowed/Divorced/Separated, 3 Never married
            out["marital"] = mar.where(mar.isin([1, 2, 3]), np.nan)

        out["pir"] = pd.to_numeric(sub["INDFMPIR"], errors="coerce")

        # ---- Tier 1C: Anthropometrics & Lifestyle ----
        bmi = pd.to_numeric(sub["BMXBMI"], errors="coerce")
        out["bmi"] = bmi.where((bmi >= 12) & (bmi <= 90), np.nan)
        waist = pd.to_numeric(sub["BMXWAIST"], errors="coerce")
        out["waist_cm"] = waist.where((waist >= 40) & (waist <= 220), np.nan)

        smq020 = clean_codes(sub["SMQ020"], (7, 9))
        smq040 = clean_codes(sub["SMQ040"], (7, 9))
        smk = pd.Series(np.nan, index=sub.index, dtype="float64")
        smk[smq020 == 2] = 0.0  # Never
        smk[(smq020 == 1) & (smq040 == 3)] = 1.0  # Former
        smk[(smq020 == 1) & smq040.isin([1, 2])] = 2.0  # Current
        out["smoking_status"] = smk

        out["alcohol_use"] = harmonize_alcohol(sub, label, out["sex_female"])

        sed = clean_codes(sub["PAD680"], (7777, 9999))
        out["sedentary_min"] = sed.where((sed >= 0) & (sed <= 1200), np.nan)

        out["leisure_mvpa_min_wk"] = compute_leisure_mvpa(sub, label)
        out["mvpa_active"] = np.where(
            out["leisure_mvpa_min_wk"].notna(),
            (out["leisure_mvpa_min_wk"] >= 150.0).astype("float64"),
            np.nan,
        )

        slp_col = "SLD012" if "SLD012" in sub.columns else "SLD010H"
        slp = clean_codes(sub[slp_col], (77, 99))
        out["sleep_hours"] = slp.where((slp >= 2) & (slp <= 16), np.nan)

        # ---- Tier 1D: Mental & General Health ----
        dpq_cols = [f"DPQ0{i}0" for i in range(1, 10)]
        dpq_df = pd.DataFrame({c: clean_codes(sub[c], (7, 9)) for c in dpq_cols}, index=sub.index)
        valid_cnt = dpq_df.notna().sum(axis=1)
        phq9 = pd.Series(np.nan, index=sub.index, dtype="float64")
        phq9[valid_cnt == 9] = dpq_df.loc[valid_cnt == 9].sum(axis=1)
        # Standard PHQ-9 prorating if exactly 1 item missing
        m_8 = valid_cnt == 8
        phq9[m_8] = np.round(dpq_df.loc[m_8].mean(axis=1) * 9.0, 2)
        out["phq9_score"] = phq9

        out["gen_health"] = clean_codes(sub["HUQ010"], (7, 9))  # 1=Excellent .. 5=Poor
        out["mental_health_visit"] = map_yes_no(sub["HUQ090"])

        # ---- Tier 1E: Comorbidities & Polypharmacy ----
        out["hx_hypertension"] = map_yes_no(sub["BPQ020"])
        out["hx_hyperchol"] = map_yes_no(sub["BPQ080"])

        diq010 = clean_codes(sub["DIQ010"], (7, 9))
        hx_dm = pd.Series(np.nan, index=sub.index, dtype="float64")
        hx_dm[diq010 == 1] = 1.0
        hx_dm[diq010.isin([2, 3])] = 0.0
        out["hx_diabetes"] = hx_dm

        out["hx_arthritis"] = map_yes_no(sub["MCQ160A"])
        out["hx_asthma"] = map_yes_no(sub["MCQ010"])

        if "MCQ160P" in sub.columns:
            out["hx_copd"] = map_yes_no(sub["MCQ160P"])
        else:
            copd_cols = [c for c in ["MCQ160G", "MCQ160K", "MCQ160O"] if c in sub.columns]
            copd_df = pd.DataFrame({c: map_yes_no(sub[c]) for c in copd_cols}, index=sub.index)
            copd = pd.Series(np.nan, index=sub.index, dtype="float64")
            copd[(copd_df == 1).any(axis=1)] = 1.0
            copd[(copd_df == 0).all(axis=1)] = 0.0
            out["hx_copd"] = copd

        cvd_df = pd.DataFrame(
            {c: map_yes_no(sub[c]) for c in ["MCQ160B", "MCQ160C", "MCQ160D", "MCQ160E"]},
            index=sub.index,
        )
        cvd = pd.Series(np.nan, index=sub.index, dtype="float64")
        cvd[(cvd_df == 1).any(axis=1)] = 1.0
        cvd[(cvd_df == 0).all(axis=1)] = 0.0
        out["hx_cvd"] = cvd

        out["hx_stroke"] = map_yes_no(sub["MCQ160F"])
        out["hx_thyroid"] = map_yes_no(sub["MCQ160M"])
        out["hx_liver"] = map_yes_no(sub["MCQ160L"])
        out["hx_cancer"] = map_yes_no(sub["MCQ220"])

        comorb_cols = [
            "hx_hypertension", "hx_hyperchol", "hx_diabetes", "hx_arthritis",
            "hx_asthma", "hx_copd", "hx_cvd", "hx_stroke",
            "hx_thyroid", "hx_liver", "hx_cancer",
        ]
        # Sum comorbidities when at least 9 of 11 are non-missing
        out["comorbidity_count"] = np.where(
            out[comorb_cols].notna().sum(axis=1) >= 9,
            out[comorb_cols].fillna(0).sum(axis=1),
            np.nan,
        )

        # Prescription medication count harmonized to 0, 1, 2, 3, 4, 5 (>=5)
        rx_cat = pd.Series(np.nan, index=sub.index, dtype="float64")
        if label != "2021-2023":
            rxduse = clean_codes(sub["RXDUSE"], (7, 9))
            rxdcnt = pd.to_numeric(sub["RXDCOUNT"], errors="coerce")
            rx_cat[rxduse == 2] = 0.0
            m_rx = (rxduse == 1) & rxdcnt.notna() & (rxdcnt >= 1)
            rx_cat[m_rx] = np.minimum(rxdcnt[m_rx], 5.0)
        else:
            rx033 = clean_codes(sub["RXQ033"], (7, 9))
            rx050 = clean_codes(sub["RXQ050"], (7, 9))
            rx_cat[rx033 == 2] = 0.0
            m_rx = (rx033 == 1) & rx050.isin([1, 2, 3, 4, 5])
            rx_cat[m_rx] = rx050[m_rx]
        out["rx_count_cat"] = rx_cat
        out["polypharmacy"] = np.where(rx_cat.notna(), (rx_cat >= 5.0).astype("float64"), np.nan)

        # ---- Tier 2: Routine Labs ----
        scr = pd.to_numeric(sub["LBXSCR"], errors="coerce")
        out["egfr"] = compute_egfr_ckdepi_2021(scr, out["age"], out["sex_female"])

        if "URDACT" in sub.columns:
            uacr = pd.to_numeric(sub["URDACT"], errors="coerce")
        else:
            uma = pd.to_numeric(sub["URXUMA"], errors="coerce")
            ucr = pd.to_numeric(sub["URXUCR"], errors="coerce")
            uacr = np.where((uma >= 0) & (ucr > 0), np.round(uma / ucr * 100.0, 2), np.nan)
        out["uacr"] = pd.Series(uacr, index=sub.index, dtype="float64")

        out["hba1c"] = pd.to_numeric(sub["LBXGH"], errors="coerce")
        out["hemoglobin"] = pd.to_numeric(sub["LBXHGB"], errors="coerce")
        out["albumin"] = pd.to_numeric(sub["LBXSAL"], errors="coerce")
        out["uric_acid"] = pd.to_numeric(sub["LBXSUA"], errors="coerce")

        neut = pd.to_numeric(sub["LBDNENO"], errors="coerce")
        lymph = pd.to_numeric(sub["LBDLYMNO"], errors="coerce")
        plt = pd.to_numeric(sub["LBXPLTSI"], errors="coerce")
        out["nlr"] = np.where((neut >= 0) & (lymph > 0), np.round(neut / lymph, 3), np.nan)
        out["sii"] = np.where((plt > 0) & (neut >= 0) & (lymph > 0), np.round(plt * neut / lymph, 2), np.nan)

        return out

    primary_df = build_clean_table(df_nonpreg.loc[primary_mask])
    sens_df = build_clean_table(df_nonpreg.loc[sens_mask])
    return primary_df, sens_df, flow


def weighted_rate(y: pd.Series, w: pd.Series) -> float:
    m = y.notna() & w.notna() & (w > 0)
    if not m.any():
        return np.nan
    return float(np.average(y[m], weights=w[m]))


def build_variable_guide() -> pd.DataFrame:
    rows = [
        ("SEQN", "ID", "NHANES 受访者唯一编号（1 行 = 1 位患者）"),
        ("cohort", "Cohort", "Dev_2007_2016 / Val1_2017_2020 / Val2_2021_2023"),
        ("cycle", "Cohort", "具体调查周期（2007-2008 至 2021-2023）"),
        ("SDMVSTRA / SDMVPSU / wt_mec", "Survey", "复杂抽样分层、PSU 与 MEC 权重（Dev 为 WTMEC2YR/5；Val1 为 WTMECPRP；Val2 为 WTMEC2YR）"),
        ("wt_phleb_2021", "Survey", "2021-2023 静脉采血检验专用权重 WTPH2YR（其余周期为 NaN）"),
        ("kiq052_raw", "Outcome", "KIQ052 原始分级：1=完全不影响, 2=仅有一点, 3=有一定影响, 4=影响很大, 5=影响极大"),
        ("y_any_limit", "Outcome", "二分类结局 A：KIQ052 >= 2（任何日常活动受限 = 1 vs 完全不影响 = 0）"),
        ("y_mod_sev_limit", "Outcome", "二分类结局 B：KIQ052 >= 3（中重度日常活动受限 = 1 vs 无/仅一点 = 0）"),
        ("ui_sui / ui_uui", "Tier1_Urology", "压力性漏尿(KIQ042) / 急迫性漏尿(KIQ044)：1=Yes, 0=No"),
        ("ui_subtype", "Tier1_Urology", "尿失禁亚型：1=纯SUI, 2=纯UUI, 3=混合性MUI"),
        ("ui_freq", "Tier1_Urology", "漏尿频率(KIQ005)：1=Never, 2=<1/月, 3=数次/月, 4=数次/周, 5=每日/每夜"),
        ("ui_amount", "Tier1_Urology", "每次漏尿量(KIQ010)：0=无(Never), 1=滴状, 2=少量溅出, 3=更多"),
        ("sandvik_ssi", "Tier1_Urology", "Sandvik 严重度指数 = (ui_freq - 1) * ui_amount（范围 0-12）"),
        ("nocturia_n", "Tier1_Urology", "夜尿次数（KIQ480 / KIQ481 已对齐，范围 0-5，5 表示 >=5 次/夜）"),
        ("ckd_self", "Tier1_Urology", "自报肾功能不全史(KIQ022)：1=Yes, 0=No"),
        ("age", "Tier1_Demo", "年龄（岁，>=20，80 岁及以上顶编码为 80）"),
        ("sex_female", "Tier1_Demo", "性别：1=女性, 0=男性"),
        ("race_eth", "Tier1_Demo", "种族/民族(RIDRETH1)：1=墨西哥裔, 2=其他西裔, 3=非西裔白人, 4=非西裔黑人, 5=其他/多种族"),
        ("education", "Tier1_Demo", "教育程度：0=低于高中, 1=高中/GED, 2=大专及以上"),
        ("marital", "Tier1_Demo", "婚姻状况（DMDMARTL 与 DMDMARTZ 已对齐）：1=已婚/同居, 2=丧偶/离异/分居, 3=未婚"),
        ("pir", "Tier1_Demo", "家庭贫困收入比（0-5）"),
        ("bmi / waist_cm", "Tier1_Exam", "体质指数(kg/m^2) / 腰围(cm)"),
        ("smoking_status", "Tier1_Lifestyle", "吸烟状态：0=从不吸烟, 1=既往吸烟, 2=当前吸烟"),
        ("alcohol_use", "Tier1_Lifestyle", "饮酒模式（ALQ101/120 与 ALQ111/121 已对齐）：0=近1年不饮酒, 1=轻中度饮酒, 2=重度饮酒"),
        ("sedentary_min", "Tier1_Lifestyle", "每日静坐时长（PAD680，分钟/天）"),
        ("leisure_mvpa_min_wk / mvpa_active", "Tier1_Lifestyle", "每周休闲等效 MVPA 分钟数（PAQ650-675 与 PAD790-820 已对齐）及是否达到 >=150 分钟/周"),
        ("sleep_hours", "Tier1_Lifestyle", "工作日睡眠时长（SLD010H 与 SLD012 已对齐，小时/夜）"),
        ("phq9_score", "Tier1_Mental", "PHQ-9 抑郁总分（0-27）"),
        ("gen_health", "Tier1_Mental", "自评总体健康(HUQ010)：1=极好, 2=很好, 3=好, 4=一般, 5=差"),
        ("mental_health_visit", "Tier1_Mental", "过去 12 个月心理健康专业就诊史(HUQ090)：1=Yes, 0=No"),
        ("hx_* (11 items) / comorbidity_count", "Tier1_Comorb", "11 项医生诊断慢病史（COPD 已合并 MCQ160G/K/O 与 MCQ160P）及共病总数"),
        ("rx_count_cat / polypharmacy", "Tier1_Comorb", "过去 30 天处方药数量分级（RXDCOUNT 与 RXQ033/050 已对齐为 0-5，5=5种及以上）及多重用药(>=5)"),
        ("egfr / uacr / hba1c / hemoglobin / albumin / uric_acid / nlr / sii", "Tier2_Lab", "常规血尿检验与炎症指标（eGFR 用 2021 CKD-EPI 无种族公式；uACR 在 2007-2008 由 URXUMA/URXUCR*100 计算）"),
    ]
    return pd.DataFrame(rows, columns=["variable", "group", "description"])


def main() -> None:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)

    primary_parts: List[pd.DataFrame] = []
    sens_parts_07_20: List[pd.DataFrame] = []
    flow_rows: List[Dict[str, int]] = []

    for cyc in CYCLES:
        p_df, s_df, flow = process_cycle(cyc)
        primary_parts.append(p_df)
        if cyc["cohort"] in ("Dev_2007_2016", "Val1_2017_2020"):
            sens_parts_07_20.append(s_df)
        flow_rows.append(flow)
        print(f"Processed {cyc['label']} ({cyc['cohort']}): n_final_primary = {len(p_df)}")

    all_df = pd.concat(primary_parts, ignore_index=True)
    assert all_df["SEQN"].is_unique, "CRITICAL: Duplicate SEQN detected across cycles!"

    sens_07_20_df = pd.concat(sens_parts_07_20, ignore_index=True)
    assert sens_07_20_df["SEQN"].is_unique, "CRITICAL: Duplicate SEQN in sensitivity cohort!"

    # ---- 1. Export Patient-Level Excel ----
    xlsx_path = OUT_ROOT / "nhanes_ui_cohort_2007_2023.xlsx"
    sens_xlsx_path = OUT_ROOT / "nhanes_ui_sens_incl_kiq046_2007_2020.xlsx"

    var_guide = build_variable_guide()
    with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
        all_df.to_excel(writer, sheet_name="All_UI_Patients", index=False)
        for cname in ["Dev_2007_2016", "Val1_2017_2020", "Val2_2021_2023"]:
            all_df[all_df["cohort"] == cname].to_excel(writer, sheet_name=cname, index=False)
        var_guide.to_excel(writer, sheet_name="Variable_Guide", index=False)

    with pd.ExcelWriter(sens_xlsx_path, engine="openpyxl") as writer:
        sens_07_20_df.to_excel(writer, sheet_name="Sens_Incl_KIQ046_2007_2020", index=False)

    # ---- 2. Build Audit Report Tables ----
    # 2A. Flowchart counts (by cycle + cohort subtotals + grand total)
    flow_df = pd.DataFrame(flow_rows)
    num_flow_cols = [c for c in flow_df.columns if c.startswith("n_")]
    cohort_sub = flow_df.groupby("cohort", sort=False)[num_flow_cols].sum().reset_index()
    cohort_sub.insert(1, "cycle", "SUBTOTAL")
    grand = pd.DataFrame([{"cohort": "ALL_2007_2023", "cycle": "TOTAL", **flow_df[num_flow_cols].sum().to_dict()}])
    flow_full = pd.concat([flow_df, cohort_sub, grand], ignore_index=True)

    # 2B. Outcome distribution & event rates (unweighted + weighted)
    outcome_rows = []
    for group_type, group_col in [("Cohort", "cohort"), ("Cycle", "cycle")]:
        for gval, sub in all_df.groupby(group_col, sort=False):
            n = len(sub)
            vc = sub["kiq052_raw"].value_counts().to_dict()
            outcome_rows.append(
                {
                    "level": group_type,
                    "group": gval,
                    "n_patients": n,
                    "k1_not_at_all_n": int(vc.get(1, 0)),
                    "k1_pct": round(vc.get(1, 0) / n * 100, 2),
                    "k2_only_little_n": int(vc.get(2, 0)),
                    "k2_pct": round(vc.get(2, 0) / n * 100, 2),
                    "k3_somewhat_n": int(vc.get(3, 0)),
                    "k3_pct": round(vc.get(3, 0) / n * 100, 2),
                    "k4_very_much_n": int(vc.get(4, 0)),
                    "k4_pct": round(vc.get(4, 0) / n * 100, 2),
                    "k5_greatly_n": int(vc.get(5, 0)),
                    "k5_pct": round(vc.get(5, 0) / n * 100, 2),
                    "any_ge2_n": int(sub["y_any_limit"].sum()),
                    "any_ge2_unweighted_pct": round(sub["y_any_limit"].mean() * 100, 2),
                    "any_ge2_weighted_pct": round(weighted_rate(sub["y_any_limit"], sub["wt_mec"]) * 100, 2),
                    "modsev_ge3_n": int(sub["y_mod_sev_limit"].sum()),
                    "modsev_ge3_unweighted_pct": round(sub["y_mod_sev_limit"].mean() * 100, 2),
                    "modsev_ge3_weighted_pct": round(weighted_rate(sub["y_mod_sev_limit"], sub["wt_mec"]) * 100, 2),
                }
            )
    outcome_df = pd.DataFrame(outcome_rows)

    # 2C. Missingness audit across cohorts
    feature_cols = [
        c for c in all_df.columns
        if c not in {"SEQN", "cohort", "cycle", "SDMVSTRA", "SDMVPSU", "wt_mec", "wt_phleb_2021", "kiq052_raw", "y_any_limit", "y_mod_sev_limit"}
    ]
    miss_rows = []
    for col in feature_cols:
        row = {"feature": col}
        max_pct = 0.0
        for cname in ["Dev_2007_2016", "Val1_2017_2020", "Val2_2021_2023"]:
            sub = all_df[all_df["cohort"] == cname]
            m_n = int(sub[col].isna().sum())
            m_pct = round(m_n / len(sub) * 100, 2)
            row[f"{cname}_miss_n"] = m_n
            row[f"{cname}_miss_pct"] = m_pct
            max_pct = max(max_pct, m_pct)
        row["overall_miss_pct"] = round(all_df[col].isna().mean() * 100, 2)
        row["flag_gt_25pct"] = "YES (>25%)" if max_pct > 25.0 else "OK"
        miss_rows.append(row)
    miss_df = pd.DataFrame(miss_rows).sort_values("overall_miss_pct", ascending=False)

    # 2D. Cross-cycle harmonization drift audit (check aligned variables across all 7 cycles)
    drift_vars = [
        ("age", "mean"),
        ("sex_female", "pct_1"),
        ("marital_married", "custom"),
        ("sandvik_ssi", "mean"),
        ("nocturia_n", "mean"),
        ("bmi", "mean"),
        ("alcohol_nondrinker", "custom"),
        ("alcohol_heavy", "custom"),
        ("sedentary_min", "mean"),
        ("mvpa_active", "pct_1"),
        ("sleep_hours", "mean"),
        ("phq9_score", "mean"),
        ("gen_health_fair_poor", "custom"),
        ("hx_copd", "pct_1"),
        ("rx_count_cat", "mean"),
        ("polypharmacy", "pct_1"),
        ("egfr", "mean"),
        ("uacr", "median"),
        ("y_any_limit", "pct_1"),
        ("y_mod_sev_limit", "pct_1"),
    ]
    drift_rows = []
    for vname, stat in drift_vars:
        row = {"variable": vname, "stat": stat}
        for cyc in CYCLES:
            sub = all_df[all_df["cycle"] == cyc["label"]]
            if vname == "marital_married":
                val = (sub["marital"] == 1).mean() * 100
            elif vname == "alcohol_nondrinker":
                s = sub["alcohol_use"].dropna()
                val = (s == 0).mean() * 100 if len(s) else np.nan
            elif vname == "alcohol_heavy":
                s = sub["alcohol_use"].dropna()
                val = (s == 2).mean() * 100 if len(s) else np.nan
            elif vname == "gen_health_fair_poor":
                s = sub["gen_health"].dropna()
                val = s.isin([4, 5]).mean() * 100 if len(s) else np.nan
            elif stat == "mean":
                val = sub[vname].mean()
            elif stat == "median":
                val = sub[vname].median()
            elif stat == "pct_1":
                val = sub[vname].mean() * 100
            else:
                val = np.nan
            row[cyc["label"]] = round(float(val), 2) if pd.notna(val) else np.nan
        drift_rows.append(row)
    drift_df = pd.DataFrame(drift_rows)

    audit_xlsx_path = OUT_ROOT / "cohort_audit_report.xlsx"
    with pd.ExcelWriter(audit_xlsx_path, engine="openpyxl") as writer:
        flow_full.to_excel(writer, sheet_name="Flowchart_Counts", index=False)
        outcome_df.to_excel(writer, sheet_name="KIQ052_Outcome_Rates", index=False)
        miss_df.to_excel(writer, sheet_name="Missingness_Audit", index=False)
        drift_df.to_excel(writer, sheet_name="Cycle_Drift_Audit", index=False)

    # Print clear console summary
    print("\n=== 1. COHORT FLOWCHART SUBTOTALS ===")
    print(flow_full[flow_full["cycle"].isin(["SUBTOTAL", "TOTAL"])].to_string(index=False))

    print("\n=== 2. KIQ052 OUTCOME RATES BY COHORT ===")
    cols_show = [
        "group", "n_patients",
        "any_ge2_n", "any_ge2_unweighted_pct", "any_ge2_weighted_pct",
        "modsev_ge3_n", "modsev_ge3_unweighted_pct", "modsev_ge3_weighted_pct",
    ]
    print(outcome_df[outcome_df["level"] == "Cohort"][cols_show].to_string(index=False))

    print("\n=== 3. TOP 15 FEATURES BY MISSINGNESS (%) ===")
    print(miss_df.head(15).to_string(index=False))

    print("\n=== 4. CROSS-CYCLE HARMONIZATION DRIFT AUDIT ===")
    print(drift_df.to_string(index=False))

    print(f"\nSaved patient-level workbook : {xlsx_path} ({len(all_df)} patients x {all_df.shape[1]} columns)")
    print(f"Saved audit report workbook  : {audit_xlsx_path}")


if __name__ == "__main__":
    main()
