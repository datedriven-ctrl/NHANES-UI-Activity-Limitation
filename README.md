<h1 align="center">Predicting Activity Limitations in Adults With Urinary Incontinence Using Noninvasive Interpretable Machine Learning Across Interview and Self-Administered Settings: Model Development and Temporal Validation Study</h1>

<div align="center">

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![Data](https://img.shields.io/badge/data-NHANES%202007--2023-orange)
![Task](https://img.shields.io/badge/task-risk%20prediction-lightgrey)

</div>

---

## Table of Contents

- [Overview](#overview)
- [Data Source](#data-source)
- [Repository Structure](#repository-structure)
- [Reproducing the Analyses](#reproducing-the-analyses)
- [Clinical Use Notice](#clinical-use-notice)
- [License](#license)
- [Citation](#citation)

---

## Overview

This repository contains the analysis code for developing and temporally validating interpretable machine-learning models that predict **activity limitation due to urinary incontinence (NHANES item `KIQ052`)** among US adults who report urinary leakage.

Models were developed on NHANES 2007-2016 cycles and externally validated on two temporal cohorts (2017-March 2020 and August 2021-August 2023). Multiple algorithms (logistic regression, elastic net, XGBoost, LightGBM, CatBoost, etc.) were compared, and SHAP was used for global and patient-level interpretation and for building parsimonious models. Subgroup, sensitivity and recalibration analyses are also included.

| Cohort | NHANES cycles | Role |
| --- | --- | --- |
| Development | 2007-2008 to 2015-2016 | Training, 10-fold cross-validation, feature selection |
| Temporal validation 1 | 2017-March 2020 | Pre-pandemic external validation |
| Temporal validation 2 | August 2021-August 2023 | Post-pandemic external validation |

---

## Data Source

All data are publicly available from the [CDC NHANES website](https://wwwn.cdc.gov/nchs/nhanes/). Raw data are **not redistributed** here; script `01` downloads the required `.xpt` files and script `02` builds the analytic cohort.

---

## Repository Structure

```text
.
|-- README.md
|-- LICENSE
|-- requirements.txt
`-- code/
    `-- scripts/
        |-- 01_download_nhanes_raw.py                 # Download NHANES raw XPT files
        |-- 02_clean_harmonize_merge.py               # Cleaning, harmonization, cohort construction
        |-- 03_table1_and_feature_audit.py            # Table 1 and feature screening
        |-- 04_model_training_and_validation.py       # Model training and temporal validation
        |-- 05_shap_interpretability_and_topk.py      # SHAP analysis and parsimonious models
        `-- 06_subgroups_sensitivity_recalibration.py # Subgroup, sensitivity, recalibration
```

Intermediate data and results are written to `code/dataset/` and `code/results/` (git-ignored).

---

## Reproducing the Analyses

### Requirements

Python 3.10 or later. Install dependencies:

```bash
python -m pip install -r requirements.txt
```

### Run the pipeline

Run the scripts in order from the repository root:

```bash
python code/scripts/01_download_nhanes_raw.py
python code/scripts/02_clean_harmonize_merge.py
python code/scripts/03_table1_and_feature_audit.py
python code/scripts/04_model_training_and_validation.py
python code/scripts/05_shap_interpretability_and_topk.py
python code/scripts/06_subgroups_sensitivity_recalibration.py
```

---

## Clinical Use Notice

This repository is intended for research purposes only. The models have not been prospectively validated and must not be used as a standalone clinical decision tool.

---

## License

This repository is released under the MIT License. See [LICENSE](LICENSE) for details.

---

## Citation

The manuscript is currently under review.
