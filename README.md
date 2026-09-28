<div align="center">

# 🚧 UK Road Accident Severity Prediction

**Introduction to Data Science: Semester 3 Project**

![Python](https://img.shields.io/badge/Python-3.x-blue)
![Rows](https://img.shields.io/badge/Working%20Sample-20%2C000%20rows-informational)
![Models](https://img.shields.io/badge/Models-Decision%20Tree%20%7C%20Random%20Forest-green)
![Status](https://img.shields.io/badge/Status-In%20Progress-orange)

| Team Member | Roll No. |
|---|---|
| Naresh Kumar | 25K-2501 |
| Syed Zaid Khalid | 25K-2522 |

</div>

---

## 📑 Table of Contents

- [Problem Statement](#-problem-statement)
- [Project at a Glance](#-project-at-a-glance)
- [Dataset](#-dataset)
- [Workflow](#-workflow)
- [Modules (click to expand)](#-modules-click-to-expand)
- [Results](#-results)
- [Limitations](#-limitations)
- [How to Run](#-how-to-run)
- [Progress Tracker](#-progress-tracker)

---

## 🎯 Problem Statement

> Among reported injury accidents in Great Britain, which road, light, weather, and time conditions are **associated with** a higher chance that an accident is severe (fatal or serious)?

This project finds **associations only**. A condition that appears more often in severe accidents is not proven to make them severe.

---

## 🔎 Project at a Glance

| Item | Detail |
|---|---|
| Original data | STATS19, Great Britain, 1,469,995 rows |
| Working file | `UK_Accident_sample_20000.csv` (20,000 rows) |
| Target | `severe` (1 = fatal or serious, 0 = slight) |
| Task | Binary classification |
| Model 1 | `DecisionTreeClassifier` |
| Model 2 | `RandomForestClassifier` |
| Split | 80% train (16,000 rows) / 20% test (4,000 rows) |
| Split settings | `stratify=y`, `random_state=42` |
| Metrics | Precision, recall, F1 score, confusion matrix |
| Libraries | pandas, numpy, matplotlib, seaborn, scikit-learn |

---

## 📦 Dataset

- Cleaning and feature engineering are **already done**. This file is the starting point.
- The sample is **balanced 50% severe / 50% slight on purpose**.
- The **real-world severe rate is 14.8%** (from the full 1.47M rows).

> ⚠️ **Read every chart with this in mind:** severe rates shown in this project come from a balanced sample. They are **not** real-world rates. Read them as "which conditions sit above or below the 50% baseline," not "how likely is a real accident to be severe."

<details>
<summary><b>📋 Column dictionary (click to expand)</b></summary>

<br>

| Group | Columns |
|---|---|
| Road | `1st_Road_Class`, `Road_Type`, `Speed_limit`, `Junction_Control`, `Urban_or_Rural_Area`, `at_junction` |
| Pedestrian crossings | `Pedestrian_Crossing-Human_Control`, `Pedestrian_Crossing-Physical_Facilities` |
| Light and weather | `Light_Conditions`, `Weather_Conditions`, `Road_Surface_Conditions`, `is_dark`, `has_hazard`, `has_special_condition` |
| Time | `Year`, `month`, `Day_of_Week`, `hour`, `is_weekend`, `is_night`, `rush_hour` |
| Other | `Number_of_Vehicles` |
| Target | `severe` |

Total: 23 columns (22 features + 1 target).

</details>

---

## 🔄 Workflow

```mermaid
flowchart LR
    A[1. Load Data] --> B[2. EDA]
    B --> C[3. Data Preparation]
    C --> D[4. Modeling]
    D --> E[5. Evaluation]
    E --> F[6. Conclusion]
```

---

## 🧩 Modules (click to expand)

<details>
<summary><b>Module 1: Load Data</b></summary>

<br>

- Load `UK_Accident_sample_20000.csv`.
- Confirm shape: 20,000 rows and 23 columns.
- Confirm the `severe` balance is 50/50.

</details>

<details>
<summary><b>Module 2: Exploratory Data Analysis</b></summary>

<br>

- Summary statistics for key columns.
- At least 5 charts, each with a written interpretation.
- Severe rate broken down by: `Speed_limit`, `hour`, `is_dark`, `Road_Type`, `Weather_Conditions`.
- Every chart that could be misread carries a note: the sample is 50/50 by design, not the real 14.8%.

</details>

<details>
<summary><b>Module 3: Data Preparation</b></summary>

<br>

- Train/test split **before** encoding: 80/20, `stratify=y`, `random_state=42`.
- One-hot encode the categorical columns using `X_train`.
- Reindex `X_test` to match `X_train` columns exactly (`fill_value=0`).
- Print shapes at each step to confirm nothing broke.

</details>

<details>
<summary><b>Module 4: Modeling</b></summary>

<br>

- Fit `DecisionTreeClassifier` on `X_train`, `y_train`.
- Fit `RandomForestClassifier` on `X_train`, `y_train`.
- **No `class_weight`** is used, because the sample is already balanced by sampling.
- Predict on `X_test` with both models.

</details>

<details>
<summary><b>Module 5: Evaluation</b></summary>

<br>

- For each model: precision, recall, F1 score, and confusion matrix. Accuracy is not used alone.
- Side-by-side comparison of the two models, with a plain-language explanation of why they differ.
- **Sensitivity check:** rerun both models after removing rows where `Weather_Conditions` or `Road_Type` is "Unknown." Compare whether the results change meaningfully.

</details>

<details>
<summary><b>Module 6: Conclusion</b></summary>

<br>

- Tie the findings back to the problem statement.
- State the limitations (listed below).

</details>

---

## 📊 Results

> **Status: empty until the code is run.** Numbers go here only after they come from real output.

<details>
<summary><b>EDA findings</b></summary>

<br>

To be added after Module 2.

</details>

<details>
<summary><b>Model comparison (test set, 4,000 rows)</b></summary>

<br>

| Metric | Decision Tree | Random Forest |
|---|---|---|
| Precision | TBD | TBD |
| Recall | TBD | TBD |
| F1 score | TBD | TBD |

Confusion matrices: TBD

</details>

<details>
<summary><b>Sensitivity check (Unknown rows removed)</b></summary>

<br>

| Metric | Decision Tree | Random Forest |
|---|---|---|
| Precision | TBD | TBD |
| Recall | TBD | TBD |
| F1 score | TBD | TBD |

Did the results change meaningfully? TBD

</details>

<details>
<summary><b>Conclusion</b></summary>

<br>

To be written after Module 5. It will answer the problem statement directly.

</details>

---

## ⚠️ Limitations

<details open>
<summary><b>Six known limitations (click to collapse)</b></summary>

<br>

| # | Limitation | Why it matters |
|---|---|---|
| 1 | `Accident_Index` was corrupted by Excel rounding | Remaining duplicate accidents cannot be fully ruled out |
| 2 | 2008 is missing from the data | Any year-based pattern has a gap |
| 3 | Sample is artificially 50/50, not the real 14.8% | Scores and chart rates do not describe real-world risk |
| 4 | Only reported injury accidents | Minor and damage-only accidents are not included |
| 5 | No driver or vehicle data | Likely matters more than road or weather conditions |
| 6 | `Speed_limit` is the posted limit, not actual speed | Real travel speed is unknown |

</details>

---

## 🚀 How to Run

1. Put `UK_Accident_sample_20000.csv` in the same folder as the notebook.
2. Install the libraries:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn
```

3. Open the notebook and run the cells from top to bottom.

---

## ✅ Progress Tracker

- [ ] Module 1: Load Data
- [ ] Module 2: Exploratory Data Analysis
- [ ] Module 3: Data Preparation
- [ ] Module 4: Modeling
- [ ] Module 5: Evaluation
- [ ] Module 6: Conclusion

---

<div align="center">

**Naresh Kumar (25K-2501) · Syed Zaid Khalid (25K-2522)**

Introduction to Data Science · Semester 3

</div>
