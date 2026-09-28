<div align="center">

# 🚧 UK Road Accident Severity Prediction

**Introduction to Data Science: Semester 3 Project**

![Python](https://img.shields.io/badge/Python-3.x-blue)
![Rows](https://img.shields.io/badge/Working%20Sample-20%2C000%20rows-informational)
![Models](https://img.shields.io/badge/Models-Decision%20Tree%20%7C%20Random%20Forest-green)
![Status](https://img.shields.io/badge/Status-Completed-brightgreen)

| Team Member | Roll No. |
|---|---|
| Naresh Kumar | 25K-2501 |
| Syed Zaid Khalid | 25K-2522 |

</div>

---

> **📝 Before you submit:** every line marked `🔲 FILL` must be replaced with real output from your notebook. Delete this note and all `🔲 FILL` markers when done.

---

## 📑 Table of Contents

1. [Problem Statement](#1--problem-statement)
2. [Project Summary](#2--project-summary)
3. [Dataset](#3--dataset)
4. [Workflow](#4--workflow)
5. [Exploratory Data Analysis](#5--exploratory-data-analysis)
6. [Data Preparation](#6--data-preparation)
7. [Modeling](#7--modeling)
8. [Evaluation](#8--evaluation)
9. [Sensitivity Check](#9--sensitivity-check)
10. [Conclusion](#10--conclusion)
11. [Limitations](#11--limitations)
12. [How to Run](#12--how-to-run)
13. [Repository Structure](#13--repository-structure)
14. [Team](#14--team)

---

## 1. 🎯 Problem Statement

> Among reported injury accidents in Great Britain, which road, light, weather, and time conditions are **associated with** a higher chance that an accident is severe (fatal or serious)?

This project finds **associations only**. A condition that appears more often in severe accidents is not proven to make them severe.

---

## 2. 🔎 Project Summary

| Item | Detail |
|---|---|
| Original data | STATS19, Great Britain, 1,469,995 rows |
| Working file | `UK_Accident_sample_20000.csv` (20,000 rows, 23 columns) |
| Target | `severe` (1 = fatal or serious, 0 = slight) |
| Task | Binary classification |
| Model 1 | `DecisionTreeClassifier` |
| Model 2 | `RandomForestClassifier` |
| Split | 80% train (16,000 rows) / 20% test (4,000 rows) |
| Split settings | `stratify=y`, `random_state=42` |
| Metrics | Precision, recall, F1 score, confusion matrix |
| Libraries | pandas, numpy, matplotlib, seaborn, scikit-learn |

### Headline result

- 🔲 FILL: one sentence on which model did better, with its F1 score.
- 🔲 FILL: one sentence on the top 2 or 3 conditions associated with severe accidents.

---

## 3. 📦 Dataset

- Cleaning and feature engineering were completed **before** this project started.
- The sample is **balanced 50% severe / 50% slight on purpose**.
- The **real-world severe rate is 14.8%** (from the full 1.47M rows).

> ⚠️ **Read every chart and score with this in mind:** severe rates in this project come from a balanced sample. They are **not** real-world rates. Read them as "which conditions sit above or below the 50% baseline," not "how likely is a real accident to be severe."

**Loaded shape (Module 1 output):** 🔲 FILL: paste the printed shape, e.g. `(20000, 23)`.

**Severe balance (Module 1 output):** 🔲 FILL: paste the printed counts or percentages.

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

## 4. 🔄 Workflow

```mermaid
flowchart LR
    A[1. Load Data] --> B[2. EDA]
    B --> C[3. Data Preparation]
    C --> D[4. Modeling]
    D --> E[5. Evaluation]
    E --> F[6. Conclusion]
```

---

## 5. 📊 Exploratory Data Analysis

Every chart below is from a **50/50 balanced sample**. None of the severe rates are real-world rates.

### 5.1 Summary statistics

🔲 FILL: 2 or 3 sentences on what the summary statistics show (for example the range of `Speed_limit`, `hour`, `Number_of_Vehicles`).

### 5.2 Severe rate breakdowns

| Breakdown | Chart | What it shows |
|---|---|---|
| `Speed_limit` | 🔲 FILL: image path | 🔲 FILL |
| `hour` | 🔲 FILL: image path | 🔲 FILL |
| `is_dark` | 🔲 FILL: image path | 🔲 FILL |
| `Road_Type` | 🔲 FILL: image path | 🔲 FILL |
| `Weather_Conditions` | 🔲 FILL: image path | 🔲 FILL |

### 5.3 Visualizations and interpretations

The assignment needs at least 5 charts, each with a written interpretation.

<details>
<summary><b>Chart 1: 🔲 FILL: title</b></summary>

<br>

![Chart 1](images/chart1.png)

**Interpretation:** 🔲 FILL

**Caution:** the sample is 50/50 by design, not the real 14.8%.

</details>

<details>
<summary><b>Chart 2: 🔲 FILL: title</b></summary>

<br>

![Chart 2](images/chart2.png)

**Interpretation:** 🔲 FILL

**Caution:** the sample is 50/50 by design, not the real 14.8%.

</details>

<details>
<summary><b>Chart 3: 🔲 FILL: title</b></summary>

<br>

![Chart 3](images/chart3.png)

**Interpretation:** 🔲 FILL

**Caution:** the sample is 50/50 by design, not the real 14.8%.

</details>

<details>
<summary><b>Chart 4: 🔲 FILL: title</b></summary>

<br>

![Chart 4](images/chart4.png)

**Interpretation:** 🔲 FILL

**Caution:** the sample is 50/50 by design, not the real 14.8%.

</details>

<details>
<summary><b>Chart 5: 🔲 FILL: title</b></summary>

<br>

![Chart 5](images/chart5.png)

**Interpretation:** 🔲 FILL

**Caution:** the sample is 50/50 by design, not the real 14.8%.

</details>

---

## 6. 🛠️ Data Preparation

| Step | What was done | Shape printed |
|---|---|---|
| 1 | Split features (`X`) and target (`y`) | 🔲 FILL |
| 2 | 80/20 train/test split, `stratify=y`, `random_state=42`, done **before** encoding | 🔲 FILL |
| 3 | One-hot encoded categorical columns on `X_train` | 🔲 FILL |
| 4 | Reindexed `X_test` to match `X_train` columns (`fill_value=0`) | 🔲 FILL |

Final check: `X_train` and `X_test` have the same number of columns. 🔲 FILL: confirm with the printed numbers.

---

## 7. 🤖 Modeling

| | Decision Tree | Random Forest |
|---|---|---|
| Class | `sklearn.tree.DecisionTreeClassifier` | `sklearn.ensemble.RandomForestClassifier` |
| Trained on | `X_train`, `y_train` | `X_train`, `y_train` |
| `class_weight` | Not used | Not used |
| `random_state` | 🔲 FILL | 🔲 FILL |
| Other settings | 🔲 FILL (for example `max_depth`, or "defaults") | 🔲 FILL (for example `n_estimators`, or "defaults") |

`class_weight` is not used because the sample is already balanced by sampling.

---

## 8. 📈 Evaluation

All numbers below are on the **test set (4,000 rows)**.

### 8.1 Side-by-side comparison

| Metric | Decision Tree | Random Forest |
|---|---|---|
| Precision | 🔲 FILL | 🔲 FILL |
| Recall | 🔲 FILL | 🔲 FILL |
| F1 score | 🔲 FILL | 🔲 FILL |
| Accuracy (for reference only) | 🔲 FILL | 🔲 FILL |

### 8.2 Confusion matrices

<details>
<summary><b>Decision Tree</b></summary>

<br>

| | Predicted slight | Predicted severe |
|---|---|---|
| **Actual slight** | 🔲 FILL | 🔲 FILL |
| **Actual severe** | 🔲 FILL | 🔲 FILL |

</details>

<details>
<summary><b>Random Forest</b></summary>

<br>

| | Predicted slight | Predicted severe |
|---|---|---|
| **Actual slight** | 🔲 FILL | 🔲 FILL |
| **Actual severe** | 🔲 FILL | 🔲 FILL |

</details>

### 8.3 Why the two models differ

🔲 FILL: 3 to 5 plain-language sentences explaining the gap (or lack of gap) between the two models, based on your real numbers.

---

## 9. 🧪 Sensitivity Check

Both models were rerun after removing rows where `Weather_Conditions` or `Road_Type` is "Unknown."

| | Original | Unknown removed |
|---|---|---|
| Rows in data | 20,000 | 🔲 FILL |
| Train rows | 16,000 | 🔲 FILL |
| Test rows | 4,000 | 🔲 FILL |

| Metric | Decision Tree (original) | Decision Tree (Unknown removed) | Random Forest (original) | Random Forest (Unknown removed) |
|---|---|---|---|---|
| Precision | 🔲 FILL | 🔲 FILL | 🔲 FILL | 🔲 FILL |
| Recall | 🔲 FILL | 🔲 FILL | 🔲 FILL | 🔲 FILL |
| F1 score | 🔲 FILL | 🔲 FILL | 🔲 FILL | 🔲 FILL |

**Did the results change meaningfully?** 🔲 FILL: yes or no, with the size of the change.

---

## 10. ✅ Conclusion

**Answer to the problem statement:**

- 🔲 FILL: the road conditions associated with a higher severe chance (use "associated with," never "cause" or "lead to").
- 🔲 FILL: the light conditions associated with a higher severe chance.
- 🔲 FILL: the weather conditions associated with a higher severe chance.
- 🔲 FILL: the time conditions associated with a higher severe chance.

**Model comparison:** 🔲 FILL: which model performed better and by how much.

**Robustness:** 🔲 FILL: one sentence from the sensitivity check.

**Main caution:** these are associations in a balanced sample of reported injury accidents. They do not show cause, and they do not give real-world probabilities.

---

## 11. ⚠️ Limitations

| # | Limitation | Why it matters |
|---|---|---|
| 1 | `Accident_Index` was corrupted by Excel rounding | Remaining duplicate accidents cannot be fully ruled out |
| 2 | 2008 is missing from the data entirely | Any year-based pattern has a gap |
| 3 | Sample is artificially 50/50, not the real 14.8% severe rate | Scores and chart rates do not describe real-world risk |
| 4 | Only reported injury accidents are included | Minor and damage-only accidents are missing |
| 5 | No driver or vehicle-level data | Who was involved likely matters more than road or weather conditions |
| 6 | `Speed_limit` is the posted limit, not actual travel speed | Real speed is unknown |

---

## 12. 🚀 How to Run

1. Put `UK_Accident_sample_20000.csv` in the same folder as the notebook.
2. Install the libraries:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn
```

3. Open the notebook 🔲 FILL: notebook filename, and run the cells from top to bottom.
4. Results are fixed by `random_state=42`, so a rerun should match the numbers above.

---

## 13. 📁 Repository Structure

🔲 FILL: replace with your real file names.

```
project-folder/
├── README.md
├── UK_Accident_sample_20000.csv
├── your_notebook.ipynb
└── images/
    ├── chart1.png
    ├── chart2.png
    ├── chart3.png
    ├── chart4.png
    └── chart5.png
```

---

## 14. 👥 Team

| Name | Roll No. |
|---|---|
| Naresh Kumar | 25K-2501 |
| Syed Zaid Khalid | 25K-2522 |

Introduction to Data Science · Semester 3
