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

## 📑 Table of Contents

1. [Problem Statement](#1--problem-statement)
2. [Project Summary](#2--project-summary)
3. [Dataset](#3--dataset)
4. [Data Cleaning and Sampling](#4--data-cleaning-and-sampling)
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
| Original data | STATS19, Great Britain, 1,504,150 rows (1,469,811 after cleaning) |
| Working file | `UK_Accident_20000.csv` (20,000 rows, 23 columns) |
| Target | `severe` (1 = fatal or serious, 0 = slight) |
| Task | Binary classification |
| Model 1 | `DecisionTreeClassifier` |
| Model 2 | `RandomForestClassifier` |
| Split | 80% train (16,000 rows) / 20% test (4,000 rows) |
| Split settings | `stratify=y`, `random_state=42` |
| Metrics | Precision, recall, F1 score, confusion matrix |
| Libraries | pandas, numpy, matplotlib, seaborn, scikit-learn |

```mermaid
flowchart LR
    A[Clean raw data] --> B[Sample 20,000 rows]
    B --> C[EDA]
    C --> D[Split and encode]
    D --> E[Train 2 models]
    E --> F[Evaluate]
    F --> G[Conclusion]
```

### Headline result

- **Random Forest scored slightly higher:** F1 of **0.617** against **0.602** for the Decision Tree.
- **Both models are only modest.** Each gets about **60%** of test rows right. Guessing would get 50%.
- **Higher severe share was seen in:** dark conditions, night hours (0 to 5), 60 mph roads, and single carriageways.
- **Number of vehicles** was the strongest signal in both models. Its direction was not tested (see [Conclusion](#10--conclusion)).

---

## 3. 📦 Dataset

- **Raw file:** `UK_Accident.csv`, 1,504,150 rows and 33 columns.
- **Working file:** `UK_Accident_20000.csv`, 20,000 rows and 23 columns. It is built inside the notebook (see Section 4).
- **Severe** means fatal or serious (`Accident_Severity` 1 or 2). **Slight** means `Accident_Severity` 3.
- The working sample is **balanced 50% severe / 50% slight on purpose**.
- The **real-world severe rate is 14.8%** (14.83% in the cleaned full data).

> ⚠️ **Read every chart and score with this in mind:** severe rates in this project come from a balanced sample. They are **not** real-world rates. A bar above 50% means that group is more common among severe accidents than among slight ones. It does not mean that share of real accidents in that group are severe.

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

<details>
<summary><b>🛠️ How the new columns were made (click to expand)</b></summary>

<br>

| New column | Rule |
|---|---|
| `severe` | 1 if `Accident_Severity` is 1 or 2, else 0 |
| `hour` | First 2 characters of `Time` |
| `month` | Characters 3 to 5 of `Date` |
| `is_weekend` | 1 if Saturday or Sunday |
| `rush_hour` | 1 if hour is 7 to 9 or 16 to 18 |
| `is_night` | 1 if hour is 22 or later, or 5 or earlier |
| `is_dark` | 1 if `Light_Conditions` starts with "Dark" |
| `at_junction` | 1 if `Junction_Control` is anything except "No junction control" |
| `has_hazard` | 1 if a carriageway hazard was recorded |
| `has_special_condition` | 1 if a special condition at the site was recorded |

</details>

---

## 4. 🧹 Data Cleaning and Sampling

All cleaning was done in the notebook (`Road_Accident.ipynb`).

| Step | What was done | Rows after |
|---|---|---|
| 1 | Loaded raw file, removed the counter column | 1,504,150 |
| 2 | Removed exact duplicate rows (34,155 found) | 1,469,995 |
| 3 | Fixed spelling: "Darkeness", "Ol or diesel", "Auto traffic singal out" | 1,469,995 |
| 4 | Filled missing `Junction_Control` with "No junction control"; missing special conditions and hazards with "None" | 1,469,995 |
| 5 | Dropped rows with missing `Time` or pedestrian crossing values, and speed limits below 20 | 1,469,811 |
| 6 | Built the new time and 0/1 columns, kept 23 columns, no missing values left | 1,469,811 |
| 7 | Took 10,000 severe + 10,000 slight rows (`random_state=42`), then shuffled | 20,000 |

- **Severity mix in the full data (after removing duplicates):** slight 85.2%, serious 13.5%, fatal 1.3%.
- **Sample check:** exactly 50.0% severe and 50.0% slight, zero missing values.
- **Years in the sample:** 2005 to 2007 and 2009 to 2014. There is no 2008.
- `Day_of_Week`, `1st_Road_Class`, and `Urban_or_Rural_Area` were turned into text categories, because they are codes and not real numbers.

---

## 5. 📊 Exploratory Data Analysis

Every chart below is from a **50/50 balanced sample**. None of the severe rates are real-world rates. The red dashed line in each chart is 50%.

### 5.1 Summary statistics

| Column | Mean | Min | Median | Max |
|---|---|---|---|---|
| `Number_of_Vehicles` | 1.78 | 1 | 2 | 13 |
| `Speed_limit` | 40.0 | 20 | 30 | 70 |
| `Year` | 2009.3 | 2005 | 2010 | 2014 |
| `month` | 6.66 | 1 | 7 | 12 |
| `hour` | 13.6 | 0 | 14 | 23 |

Most accidents involve 1 or 2 vehicles, and half happen on 30 mph roads or slower. Hazards and special site conditions are rare.

| 0/1 column | Rows with 1 (out of 20,000) |
|---|---|
| `at_junction` | 11,320 |
| `rush_hour` | 7,816 |
| `is_dark` | 5,761 |
| `is_weekend` | 5,190 |
| `is_night` | 2,412 |
| `has_special_condition` | 472 |
| `has_hazard` | 365 |

### 5.2 Severe rate breakdowns

| Breakdown | Chart | What it shows |
|---|---|---|
| `Speed_limit` | [chart1.png](images/chart1.png) | Highest at 60 mph (61.8%). 20 and 30 mph are below 50% |
| `hour` | [chart2.png](images/chart2.png) | Highest between midnight and 5 am (55% to 69%). Lowest at 7 to 9 am (42% to 46%) |
| `is_dark` | [chart3.png](images/chart3.png) | Dark 55.1%, not dark 47.9% |
| `Road_Type` | [chart4.png](images/chart4.png) | Single carriageway highest (51.5%). Roundabout and slip road lowest (about 37%) |
| `Weather_Conditions` | [chart5.png](images/chart5.png) | Fog or mist highest (55.7%), snow without high winds lowest (34.5%). Several groups are very small |

### 5.3 Visualizations and interpretations

<details>
<summary><b>Chart 1: Severe rate by speed limit</b></summary>

<br>

![Chart 1](images/chart1.png)

| Speed limit (mph) | 20 | 30 | 40 | 50 | 60 | 70 |
|---|---|---|---|---|---|---|
| Severe rate | 47.6% | 46.0% | 50.9% | 52.5% | 61.8% | 50.0% |
| Rows | 275 | 12,126 | 1,604 | 712 | 3,866 | 1,417 |

**Interpretation:**
- 60 mph roads stand out at 61.8%, well above the 50% line.
- 20 mph and 30 mph roads are below 50%.
- The pattern is not a straight climb. 70 mph roads drop back to 50.0%.
- So a higher speed limit is not simply linked to a higher severe share.

**Caution:** the sample is 50/50 by design, not the real 14.8%. The 20 mph group has only 275 rows.

</details>

<details>
<summary><b>Chart 2: Severe rate by hour of day</b></summary>

<br>

![Chart 2](images/chart2.png)

**Interpretation:**
- The severe rate is highest late at night and early morning: hours 0 to 5 range from 55.2% to 68.9%.
- It falls to its lowest point during the morning rush, at 42.4% for 8 am.
- Daytime hours (10 am to 5 pm) stay close to 50%, between 45% and 50%.
- It climbs again from 9 pm, reaching 57.8% at 9 pm and 59.2% at 10 pm.

**Caution:** the sample is 50/50 by design, not the real 14.8%. Night hours have fewer accidents (about 300 rows per hour on average), so single night hours jump around more.

</details>

<details>
<summary><b>Chart 3: Severe rate, dark vs not dark</b></summary>

<br>

![Chart 3](images/chart3.png)

| | Severe rate | Rows |
|---|---|---|
| Not dark | 47.9% | 14,239 |
| Dark | 55.1% | 5,761 |

**Interpretation:**
- Dark conditions sit above the 50% line and daylight sits below it.
- The gap is about 7 percentage points.
- Both groups are large, so this gap is more reliable than most other bars.

**Caution:** the sample is 50/50 by design, not the real 14.8%.

</details>

<details>
<summary><b>Chart 4: Severe rate by road type</b></summary>

<br>

![Chart 4](images/chart4.png)

| Road type | Severe rate | Rows |
|---|---|---|
| Single carriageway | 51.5% | 15,296 |
| Dual carriageway | 48.7% | 2,855 |
| Unknown | 46.2% | 104 |
| One way street | 45.8% | 424 |
| Slip road | 36.9% | 214 |
| Roundabout | 36.8% | 1,107 |

**Interpretation:**
- Single carriageways are the only road type above 50%, and they hold most of the data.
- Roundabouts and slip roads are far below 50%, at about 37%.
- Dual carriageways and one way streets sit close to the middle.

**Caution:** the sample is 50/50 by design, not the real 14.8%. "Unknown" has only 104 rows and slip road only 214, so do not lean on those two bars.

</details>

<details>
<summary><b>Chart 5: Severe rate by weather</b></summary>

<br>

![Chart 5](images/chart5.png)

| Weather | Severe rate | Rows |
|---|---|---|
| Fog or mist | 55.7% | 131 |
| Fine with high winds | 53.2% | 269 |
| Fine without high winds | 51.0% | 16,257 |
| Raining without high winds | 46.6% | 2,150 |
| Raining with high winds | 44.8% | 277 |
| Other | 43.4% | 429 |
| Snowing with high winds | 42.9% | 21 |
| Unknown | 39.3% | 356 |
| Snowing without high winds | 34.5% | 110 |

**Interpretation:**
- Fine weather sits slightly above 50%. Rain and snow sit below 50%.
- This is the opposite of what many people expect. The data does not explain why. One idea, not tested here, is that drivers may slow down in bad weather.
- The groups are very uneven. Fine weather holds 16,257 of 20,000 rows.

**Caution:** the sample is 50/50 by design, not the real 14.8%. Three groups have fewer than 150 rows (fog or mist 131, snowing without high winds 110, snowing with high winds 21). Do not trust their bars.

</details>

---

## 6. 🛠️ Data Preparation

| Step | What was done | Shape printed |
|---|---|---|
| 1 | Split features (`X`) and target (`y`) | `X` (20000, 22), `y` (20000,) |
| 2 | 80/20 split, `stratify=y`, `random_state=42`, done **before** encoding | Train (16000, 22), test (4000, 22) |
| 3 | Checked balance in both parts | 50.0% severe in train and in test |
| 4 | One-hot encoded 10 categorical columns on `X_train` | Train (16000, 67) |
| 5 | Encoded `X_test`, then reindexed to match `X_train` (`fill_value=0`) | Test (4000, 67) |

**Final checks:** column names match exactly (`True`), no missing values in either set, and all 67 columns are integers.

The 10 encoded columns: `Day_of_Week`, `1st_Road_Class`, `Road_Type`, `Junction_Control`, `Pedestrian_Crossing-Human_Control`, `Pedestrian_Crossing-Physical_Facilities`, `Light_Conditions`, `Weather_Conditions`, `Road_Surface_Conditions`, `Urban_or_Rural_Area`.

---

## 7. 🤖 Modeling

| | Decision Tree | Random Forest |
|---|---|---|
| Class | `sklearn.tree.DecisionTreeClassifier` | `sklearn.ensemble.RandomForestClassifier` |
| Trained on | `X_train`, `y_train` | `X_train`, `y_train` |
| `max_depth` | 5 | 10 |
| `n_estimators` | Not applicable | 100 |
| `random_state` | 42 | 42 |
| `class_weight` | Not used | Not used |

`class_weight` is not used because the sample is already balanced by sampling.

**Accuracy on train vs test (to check overfitting):**

| | Train | Test | Gap |
|---|---|---|---|
| Decision Tree | 0.617 | 0.599 | 1.8 points |
| Random Forest | 0.682 | 0.601 | 8.1 points |

The forest fits the training rows more closely than the tree, but does not do better on new rows. That points to some overfitting in the forest.

---

## 8. 📈 Evaluation

All numbers below are on the **test set (4,000 rows: 2,000 severe and 2,000 slight)**.

### 8.1 Side-by-side comparison

| Metric | Decision Tree | Random Forest |
|---|---|---|
| Precision | 0.598 | 0.593 |
| Recall | 0.606 | 0.642 |
| F1 score | 0.602 | 0.617 |
| Accuracy (for reference only) | 0.599 | 0.601 |

### 8.2 Confusion matrices

<details open>
<summary><b>Decision Tree</b></summary>

<br>

| | Predicted slight | Predicted severe |
|---|---|---|
| **Actual slight** | 1,185 | 815 |
| **Actual severe** | 789 | 1,211 |

</details>

<details open>
<summary><b>Random Forest</b></summary>

<br>

| | Predicted slight | Predicted severe |
|---|---|---|
| **Actual slight** | 1,120 | 880 |
| **Actual severe** | 716 | 1,284 |

</details>

### 8.3 Why the two models differ

- **Precision is almost the same** (0.598 vs 0.593). When either model says "severe," it is right about 6 times in 10.
- **The gap is in recall.** The forest finds 1,284 of the 2,000 severe accidents. The tree finds 1,211. That is 73 more.
- **The cost is a few more false alarms.** The forest wrongly calls 880 slight accidents severe. The tree does this 815 times, which is 65 fewer.
- **Net effect:** the forest gains about 1.5 points of F1. Accuracy is nearly equal (0.601 vs 0.599).
- **Why the forest can do a little better:** it averages 100 trees, so it depends less on the splits of one tree.
- **How much to trust the gap:** it is small. On 4,000 test rows, a score can move by about 1.5 points from luck alone, so the forest's edge is not proven.
- **Both models are weak.** About 60% on a balanced test set is only 10 points above guessing.

### 8.4 Which columns the models used most

<details>
<summary><b>Top columns by importance (click to expand)</b></summary>

<br>

| Rank | Random Forest | Score | Decision Tree | Score |
|---|---|---|---|---|
| 1 | `Number_of_Vehicles` | 0.159 | `Number_of_Vehicles` | 0.393 |
| 2 | `hour` | 0.078 | `Speed_limit` | 0.253 |
| 3 | `Speed_limit` | 0.065 | `Road_Type_Single carriageway` | 0.100 |
| 4 | `month` | 0.058 | `is_night` | 0.045 |
| 5 | `Year` | 0.051 | `hour` | 0.037 |
| 6 | `Urban_or_Rural_Area_2` | 0.034 | `1st_Road_Class_6` | 0.023 |
| 7 | `Urban_or_Rural_Area_1` | 0.031 | `at_junction` | 0.017 |
| 8 | `Junction_Control_No junction control` | 0.024 | `Light_Conditions_Darkness: No street lighting` | 0.015 |
| 9 | `Road_Type_Single carriageway` | 0.021 | `Weather_Conditions_Raining without high winds` | 0.012 |
| 10 | `is_night` | 0.021 | `Road_Surface_Conditions_Wet/Damp` | 0.011 |

**How to read this:**
- Importance shows which columns the model used. It does **not** show the direction (whether more or less of it means more severe).
- Number columns with many values (`hour`, `month`, `Year`) tend to score higher in random forests.
- `Urban_or_Rural_Area_1` and `_2` are two halves of the same column. Together they score about 0.065.
- **`Year` test:** the forest was retrained without `Year`. Scores did not change (F1 0.616 vs 0.617). So `Year` ranking 5th does not mean it matters.

| Forest without `Year` | Precision | Recall | F1 |
|---|---|---|---|
| Result | 0.592 | 0.643 | 0.616 |

</details>

---

## 9. 🧪 Sensitivity Check

Both models were rerun after removing rows where `Weather_Conditions` or `Road_Type` is "Unknown."

| | Original | Unknown removed |
|---|---|---|
| Rows in data | 20,000 | 19,555 (445 removed, 2.2%) |
| Train rows | 16,000 | 15,644 |
| Test rows | 4,000 | 3,911 |
| Columns after encoding | 67 | 65 |
| Severe share | 50.0% | 50.2% |

| Metric | Tree (original) | Tree (Unknown removed) | Forest (original) | Forest (Unknown removed) |
|---|---|---|---|---|
| Precision | 0.598 | 0.595 | 0.593 | 0.597 |
| Recall | 0.606 | 0.618 | 0.642 | 0.638 |
| F1 score | 0.602 | 0.607 | 0.617 | 0.617 |

Confusion matrices after removing Unknown rows:

| | Tree: predicted slight | Tree: predicted severe | Forest: predicted slight | Forest: predicted severe |
|---|---|---|---|---|
| **Actual slight** | 1,122 | 826 | 1,103 | 845 |
| **Actual severe** | 749 | 1,214 | 710 | 1,253 |

**Did the results change meaningfully?** No.
- The biggest change is tree recall, up by 1.3 points. Every other change is under 0.5 points.
- The forest F1 is the same (0.617).
- The forest still beats the tree by about 1 point of F1.
- "Unknown" rows do not drive the results.

---

## 10. ✅ Conclusion

**Answer to the problem statement** (all findings are "associated with," never "cause"):

- **Road:**
  - 60 mph roads have the highest severe share (61.8%).
  - Single carriageways are the only road type above 50% (51.5%).
  - Roundabouts and slip roads are well below 50% (about 37%).
  - `Number_of_Vehicles` was the strongest signal in both models. The notebook did not print its severe rate by group, so **its direction is not reported here**.
- **Light:** dark conditions have a higher severe share (55.1%) than daylight (47.9%).
- **Weather:** the weakest signal.
  - Fog or mist (55.7%) and fine weather with high winds (53.2%) are highest, but both are small groups.
  - Rain and snow sit below 50%.
  - No weather column ranks in the forest's top 10.
- **Time:**
  - Midnight to 5 am has the highest severe share (55% to 69%).
  - 9 pm to 11 pm is also high (56% to 59%).
  - The morning rush (7 to 9 am) is the lowest (42% to 46%).

**Model comparison:** Random Forest scored a little higher (F1 0.617 vs 0.602), mainly because it finds more severe accidents. The gap is small and not proven.

**Robustness:** removing "Unknown" rows changed no score by more than 1.3 points.

**Main caution:** about 60% correct means road, light, weather, and time conditions alone tell us only a little about whether an accident is severe. This fits the limitation that we have no driver or vehicle data. These are associations in a balanced sample of reported injury accidents. They do not show cause, and they do not give real-world probabilities.

---

## 11. ⚠️ Limitations

| # | Limitation | Why it matters |
|---|---|---|
| 1 | `Accident_Index` was corrupted by Excel rounding (about 543,000 of 1,469,995 rows show the "E+" damage) | Remaining duplicate accidents cannot be fully ruled out |
| 2 | 2008 is missing from the data entirely | Any year-based pattern has a gap |
| 3 | Sample is artificially 50/50, not the real 14.8% severe rate | Scores and chart rates do not describe real-world risk |
| 4 | Only reported injury accidents are included | Minor and damage-only accidents are missing |
| 5 | No driver or vehicle-level data | Who was involved likely matters more than road or weather conditions |
| 6 | `Speed_limit` is the posted limit, not actual travel speed | Real speed is unknown |

**Also worth knowing:**
- Both models score only about 60%, so predictions from these columns are weak.
- All scores come from one train/test split, so small differences between models may be luck.
- Some weather groups are tiny (21, 110, and 131 rows), so their rates are unreliable.
- Importance scores do not show direction, and they favor number columns with many values.

---

## 12. 🚀 How to Run

1. Put `UK_Accident.csv` (the raw file) in the same folder as the notebook.
2. Install the libraries:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn
```

3. Open `Road_Accident.ipynb` and run the cells from top to bottom.
4. The notebook builds `UK_Accident_20000.csv` and the `images` folder by itself.
5. Results are fixed by `random_state=42`, so a rerun should match the numbers above.

---

## 13. 📁 Repository Structure

```
project-folder/
├── README.md
├── Road_Accident.ipynb
├── UK_Accident.csv              (raw data, 1,504,150 rows)
├── UK_Accident_20000.csv        (balanced 20,000-row sample)
└── images/
    ├── chart1.png               (severe rate by speed limit)
    ├── chart2.png               (severe rate by hour)
    ├── chart3.png               (severe rate, dark vs not dark)
    ├── chart4.png               (severe rate by road type)
    └── chart5.png               (severe rate by weather)
```

---

## 14. 👥 Team

| Name | Roll No. |
|---|---|
| Naresh Kumar | 25K-2501 |
| Syed Zaid Khalid | 25K-2522 |

Introduction to Data Science · Semester 3
