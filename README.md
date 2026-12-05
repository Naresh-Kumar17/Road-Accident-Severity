# UK Road Accident Severity Prediction

A machine learning project exploring the relationship between road conditions, environmental factors, and accident severity using historical road accident data from Great Britain.

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![Pandas](https://img.shields.io/badge/Pandas-150458?logo=pandas&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?logo=numpy&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?logo=jupyter&logoColor=white)

## Overview

Road accident severity is influenced by multiple environmental, temporal, and road-related factors.

This project investigates these relationships through exploratory data analysis, feature engineering, and supervised machine learning.

Decision Tree and Random Forest classifiers are evaluated to determine how effectively the available features distinguish severe accidents from slight accidents.

The project was developed as part of an Introduction to Data Science course at FAST-NUCES.

## Objectives

- Analyze factors associated with accident severity.
- Clean and preprocess historical accident records.
- Address class imbalance through balanced sampling.
- Engineer meaningful temporal and environmental features.
- Compare Decision Tree and Random Forest classifiers.
- Evaluate model performance beyond accuracy.
- Investigate feature importance and model robustness.
- Identify limitations in real-world applicability.

## Dataset

The project uses historical STATS19 road accident data from Great Britain.

| Attribute | Details |
|---|---|
| Original records | 1,504,150 |
| Records after cleaning | 1,469,811 |
| Working dataset | 20,000 records |
| Input features | 22 |
| Encoded features | 67 |
| Target variable | Accident severity |
| Problem type | Binary classification |
| Historical coverage | 2005–2014, excluding 2008 |

### Target Variable

| Class | Description |
|---|---|
| 0 | Slight accident |
| 1 | Serious or fatal accident |

The original cleaned dataset contains approximately 14.8% severe accidents.

A balanced working dataset was constructed using 10,000 severe and 10,000 slight accident records.

> The balanced dataset is intended for comparative analysis. Its class distribution does not represent actual accident severity probabilities.

## Project Workflow

```mermaid
flowchart TD
    A[STATS19 Accident Data] --> B[Data Cleaning]
    B --> C[Feature Engineering]
    C --> D[Balanced Sampling]
    D --> E[Exploratory Data Analysis]
    E --> F[Stratified Train-Test Split]
    F --> G[Categorical Encoding]
    G --> H[Decision Tree]
    G --> I[Random Forest]
    H --> J[Model Evaluation]
    I --> J
    J --> K[Feature Importance]
    K --> L[Sensitivity Analysis]
    L --> M[Findings and Limitations]
```

## Data Preprocessing

The preprocessing workflow transforms the original dataset into a structured format suitable for machine learning.

The main operations include:

- Removing duplicate records.
- Handling missing values.
- Correcting inconsistent categorical labels.
- Filtering invalid speed-limit records.
- Converting numerical category codes into categorical variables.
- Creating a binary severity target.
- Constructing a balanced working dataset.
- Encoding categorical features.

A fixed random seed is used to support reproducibility.

## Feature Engineering

Additional features were derived from the original accident records to capture temporal and environmental patterns.

| Feature | Description |
|---|---|
| hour | Hour of the accident |
| month | Month of the accident |
| is_weekend | Weekend indicator |
| rush_hour | Peak traffic period indicator |
| is_night | Nighttime indicator |
| is_dark | Darkness indicator |
| at_junction | Junction indicator |
| has_hazard | Recorded carriageway hazard |
| has_special_condition | Special road condition indicator |

The final feature set includes road characteristics, lighting conditions, weather conditions, temporal information, and the number of vehicles involved.

## Exploratory Data Analysis

Exploratory analysis investigates how accident severity varies across different road and environmental conditions.

### Severity by Speed Limit

![Severity by Speed Limit](images/chart1.png)

### Severity by Hour of Day

![Severity by Hour](images/chart2.png)

### Severity by Lighting Conditions

![Severity by Lighting Conditions](images/chart3.png)

### Severity by Road Type

![Severity by Road Type](images/chart4.png)

### Severity by Weather Conditions

![Severity by Weather Conditions](images/chart5.png)

These visualizations describe patterns within the balanced working sample. They should not be interpreted as population-level accident probabilities or causal relationships.

## Machine Learning Models

Two supervised classification algorithms were implemented and evaluated.

### Decision Tree

An interpretable classification model that learns decision rules from the available features.

Configuration:

- Maximum depth: 5
- Random state: 42

### Random Forest

An ensemble classifier that combines multiple decision trees to capture more complex relationships.

Configuration:

- Number of estimators: 100
- Maximum depth: 10
- Random state: 42

## Model Validation

The dataset was divided using a stratified train-test split.

| Dataset | Records | Percentage |
|---|---:|---:|
| Training | 16,000 | 80% |
| Testing | 4,000 | 20% |

Categorical encoding was performed after splitting, with the test features aligned to the training feature columns.

Both models were evaluated on the same held-out test set.

## Model Performance

| Metric | Decision Tree | Random Forest |
|---|---:|---:|
| Accuracy | 59.9% | 60.1% |
| Precision | 59.8% | 59.3% |
| Recall | 60.6% | 64.2% |
| F1 Score | 0.602 | 0.617 |

Random Forest achieved the higher recall and F1 score, although the difference between the models was small.

The results indicate limited predictive power from the available features rather than strong real-world classification performance.

### Confusion Matrices

Decision Tree:

| Actual / Predicted | Slight | Severe |
|---|---:|---:|
| Slight | 1,185 | 815 |
| Severe | 789 | 1,211 |

Random Forest:

| Actual / Predicted | Slight | Severe |
|---|---:|---:|
| Slight | 1,120 | 880 |
| Severe | 716 | 1,284 |

Random Forest identifies more severe accidents but produces more false-positive predictions.

## Feature Importance

Feature importance analysis was used to investigate which variables contributed most to model decisions.

The analysis identified vehicle count, temporal information, and posted speed limits as relevant predictive signals.

Feature importance does not establish causation or indicate the direction of a relationship.

## Sensitivity Analysis

Additional experiments examined whether removing records with unknown categorical values materially affected model performance.

The results remained broadly consistent, suggesting that these records were not the primary driver of the observed performance.

## Key Findings

The exploratory analysis identified differences in severity distributions across road types, lighting conditions, speed limits, and accident times.

However, the available features provided only modest classification performance.

The findings highlight the importance of representative datasets, careful evaluation, and understanding model limitations rather than relying on accuracy alone.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python |
| Data Processing | pandas, NumPy |
| Machine Learning | scikit-learn |
| Visualization | Matplotlib, Seaborn |
| Development | Jupyter Notebook |
| Version Control | Git, GitHub |

## Repository Structure

```text
Road-Accident-Severity/
├── images/
│   ├── chart1.png
│   ├── chart2.png
│   ├── chart3.png
│   ├── chart4.png
│   └── chart5.png
├── Road_Accident.ipynb
├── UK_Accident_20000.csv
└── README.md
```

## Getting Started

### 1. Clone the Repository

```bash
git clone https://github.com/Naresh-Kumar17/Road-Accident-Severity.git
cd Road-Accident-Severity
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

Windows:

```bash
.venv\Scripts\activate
```

Linux/macOS:

```bash
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
python -m pip install pandas numpy matplotlib seaborn scikit-learn notebook
```

### 4. Prepare the Dataset

The repository includes the processed 20,000-record dataset.

To reproduce the complete preprocessing workflow, obtain the original `UK_Accident.csv` dataset and place it in the repository root.

### 5. Run the Notebook

```bash
python -m jupyter notebook
```

Open `Road_Accident.ipynb` and execute the cells sequentially.

## Limitations

- The artificially balanced dataset does not represent the original class distribution.
- Model performance has not been evaluated on a naturally distributed test set.
- The dataset contains historical rather than current accident records.
- Records for 2008 are unavailable.
- Corrupted accident identifiers prevent complete duplicate verification.
- Driver behavior and detailed vehicle characteristics are unavailable.
- Posted speed limits do not represent actual vehicle speeds.
- Evaluation relies on a single train-test split.
- Observed associations do not establish causal relationships.

This project is intended for educational and analytical purposes, not operational road safety decisions.

## Future Improvements

- Preserve the natural class distribution in the test set.
- Apply stratified cross-validation.
- Investigate class weighting and training-only resampling.
- Compare Gradient Boosting and XGBoost classifiers.
- Evaluate Precision-Recall AUC and ROC-AUC.
- Explore probability calibration and threshold optimization.
- Apply permutation importance or SHAP for model interpretation.
- Incorporate more recent accident records.
- Develop an interactive analytical dashboard.

## Acknowledgments

- STATS19 road accident data.
- UK Department for Transport.
- Scikit-learn and the open-source Python data science ecosystem.

---

An applied data science project exploring road safety through
statistical analysis, feature engineering, and machine learning.
