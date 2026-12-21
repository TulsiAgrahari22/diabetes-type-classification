# Diabetes Type Classification Using Machine Learning

A multiclass machine learning project
focused on classifying 13 diabetes-related categories
using statistical analysis and numerical features.

## Project Overview

This project applies statistical techniques
and machine learning algorithms to explore
and classify diabetes-related categories.

The workflow includes:

- Data quality assessment
- Exploratory Data Analysis (EDA)
- Statistical hypothesis testing
- Correlation analysis
- Machine learning model comparison
- Hyperparameter tuning
- Model evaluation
- Feature importance and sensitivity analysis

## Dataset

- **Dataset:** Diabetes Dataset
- **Publisher:** Ankit Batra
- **Platform:** Kaggle
- **Observations:** 70,000
- **Total Columns:** 34
- **Predictor Features:** 33
- **Target Classes:** 13

**Dataset Source:**  
https://www.kaggle.com/datasets/ankitbatra1210/diabetes-dataset


## Features Used

The dataset contains 33 predictor features.

### Numerical Features

The primary modelling pipeline used 13 numerical features:

- Insulin Levels
- Age
- BMI
- Blood Pressure
- Cholesterol Levels
- Waist Circumference
- Blood Glucose Levels
- Weight Gain During Pregnancy
- Pancreatic Health
- Pulmonary Function
- Neurological Assessments
- Digestive Enzyme Levels
- Birth Weight

### Categorical Features

The dataset also contains 20 categorical features.
These were explored during statistical analysis
but were not included in the primary modelling pipeline.

## Machine Learning Approach

Three tree-based algorithms were compared:

- Decision Tree
- Random Forest
- Extra Trees

Random Forest was selected for hyperparameter tuning
using RandomizedSearchCV with 5-fold cross-validation.

### Final Model

**Algorithm:** Random Forest Classifier

**Best Parameters:**

- n_estimators: 300
- max_depth: 20
- min_samples_split: 10
- min_samples_leaf: 1

## Model Performance

The final Random Forest model was evaluated
on a held-out test dataset of 14,000 observations.

| Evaluation Metric | Score |
|---|---:|
| Accuracy | 0.9060 |
| Macro-F1 Score | 0.9050 |
| Weighted-F1 Score | 0.9048 |
| Balanced Accuracy | 0.9064 |

### Model Comparison

| Model | Mean Macro-F1 |
|---|---:|
| Random Forest | 0.9027 |
| Extra Trees | 0.8836 |
| Decision Tree | 0.8791 |

Random Forest achieved the highest
cross-validation Macro-F1 score.

## Feature Importance

Permutation importance identified
the following features as the most influential:

| Feature | Mean Importance |
|---|---:|
| Blood Glucose Levels | 0.3113 |
| Age | 0.2876 |
| Blood Pressure | 0.2120 |
| BMI | 0.1728 |
| Waist Circumference | 0.1346 |

Blood Glucose Levels and Age showed
the highest permutation importance.

## Sensitivity Analysis

The removal of selected features
was evaluated using 5-fold cross-validation.

| Feature Set | Mean Macro-F1 |
|---|---:|
| All 13 Features | 0.9039 |
| Without Blood Glucose Levels | 0.8655 |
| Without Age | 0.8651 |
| Without Both Features | 0.8094 |

The results indicate that Age and
Blood Glucose Levels contribute
substantially to model performance.

## Key Findings

- Numerical features showed substantial
  differences across target classes.
- Categorical features showed negligible
  association with the target in the analysis.
- Random Forest outperformed the other
  evaluated tree-based models.
- The final model achieved approximately
  90.5% Macro-F1 on the test dataset.
- Age and Blood Glucose Levels were
  important predictive features.

## Limitations

- The analysis used a single Kaggle dataset.
- Primary modelling used numerical features only.
- External validation was not performed.
- The model is not intended for clinical diagnosis.

## Repository Structure

```text
diabetes-type-classification/
│
├── README.md
├── Project_Report.md
└──
