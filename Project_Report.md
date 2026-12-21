# Diabetes Type Classification Using Machine Learning

## 1. Introduction

This project explores the application of statistical analysis and machine learning techniques for multiclass classification of 13 diabetes-related categories.

The objective is to develop a classification model using available numerical predictors from a Kaggle dataset.

### 1.1 Problem Statement

The task is formulated as a supervised multiclass classification problem in which the model predicts one of 13 diabetes-related categories based on input features.

### 1.2 Project Objectives

- Perform data quality assessment and exploratory data analysis.
- Investigate statistical relationships between features and target classes.
- Compare multiple machine learning algorithms.
- Optimize the selected model using hyperparameter tuning.
- Evaluate model performance using appropriate metrics.
- Examine feature importance and model sensitivity.

## 2. Dataset Description

### 2.1 Dataset Overview

| Attribute | Description |
|---|---|
| Observations | 70,000 |
| Total Columns | 34 |
| Predictor Features | 33 |
| Target Variable | Target |
| Target Classes | 13 |
| Missing Values | 0 |
| Exact Duplicate Rows | 0 |
| Duplicate Predictor Rows | 0 |

**Dataset Name:** Diabetes Dataset

**Publisher:** Ankit Batra

**Platform:** Kaggle

**Dataset Link:** https://www.kaggle.com/datasets/ankitbatra1210/diabetes-dataset

### 2.2 Target Classes

The target variable contains the following 13 categories:

1. Cystic Fibrosis-Related Diabetes (CFRD)
2. Gestational Diabetes
3. LADA
4. MODY
5. Neonatal Diabetes Mellitus (NDM)
6. Prediabetic
7. Secondary Diabetes
8. Steroid-Induced Diabetes
9. Type 1 Diabetes
10. Type 2 Diabetes
11. Type 3c Diabetes
12. Wolcott-Rallison Syndrome
13. Wolfram Syndrome

The target classes are approximately balanced, with individual class proportions ranging from 7.46% to 7.93%.

### 2.3 Predictor Features

The dataset contains 33 predictor features.

**Numerical Features (13):**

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

**Categorical Features (20):**

- Genetic Markers
- Autoantibodies
- Family History
- Environmental Factors
- Physical Activity
- Dietary Habits
- Ethnicity
- Socioeconomic Factors
- Smoking Status
- Alcohol Consumption
- Glucose Tolerance Test
- History of PCOS
- Previous Gestational Diabetes
- Pregnancy History
- Cystic Fibrosis Diagnosis
- Steroid Use History
- Genetic Testing
- Liver Function Tests
- Urine Test
- Early Onset Symptoms
- ## 3. Data Cleaning and Preprocessing

### 3.1 Data Quality Assessment

The dataset was examined for missing values, duplicate records, and potential inconsistencies.

- No missing values were identified across the dataset.
- No exact duplicate rows were found.
- No duplicate predictor records were identified.
- The target variable contained 13 classes with approximately balanced distributions.

### 3.2 Outlier Detection

The Interquartile Range (IQR) method was used to identify potential outliers in numerical features.

Potential outliers were observed in:

- Waist Circumference: 522 observations above the upper IQR boundary.
- Pulmonary Function: 1,206 observations below the lower IQR boundary.

These observations were retained because statistical outliers are not necessarily invalid data points. No automatic outlier removal was performed.

### 3.3 Feature Selection

The initial modelling experiments focused on the 13 numerical predictor features.

The 20 categorical features were not included in the primary modelling pipeline. This allowed the numerical feature-based models to be evaluated consistently without introducing categorical encoding.

### 3.4 Train-Test Split

The dataset was divided into training and testing subsets using a stratified split.

- Training set: 80% (56,000 observations)
- Testing set: 20% (14,000 observations)

Stratification was applied to preserve the approximate class distribution in both subsets.
## 4. Exploratory Data Analysis and Statistical Analysis

### 4.1 Categorical Feature Analysis

The categorical features were examined using frequency distributions and cross-tabulations with the target variable.

Key observations:

- Most binary categorical features had nearly equal proportions of their two categories.
- Physical Activity and Socioeconomic Factors contained three categories each, with relatively balanced distributions.
- Urine Test contained four categories with approximately equal representation.
- Cross-tabulations showed nearly uniform distributions across the 13 target classes, with no strong visible separation.

#### Association Analysis

Cramér's V was used to measure the association between categorical features and the target variable.

- Genetic Markers showed the highest Cramér's V (0.0200).
- Environmental Factors had a Cramér's V of 0.0151.
- Socioeconomic Factors had a Cramér's V of 0.0146.
- All observed Cramér's V values were very small.
- None of the 20 categorical feature association tests remained statistically significant after Bonferroni correction (adjusted significance level = 0.0025).

Overall, the categorical features showed negligible association with the target variable in this analysis.
4.2 Numerical Feature Analysis

Numerical features were examined using descriptive statistics and class-wise mean comparisons.

Some notable patterns were observed:

- Age was highest for Type 2 Diabetes (mean: 54.61 years) and lowest for Neonatal Diabetes Mellitus (mean: 0.51 years).
- Blood Glucose Levels were highest for Wolfram Syndrome (mean: 249.10) and lowest for Prediabetic (mean: 112).
- BMI was highest for Type 2 Diabetes (mean: 31.97).
- Pulmonary Function was highest for CFRD (mean: 69.43).
- Birth Weight was highest for Gestational Diabetes (mean: 3506).

These differences indicated variation in numerical feature distributions across target classes.
Statistical Testing

The Kruskal-Wallis test was applied to examine differences in numerical feature distributions across the 13 target classes.

Age showed the highest reported effect size (η² = 0.8389), followed by:

- Blood Pressure: 0.7829
- Blood Glucose Levels: 0.7646
- Weight Gain During Pregnancy: 0.7416
- Cholesterol Levels: 0.7141
- The results indicated substantial differences in numerical feature distributions
- across target classes. These findings describe the dataset and do not establish
- causal relationships.
-  4.3 Correlation Analysis

Spearman's rank correlation was used to examine relationships among numerical features.

Some of the strongest positive correlations were:

- Age and Blood Pressure: 0.782
- Age and Waist Circumference: 0.776
- Age and Cholesterol Levels: 0.764
- Blood Pressure and Waist Circumference: 0.727
- Blood Pressure and Cholesterol Levels: 0.719

These correlations indicated potential redundancy among certain numerical predictors.

In contrast, Blood Glucose Levels showed relatively weak correlations with other numerical features, including:

- Insulin Levels: 0.077
- Blood Pressure: 0.046
- Age: 0.036
- No features were removed solely on the basis of correlation.
- Their contribution was further examined during model development and sensitivity analysis.
## 5. Machine Learning Methodology and Model Development

### 5.1 Baseline Model

A Decision Tree Classifier was initially used as a baseline model to establish a reference performance for the multiclass classification task.

Stratified 5-fold cross-validation was performed on the training dataset.

The baseline model achieved:

- Mean Macro-F1 Score: 0.8665
- Standard Deviation: 0.0022

The relatively low standard deviation across folds indicated consistent performance across the validation splits.

### 5.2 Decision Tree Depth Analysis

Different maximum depth values were evaluated to understand the effect of model complexity and overfitting.

Key observations:

- Shallow trees showed underfitting, with lower training and validation scores.
- Performance improved as the maximum depth increased.
- At depth 15, the validation Macro-F1 score was approximately 0.8792.
- At depth 20, the validation score improved to approximately 0.8879, with a larger generalization gap.
- An unrestricted tree achieved perfect training performance but lower validation performance, indicating overfitting.

This analysis demonstrated the importance of controlling model complexity.

5.3 Model Comparison

Three tree-based machine learning algorithms were compared using stratified 5-fold cross-validation on the training dataset.

| Model | Mean Macro-F1 | Standard Deviation |
|---|---:|---:|
| Random Forest | 0.9027 | 0.0019 |
| Extra Trees | 0.8836 | 0.0026 |
| Decision Tree | 0.8791 | 0.0021 |

Random Forest achieved the highest mean Macro-F1 score among the three models.
Based on this comparison, Random Forest was selected as the primary model 
for further hyperparameter optimization and final evaluation.

5.4 Hyperparameter Tuning

RandomizedSearchCV was used to optimize the Random Forest model.

The search evaluated 15 parameter combinations using 5-fold cross-validation, resulting in 75 model fits.

The following hyperparameters were explored:

- Number of estimators: 100, 200, 300
- Maximum depth: 10, 15, 20, None
- Minimum samples split: 2, 5, 10
- Minimum samples per leaf: 1, 2, 4

The best parameter combination was:

| Hyperparameter | Selected Value |
|---|---:|
| n_estimators | 300 |
| max_depth | 20 |
| min_samples_split | 10 |
| min_samples_leaf | 1 |

The best cross-validation Macro-F1 score was **0.9039**.
The optimized Random Forest model was then fitted on the complete
training dataset and evaluated on the held-out test dataset.

## 6. Final Model Evaluation

### 6.1 Test Set Performance

The optimized Random Forest model was evaluated
on the held-out test dataset containing 14,000 observations.

The following evaluation metrics were obtained:

| Metric | Score |
|---|---:|
| Accuracy | 0.9060 |
| Macro-F1 Score | 0.9050 |
| Weighted-F1 Score | 0.9048 |
| Balanced Accuracy | 0.9064 |

The model achieved approximately 90.5% Macro-F1,
indicating consistent classification performance
across the 13 target classes.

### 6.2 Classification Report

The class-wise test performance is summarized below.

| Target Class | Precision | Recall | F1-Score |
|---|---:|---:|---:|
| CFRD | 1.00 | 0.92 | 0.96 |
| Gestational Diabetes | 0.90 | 0.96 | 0.93 |
| LADA | 0.98 | 0.93 | 0.95 |
| MODY | 0.97 | 0.83 | 0.89 |
| NDM | 1.00 | 1.00 | 1.00 |
| Prediabetic | 0.96 | 1.00 | 0.98 |
| Secondary Diabetes | 0.80 | 0.79 | 0.79 |
| Steroid-Induced Diabetes | 0.81 | 0.85 | 0.83 |
| Type 1 Diabetes | 0.84 | 1.00 | 0.92 |
| Type 2 Diabetes | 0.93 | 0.69 | 0.79 |
| Type 3c Diabetes | 0.81 | 1.00 | 0.90 |
| Wolcott-Rallison Syndrome | 0.99 | 0.83 | 0.90 |
| Wolfram Syndrome | 0.85 | 1.00 | 0.92 |

### 6.3 Confusion Matrix Analysis

The confusion matrix was examined to identify
the most frequent classification errors.

Some notable misclassification patterns were:

- Type 2 Diabetes was predicted as Secondary Diabetes
  in 198 cases.
- MODY was predicted as Type 1 Diabetes
  in 192 cases.
- Wolcott-Rallison Syndrome was predicted as
  Wolfram Syndrome in 187 cases.
- Steroid-Induced Diabetes was predicted as
  Type 3c Diabetes in 119 cases.
- Type 2 Diabetes was predicted as
  Steroid-Induced Diabetes in 116 cases.

These errors highlight classes that were
more difficult for the model to distinguish
within this dataset.

## 7. Feature Importance and Sensitivity Analysis

### 7.1 Permutation Feature Importance

Permutation Feature Importance was used to evaluate
the contribution of individual features to model performance.

The analysis was performed on the held-out test set
using 5 repetitions.

| Feature | Mean Importance | Standard Deviation |
|---|---:|---:|
| Blood Glucose Levels | 0.3113 | 0.0044 |
| Age | 0.2876 | 0.0036 |
| Blood Pressure | 0.2120 | 0.0025 |
| BMI | 0.1728 | 0.0028 |
| Waist Circumference | 0.1346 | 0.0022 |
| Insulin Levels | 0.1308 | 0.0031 |
| Weight Gain During Pregnancy | 0.1096 | 0.0023 |
| Cholesterol Levels | 0.1081 | 0.0020 |
| Pulmonary Function | 0.1024 | 0.0017 |
| Digestive Enzyme Levels | 0.0730 | 0.0021 |
| Birth Weight | 0.0726 | 0.0010 |
| Neurological Assessments | 0.0187 | 0.0010 |
| Pancreatic Health | 0.0107 | 0.0005 |

Blood Glucose Levels and Age showed the highest
permutation importance.

The importance values represent the mean decrease
in Macro-F1 score after feature permutation.
They are not percentages or causal contributions.

### 7.2 Sensitivity Analysis

Sensitivity analysis was conducted to examine
the effect of removing selected features.

The optimized Random Forest model was evaluated
using 5-fold cross-validation on the training set.

| Feature Set | Mean Macro-F1 | Standard Deviation |
|---|---:|---:|
| All 13 Features | 0.9039 | 0.0019 |
| Without Blood Glucose Levels | 0.8655 | 0.0026 |
| Without Age | 0.8651 | 0.0029 |
| Without Age and Blood Glucose Levels | 0.8094 | 0.0034 |

Removing either Age or Blood Glucose Levels
reduced model performance.

Removing both features caused a larger reduction
in Macro-F1 score.

This indicates that both features played
an important role in the model's predictive performance.

## 8. Limitations and Future Scope

### 8.1 Limitations

- The analysis was conducted using a single
  Kaggle dataset.
- The modelling pipeline primarily used
  numerical predictor features.
- Categorical features were not included
  in the primary model.
- External validation on an independent dataset
  was not performed.
- The observed statistical relationships
  do not establish causal effects.
- The results should not be interpreted
  as clinical diagnostic evidence.

### 8.2 Future Scope

- Explore the contribution of categorical features
  using suitable encoding techniques.
- Evaluate additional machine learning algorithms.
- Investigate feature interactions and
  model interpretability.
- Perform external validation using
  independent datasets.
- Examine class-specific errors in greater detail.

## 9. Conclusion

This project developed a multiclass classification
pipeline for predicting 13 diabetes-related categories
using numerical features from a Kaggle dataset.

Statistical analysis was performed to examine
feature distributions, associations, and correlations.

Multiple tree-based algorithms were compared.
Random Forest achieved the best performance
among the evaluated models.

After hyperparameter tuning, the final model
achieved a test Macro-F1 score of approximately 0.905
and an accuracy of 0.906.

Permutation importance and sensitivity analysis
identified Blood Glucose Levels and Age
as important predictors in this dataset.

Overall, the project demonstrates the application
of statistical analysis, machine learning,
model optimization, and evaluation techniques
for a multiclass classification problem.

The findings are limited to the dataset used
and do not establish clinical diagnostic validity.
