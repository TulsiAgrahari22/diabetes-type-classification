import kagglehub

# Download latest version
path = kagglehub.dataset_download("ankitbatra1210/diabetes-dataset")

print("Path to dataset files:", path)
import os

path = "/kaggle/input/datasets/ankitbatra1210/diabetes-dataset"

for file in os.listdir(path):
    print(file)
  import pandas as pd

df = pd.read_csv(path + "/diabetes_dataset00.csv")

display(df.head(10))
print("Dataset Shape:", df.shape)

print("\nFirst 5 Records:")
display(df.head())

print("\nDataset Information:")
df.info()
# Number of unique classes
print("Total Classes:", df['Target'].nunique())

# Frequency of each class
print("\nClass Distribution:")
print(df['Target'].value_counts())

# Percentage distribution
print("\nClass Percentage:")
print(
    (df['Target'].value_counts(normalize=True) * 100).round(2)
)
print("Exact Duplicate Rows:", df.duplicated().sum())

print(
    "Duplicate Feature Rows:",
    df.drop(columns=['Target']).duplicated().sum()
)
# Select numerical columns
numerical_df = df.select_dtypes(include='number')

# Statistical summary
display(numerical_df.describe().T)
# Identify categorical columns
categorical_cols = df.select_dtypes(
    include=['object']
).columns.drop('Target')

# Inspect every categorical feature
for col in categorical_cols:

    print("\n" + "="*50)
    print("Column:", col)

    print("Unique Categories:", df[col].nunique())

    print("\nCategory Frequency:")
    print(df[col].value_counts(dropna=False))
  # Check missing values
missing_values = df.isnull().sum()

print("Missing Values in Each Column:")
print(missing_values)

print("\nTotal Missing Values:", missing_values.sum())
# Check blank or empty string values
blank_values = df.select_dtypes(
    include='object'
).apply(lambda col: col.str.strip().eq('').sum())

print("Blank Values in Each Categorical Column:")
print(blank_values)

print("\nTotal Blank Values:", blank_values.sum())
# Numerical columns
numerical_cols = df.select_dtypes(
    include='number'
).columns.tolist()

# Neurological Assessments is a discrete score, so inspect separately
numerical_cols.remove('Neurological Assessments')

outlier_summary = []

for col in numerical_cols:

    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)

    IQR = Q3 - Q1

    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR

    outliers = df[
        (df[col] < lower_bound) |
        (df[col] > upper_bound)
    ]

    outlier_summary.append({
        'Feature': col,
        'Lower Bound': round(lower_bound, 2),
        'Upper Bound': round(upper_bound, 2),
        'Outlier Count': len(outliers),
        'Outlier Percentage': round(
            len(outliers) / len(df) * 100, 2
        )
    })

outlier_df = pd.DataFrame(outlier_summary)

display(outlier_df)
features = ['Waist Circumference', 'Pulmonary Function']

for col in features:

    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1

    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR

    lower_outliers = df.loc[df[col] < lower, col]
    upper_outliers = df.loc[df[col] > upper, col]

    print("\nFeature:", col)
    print("Minimum:", df[col].min())
    print("Maximum:", df[col].max())

    print("Below Lower Bound:", len(lower_outliers))
    print("Above Upper Bound:", len(upper_outliers))

    print("\nLowest Unusual Values:")
    print(lower_outliers.value_counts().sort_index().head(10))

    print("\nHighest Unusual Values:")
    print(upper_outliers.value_counts().sort_index().tail(10))
  import matplotlib.pyplot as plt

features = ['Waist Circumference', 'Pulmonary Function']

for col in features:
    plt.figure(figsize=(9, 3))

    plt.boxplot(df[col], vert=False)

    plt.title(f'Boxplot of {col}')
    plt.xlabel(col)

    plt.show()
  import matplotlib.pyplot as plt

# Select all numerical columns
num_cols = df.select_dtypes(include='number').columns

# Plot histograms
df[num_cols].hist(
    bins=20,
    figsize=(16, 12),
    edgecolor='black'
)

plt.suptitle(
    "Distribution of Numerical Features",
    fontsize=16
)

plt.tight_layout()
plt.show()
import matplotlib.pyplot as plt
import seaborn as sns

features = [
    'Age',
    'BMI',
    'Insulin Levels',
    'Blood Glucose Levels'
]

fig, axes = plt.subplots(2, 2, figsize=(18, 12))

for feature, ax in zip(features, axes.flatten()):

    sns.boxplot(
        data=df,
        x='Target',
        y=feature,
        ax=ax,
        showfliers=False
    )

    ax.set_title(f'{feature} vs Diabetes Category')
    ax.tick_params(axis='x', rotation=75)

plt.tight_layout()
plt.show()
features = [
    'Autoantibodies',
    'Genetic Markers',
    'Genetic Testing',
    'Steroid Use History',
    'Cystic Fibrosis Diagnosis'
]

for col in features:

    print("\n" + "=" * 60)
    print("Feature:", col)

    result = pd.crosstab(
        df['Target'],
        df[col],
        normalize='index'
    ) * 100

    display(result.round(2))
  features = [
    'Environmental Factors',
    'Physical Activity',
    'Dietary Habits',
    'Ethnicity',
    'Socioeconomic Factors',
    'Smoking Status',
    'Alcohol Consumption'
]

for col in features:

    print("\n" + "=" * 60)
    print("Feature:", col)

    result = pd.crosstab(
        df['Target'],
        df[col],
        normalize='index'
    ) * 100

    display(result.round(2))
  features = [
    'Family History',
    'Glucose Tolerance Test',
    'History of PCOS',
    'Previous Gestational Diabetes',
    'Pregnancy History',
    'Liver Function Tests',
    'Urine Test',
    'Early Onset Symptoms'
]

for col in features:

    print("\n" + "=" * 60)
    print("Feature:", col)

    result = pd.crosstab(
        df['Target'],
        df[col],
        normalize='index'
    ) * 100

    display(result.round(2))
  numerical_cols = df.select_dtypes(include=['int64', 'float64']).columns

numerical_cols = numerical_cols.drop(
    'Target', errors='ignore'
)

for col in numerical_cols:

    print("\n" + "=" * 60)
    print("Feature:", col)

    result = df.groupby('Target')[col].agg(
        ['mean', 'std', 'median', 'min', 'max']
    )

    display(result.round(2))
  features = [
    'Family History',
    'Glucose Tolerance Test',
    'History of PCOS',
    'Previous Gestational Diabetes',
    'Pregnancy History',
    'Liver Function Tests',
    'Urine Test',
    'Early Onset Symptoms'
]

for col in features:
    print("\n" + "=" * 60)
    print("Feature:", col)
    result = pd.crosstab(
        df['Target'],
        df[col],
        normalize='index'
    ) * 100
    display(result.round(2))
  import pandas as pd
import numpy as np
from scipy.stats import chi2_contingency

categorical_cols = df.select_dtypes(include=['object', 'category']).columns
categorical_cols = categorical_cols.drop('Target', errors='ignore')

results = []

for col in categorical_cols:
    table = pd.crosstab(df['Target'], df[col])

    chi2, p, dof, expected = chi2_contingency(table)

    n = table.sum().sum()
    r, k = table.shape

    cramers_v = np.sqrt(
        chi2 / (n * min(r - 1, k - 1))
    )

    results.append({
        'Feature': col,
        'Chi_Square': chi2,
        'P_Value': p,
        'Cramers_V': cramers_v
    })

association_df = pd.DataFrame(results)

display(
    association_df.sort_values(
        by='Cramers_V',
        ascending=False
    ).round(5)
)
from scipy.stats import kruskal
import numpy as np
import pandas as pd

numerical_cols = df.select_dtypes(
    include=['int64', 'float64']
).columns.drop('Target', errors='ignore')

results = []

for col in numerical_cols:

    groups = [
        group[col].values
        for _, group in df.groupby('Target')
    ]

    # Kruskal-Wallis test
    h_stat, p_value = kruskal(*groups)

    # Eta-squared calculation
    overall_mean = df[col].mean()

    ss_between = sum(
        len(group) * (group.mean() - overall_mean) ** 2
        for group in groups
    )

    ss_total = ((df[col] - overall_mean) ** 2).sum()

    eta_squared = ss_between / ss_total

    results.append({
        'Feature': col,
        'Kruskal_H': h_stat,
        'P_Value': p_value,
        'Eta_Squared': eta_squared
    })

numerical_association = pd.DataFrame(results)

display(
    numerical_association.sort_values(
        by='Eta_Squared',
        ascending=False
    ).round(5)
)
import numpy as np
import pandas as pd

numerical_cols = df.select_dtypes(
    include=['int64', 'float64']
).columns.drop('Target', errors='ignore')

corr_matrix = df[numerical_cols].corr(method='spearman')

# Upper triangle to avoid duplicate pairs
upper = corr_matrix.where(
    np.triu(np.ones(corr_matrix.shape), k=1).astype(bool)
)

high_corr = (
    upper.stack()
    .reset_index()
)

high_corr.columns = ['Feature_1', 'Feature_2', 'Correlation']

high_corr['Abs_Correlation'] = high_corr['Correlation'].abs()

high_corr = high_corr.sort_values(
    'Abs_Correlation',
    ascending=False
)

display(high_corr.round(3))
import matplotlib.pyplot as plt
import seaborn as sns

plt.figure(figsize=(12, 9))

sns.heatmap(
    corr_matrix,
    annot=True,
    cmap='coolwarm',
    fmt='.2f',
    center=0
)

plt.title('Spearman Correlation Heatmap')
plt.tight_layout()
plt.show()
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score

# Separate target and numerical features
y = df['Target']

numerical_cols = df.select_dtypes(
    include=['int64', 'float64']
).columns.drop('Target', errors='ignore')

# 5-fold stratified cross-validation
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

results = []

# Test one numerical feature at a time
for col in numerical_cols:

    X_single = df[[col]]

    model = DecisionTreeClassifier(
        random_state=42
    )

    scores = cross_val_score(
        model,
        X_single,
        y,
        cv=cv,
        scoring='f1_macro',
        n_jobs=-1
    )

    results.append({
        'Feature': col,
        'Mean_Macro_F1': scores.mean(),
        'Std_Macro_F1': scores.std()
    })

# Display results
results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by='Mean_Macro_F1',
    ascending=False
).reset_index(drop=True)

display(results_df.round(4))
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score

X_num = df[numerical_cols]
y = df['Target']

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

model = DecisionTreeClassifier(
    random_state=42
)

scores = cross_val_score(
    model,
    X_num,
    y,
    cv=cv,
    scoring='f1_macro',
    n_jobs=-1
)

print("Fold Scores:", scores)
print("Mean Macro-F1:", scores.mean())
print("Standard Deviation:", scores.std())
from sklearn.model_selection import cross_val_predict
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt

# Generate out-of-fold predictions
y_pred = cross_val_predict(
    model,
    X_num,
    y,
    cv=cv,
    n_jobs=-1
)

# Class-wise performance
print(classification_report(
    y,
    y_pred,
    zero_division=0
))

import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix

# Get actual class labels
class_labels = sorted(y.unique())

# Generate confusion matrix
cm = confusion_matrix(
    y,
    y_pred,
    labels=class_labels
)

plt.figure(figsize=(15, 12))

sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues',
    xticklabels=class_labels,
    yticklabels=class_labels
)

plt.xlabel('Predicted Class')
plt.ylabel('Actual Class')
plt.title('5-Fold Cross-Validated Confusion Matrix')

plt.xticks(rotation=90)
plt.yticks(rotation=0)
plt.tight_layout()
plt.show()

import pandas as pd

# Separate NDM and non-NDM observations
df['NDM_Flag'] = (
    df['Target'] == 'Neonatal Diabetes Mellitus (NDM)'
)

# Compare age statistics
age_comparison = df.groupby('NDM_Flag')['Age'].describe()

display(age_comparison)

# Check exact age distribution
print("Age distribution for NDM:")
display(
    df.loc[df['NDM_Flag'], 'Age'].value_counts().sort_index()
)

print("Age distribution for other classes:")
display(
    df.loc[~df['NDM_Flag'], 'Age'].value_counts().sort_index()
)

# Check how many observations aged 0-1 belong to NDM
age_check = pd.crosstab(
    df['Age'].between(0, 1),
    df['Target']
)

display(age_check)
from sklearn.metrics import classification_report, confusion_matrix

# Actual NDM labels
y_true = (
    df['Target'] == 'Neonatal Diabetes Mellitus (NDM)'
)

# Prediction using age alone
y_age = df['Age'] <= 1

print("Confusion Matrix:")
print(confusion_matrix(y_true, y_age))

print("\nClassification Report:")
print(
    classification_report(
        y_true,
        y_age,
        target_names=['Other Classes', 'NDM']
    )
)
# Keep only observations with Age <= 1
young_df = df[df['Age'] <= 1].copy()

# Check target distribution
print("Target distribution for Age <= 1:")
display(young_df['Target'].value_counts())

# Compare numerical features between the two classes
comparison = (
    young_df.groupby('Target')[numerical_cols.drop('Age')]
    .agg(['mean', 'std', 'median', 'min', 'max'])
    .round(2)
)

display(comparison)
import numpy as np
import pandas as pd

# Calculate feature separation between NDM and Wolcott-Rallison
group1 = young_df[
    young_df['Target'] == 'Neonatal Diabetes Mellitus (NDM)'
]

group2 = young_df[
    young_df['Target'] == 'Wolcott-Rallison Syndrome'
]

results = []

for col in numerical_cols.drop('Age'):

    mean1 = group1[col].mean()
    mean2 = group2[col].mean()

    std1 = group1[col].std()
    std2 = group2[col].std()

    n1 = len(group1)
    n2 = len(group2)

    pooled_std = np.sqrt(
        ((n1 - 1) * std1**2 + (n2 - 1) * std2**2)
        / (n1 + n2 - 2)
    )

    cohens_d = (mean1 - mean2) / pooled_std

    results.append({
        'Feature': col,
        'NDM_Mean': mean1,
        'Wolcott_Mean': mean2,
        'Cohens_d': cohens_d,
        'Abs_Cohens_d': abs(cohens_d)
    })

separation_df = pd.DataFrame(results)

separation_df = separation_df.sort_values(
    'Abs_Cohens_d',
    ascending=False
)

display(separation_df.round(3))
from sklearn.tree import DecisionTreeClassifier, export_text

# Fit the baseline model on the complete dataset
# Diagnostic only, not final performance evaluation
diagnostic_tree = DecisionTreeClassifier(random_state=42)

diagnostic_tree.fit(X_num, y)

# Display top decision rules
tree_rules = export_text(
    diagnostic_tree,
    feature_names=list(X_num.columns),
    max_depth=4
)

print(tree_rules)

from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import cross_validate

# Baseline decision tree
model = DecisionTreeClassifier(
    random_state=42
)

# Evaluate training and validation performance
results = cross_validate(
    model,
    X_num,
    y,
    cv=cv,
    scoring='f1_macro',
    return_train_score=True,
    n_jobs=-1
)

print("Training Fold Scores:", results['train_score'])
print("Validation Fold Scores:", results['test_score'])

print("\nMean Training Macro-F1:",
      results['train_score'].mean())

print("Mean Validation Macro-F1:",
      results['test_score'].mean())
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import cross_validate

depth_values = [3, 5, 7, 10, 15, 20, None]

depth_results = []

for depth in depth_values:

    model = DecisionTreeClassifier(
        max_depth=depth,
        random_state=42
    )

    scores = cross_validate(
        model,
        X_num,
        y,
        cv=cv,
        scoring='f1_macro',
        return_train_score=True,
        n_jobs=-1
    )

    depth_results.append({
        'Max_Depth': depth,
        'Train_Macro_F1': scores['train_score'].mean(),
        'Validation_Macro_F1': scores['test_score'].mean(),
        'Generalization_Gap': (
            scores['train_score'].mean()
            - scores['test_score'].mean()
        )
    })

depth_df = pd.DataFrame(depth_results)

display(depth_df.round(4))

from sklearn.tree import DecisionTreeClassifier

for depth in [15, 20]:
    model = DecisionTreeClassifier(
        max_depth=depth,
        random_state=42
    )

    model.fit(X_num, y)

    print(f"Max Depth: {depth}")
    print("Actual Depth:", model.get_depth())
    print("Number of Leaves:", model.get_n_leaves())
    print("Total Nodes:", model.tree_.node_count)
    print("-" * 35)

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X_num,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("Training features:", X_train.shape)
print("Testing features:", X_test.shape)

print("\nTraining target distribution:")
print(y_train.value_counts(normalize=True).round(3))

print("\nTesting target distribution:")
print(y_test.value_counts(normalize=True).round(3)) 

from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.model_selection import cross_val_score

models = {
    "Decision Tree": DecisionTreeClassifier(
        max_depth=15,
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        n_jobs=-1
    ),

    "Extra Trees": ExtraTreesClassifier(
        n_estimators=200,
        random_state=42,
        n_jobs=-1
    )
}

model_results = []

for name, model in models.items():

    scores = cross_val_score(
        model,
        X_train,
        y_train,
        cv=cv,
        scoring="f1_macro",
        n_jobs=-1
    )

    model_results.append({
        "Model": name,
        "Mean_Macro_F1": scores.mean(),
        "Std_Macro_F1": scores.std()
    })

results_df = pd.DataFrame(model_results)

display(
    results_df.sort_values(
        by="Mean_Macro_F1",
        ascending=False
    ).round(4)
)
rf_model = RandomForestClassifier(
    n_estimators=200,
    random_state=42,
    n_jobs=1
)

rf_scores = cross_val_score(
    rf_model,
    X_train,
    y_train,
    cv=cv,
    scoring="f1_macro",
    n_jobs=1
)

print("Fold Scores:", rf_scores)
print("Mean Macro-F1:", rf_scores.mean())
print("Standard Deviation:", rf_scores.std())
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import RandomizedSearchCV

rf = RandomForestClassifier(
    random_state=42,
    n_jobs=1
)

param_grid = {
    'n_estimators': [100, 200, 300],
    'max_depth': [10, 15, 20, None],
    'min_samples_split': [2, 5, 10],
    'min_samples_leaf': [1, 2, 4]
}

random_search = RandomizedSearchCV(
    estimator=rf,
    param_distributions=param_grid,
    n_iter=15,
    scoring='f1_macro',
    cv=cv,
    random_state=42,
    n_jobs=1,
    verbose=1
)

random_search.fit(X_train, y_train)

print("Best Parameters:", random_search.best_params_)
print("Best CV Macro-F1:", random_search.best_score_)

best_rf_model = random_search.best_estimator_

best_rf_model.fit(X_train, y_train)

print("Tuned Random Forest trained successfully.")

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
    balanced_accuracy_score
)

y_pred = best_rf_model.predict(X_test)

print("Test Accuracy:",
      accuracy_score(y_test, y_pred))

print("Test Macro-F1:",
      f1_score(y_test, y_pred, average='macro'))

print("Test Weighted-F1:",
      f1_score(y_test, y_pred, average='weighted'))

print("Balanced Accuracy:",
      balanced_accuracy_score(y_test, y_pred))

print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))

import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix

labels = best_rf_model.classes_

cm = confusion_matrix(
    y_test,
    y_pred,
    labels=labels
)

plt.figure(figsize=(15, 12))

sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues',
    xticklabels=labels,
    yticklabels=labels
)

plt.xlabel("Predicted Class")
plt.ylabel("Actual Class")
plt.title("Random Forest - Test Confusion Matrix")
plt.xticks(rotation=90)
plt.yticks(rotation=0)
plt.tight_layout()
plt.show()

from sklearn.inspection import permutation_importance
import pandas as pd

perm_result = permutation_importance(
    best_rf_model,
    X_test,
    y_test,
    scoring='f1_macro',
    n_repeats=5,
    random_state=42,
    n_jobs=1
)

importance_df = pd.DataFrame({
    'Feature': X_test.columns,
    'Importance_Mean': perm_result.importances_mean,
    'Importance_Std': perm_result.importances_std
})

importance_df = importance_df.sort_values(
    by='Importance_Mean',
    ascending=False
)

display(importance_df.round(4))
import matplotlib.pyplot as plt
import seaborn as sns

plt.figure(figsize=(10, 7))

sns.barplot(
    data=importance_df,
    x='Importance_Mean',
    y='Feature'
)

plt.title("Random Forest - Permutation Feature Importance")
plt.xlabel("Mean Decrease in Macro-F1")
plt.ylabel("Features")

plt.tight_layout()
plt.show()
import pandas as pd
import numpy as np

error_pairs = []

for i, actual_class in enumerate(labels):
    for j, predicted_class in enumerate(labels):

        if i != j and cm[i, j] > 0:
            error_pairs.append({
                'Actual_Class': actual_class,
                'Predicted_Class': predicted_class,
                'Misclassified_Count': cm[i, j]
            })

error_df = pd.DataFrame(error_pairs)

error_df = error_df.sort_values(
    by='Misclassified_Count',
    ascending=False
)

display(error_df.head(15))

from sklearn.model_selection import cross_val_score
from sklearn.base import clone
import pandas as pd

feature_sets = {
    "All Features": [],
    "Without Age": ["Age"],
    "Without Blood Glucose": ["Blood Glucose Levels"],
    "Without Age and Glucose": [
        "Age",
        "Blood Glucose Levels"
    ]
}

sensitivity_results = []

for experiment, drop_features in feature_sets.items():

    X_exp = X_train.drop(columns=drop_features)

    model = clone(best_rf_model)

    scores = cross_val_score(
        model,
        X_exp,
        y_train,
        cv=cv,
        scoring="f1_macro",
        n_jobs=1
    )

    sensitivity_results.append({
        "Experiment": experiment,
        "Features_Used": X_exp.shape[1],
        "Mean_Macro_F1": scores.mean(),
        "Std_Macro_F1": scores.std()
    })

sensitivity_df = pd.DataFrame(sensitivity_results)

display(
    sensitivity_df.sort_values(
        by="Mean_Macro_F1",
        ascending=False
    ).round(4)
)
