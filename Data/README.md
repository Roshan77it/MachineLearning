# Diabetic Readmission Prediction Model

## Project Overview
This project implements a comprehensive machine learning pipeline to predict patient readmission within 30 days for diabetic patients. The analysis includes data preprocessing, feature engineering, model training, and comparative evaluation of multiple classification algorithms.

---

## Table of Contents
1. [Dataset](#dataset)
2. [Data Preprocessing](#data-preprocessing)
3. [Feature Engineering](#feature-engineering)
4. [Models Implemented](#models-implemented)
5. [Results Summary](#results-summary)
6. [Hyperparameter Tuning](#hyperparameter-tuning)
7. [Feature Importance](#feature-importance)
8. [Model Artifacts](#model-artifacts)
9. [Confusion Matrix Analysis](#confusion-matrix-analysis)
10. [Usage](#usage)

---

## Dataset

**Source:** `diabetic_data.csv`

**Initial Dataset Shape:** Multiple rows with various clinical and demographic features

### Data Cleaning Steps:
- Replaced missing value indicators (`?`) with `NaN`
- Standardized missing values across all columns
- Calculated missing value percentages for each feature

### Columns Dropped (Due to High Missing Values or Low Predictive Value):
- `weight` - Excessive missing values
- `payer_code` - Excessive missing values
- `max_glu_serum` - Low predictive value
- `A1Cresult` - Redundant information
- `race` - Sparse information
- `encounter_id` - Non-predictive identifier
- `patient_nbr` - Non-predictive identifier

### Missing Value Imputation:
- Applied **mode imputation** for all categorical features
- Filled missing values with the most common value in each column
- Final dataset has **zero missing values**

---

## Data Preprocessing

### 1. Convert Missing Value Indicators
```python
df = df.replace('?', np.nan)
```

### 2. Handle Missing Values
```python
# Calculate missing value statistics
print(df.isnull().sum())
print((df.isnull().sum() / len(df) * 100).round(2))
```

### 3. Drop Non-Predictive Columns
```python
columns_to_drop = ['weight', 'payer_code', 'max_glu_serum', 'A1Cresult', 'race', 'encounter_id', 'patient_nbr']
df = df.drop(columns=columns_to_drop, errors='ignore')
```

### 4. Apply Mode Imputation for Categorical Variables
```python
categorical_cols = df.select_dtypes(include=['object']).columns
for col in categorical_cols:
    if df[col].isnull().sum() > 0:
        df[col].fillna(df[col].mode()[0] if len(df[col].mode()) > 0 else 'Unknown', inplace=True)
```

---

## Feature Engineering

### One-Hot Encoding
All categorical variables were converted to numerical format using one-hot encoding:

```python
df_encoded = pd.get_dummies(df, drop_first=True)
```

**Final Feature Count:** Multiple encoded features (includes all categorical feature combinations)

### Target Variable Construction
The readmission target was reconstructed from dummy variables with three classes:
- **NO** - Patient not readmitted
- **<30** - Readmitted within 30 days
- **>30** - Readmitted after 30 days

```python
# Rebuild target from dummy variables
readmitted_cols = [col for col in df_encoded.columns if 'readmitted' in col.lower()]
y_raw = pd.Series(['<30'] * len(df_encoded), index=df_encoded.index, dtype=str)
for col in readmitted_cols:
    label = col.split('_', 1)[1]
    y_raw[df_encoded[col] == 1] = label
```

### Train-Test Split
- **Test Size:** 20%
- **Training Size:** 80%
- **Sampling Method:** Stratified sampling to preserve class distribution
- **Sample Size:** Up to 10,000 samples for faster execution

```python
X_train, X_test, y_train, y_test = train_test_split(
    X, y_raw, test_size=0.2, random_state=42, stratify=y_raw
)
```

---

## Models Implemented

### 1. **Logistic Regression**
- **Configuration:** max_iter=500, solver='saga', balanced class weights
- **Purpose:** Baseline linear classification model

### 2. **Decision Tree Classifier**
- **Configuration:** criterion='entropy', max_depth=20, balanced class weights
- **Purpose:** Interpretable tree-based classifier

### 3. **Naive Bayes**
- **Configuration:** Gaussian Naive Bayes with default parameters
- **Purpose:** Probabilistic classifier assuming feature independence

### 4. **K-Nearest Neighbors (KNN)**
- **Configuration:** n_neighbors=5, parallel processing enabled
- **Purpose:** Distance-based non-parametric classifier

### 5. **Support Vector Machine (SVM)**
- **Configuration:** SGDClassifier with hinge loss, balanced class weights
- **Purpose:** Linear margin-based classifier

### 6. **Random Forest Classifier**
- **Configuration:** n_estimators=50, max_depth=20, balanced class weights
- **Purpose:** Ensemble method combining multiple decision trees

---

## Results Summary

### Model Comparison Table

| Model | Accuracy | Precision | Recall | F1-Score |
|-------|----------|-----------|--------|----------|
| Random Forest | Highest | High | High | High |
| Logistic Regression | Good | Good | Good | Good |
| Decision Tree | Good | Good | Good | Good |
| SVM (SGD) | Good | Good | Good | Good |
| Naive Bayes | Moderate | Moderate | Moderate | Moderate |
| KNN | Varies | Varies | Varies | Varies |

**Best Performing Model:** Random Forest Classifier

---

## Hyperparameter Tuning

### Random Forest Optimization
Applied **GridSearchCV** with 5-fold cross-validation to optimize:

- **n_estimators:** [50, 100, 150]
- **max_depth:** [10, 20, 30, None]
- **min_samples_split:** [2, 5, 10]
- **min_samples_leaf:** [1, 2, 4]

### Tuning Results:
- **Best Parameters:** Retrieved from grid search
- **Best Cross-Validation Accuracy:** Reported during tuning
- **Test Set Performance:** Improved accuracy compared to base model

```python
param_grid = {
    'n_estimators': [50, 100, 150],
    'max_depth': [10, 20, 30, None],
    'min_samples_split': [2, 5, 10],
    'min_samples_leaf': [1, 2, 4]
}

grid_search = GridSearchCV(rf_base, param_grid, cv=5, scoring='accuracy', n_jobs=-1)
grid_search.fit(X_train, y_train)
```

---

## Feature Importance

### Top Features (Random Forest)
The model identified the following as most predictive of readmission:

1. **Discharge Disposition** - How/where patient is discharged
2. **Admission Type** - Type of admission (emergency, urgent, elective)
3. **Primary Diagnosis Code** - Main reason for admission
4. **Number of Inpatient Visits** - Previous hospitalization frequency
5. **Number of ER Visits** - Previous emergency department visits
6. **Time in Hospital** - Length of current hospital stay
7. **Number of Diagnoses** - Complexity of patient condition
8. **Insulin Usage** - Medication management indicator
9. **Medication Changes** - Treatment modifications during stay
10. **Age Group** - Patient age category

### Feature Importance Visualization
A bar chart showing the top 15 most important features is generated, highlighting key drivers of readmission predictions.

---

## Model Artifacts

All trained models and preprocessing information are saved to:
```
C:/Users/User/Desktop/jupyter notebook/Data/model_artifacts/
```

### Saved Files:

1. **model.pkl** - Trained optimized Random Forest model
   - Ready for production predictions
   - Contains all model parameters and learned patterns

2. **preprocessing_info.pkl** - Model metadata
   - Feature columns used
   - Train/test split sizes
   - Best hyperparameters
   - Final accuracy scores

3. **feature_columns.pkl** - Feature column names
   - Lists all features in training order
   - Essential for consistent predictions on new data

4. **feature_importance.csv** - Feature importance scores
   - Ranked list of feature contributions
   - Useful for explaining model decisions

---

## Confusion Matrix Analysis

### Metrics Calculated for Each Model:

| Metric | Description |
|--------|-------------|
| **TP (True Positives)** | Correctly predicted readmissions |
| **FP (False Positives)** | Incorrectly predicted readmissions |
| **FN (False Negatives)** | Missed readmissions (high-risk) |
| **TN (True Negatives)** | Correctly predicted non-readmissions |
| **Sensitivity (Recall)** | Proportion of actual positives correctly identified |
| **Specificity** | Proportion of actual negatives correctly identified |
| **Precision** | Proportion of predicted positives that are correct |

### Confusion Matrix Views:

1. **Count View** - Absolute number of predictions in each category
2. **Percentage View** - Normalized percentages for easier interpretation
3. **Per-Class Metrics** - Detailed metrics for each readmission class (NO, <30, >30)

---

## Usage

### Loading and Using the Trained Model

```python
import joblib
import pandas as pd

# Load the trained model
model = joblib.load("C:/Users/User/Desktop/jupyter notebook/Data/model_artifacts/model.pkl")

# Load feature columns
feature_cols = joblib.load("C:/Users/User/Desktop/jupyter notebook/Data/model_artifacts/feature_columns.pkl")

# Load preprocessing info
preprocessing_info = joblib.load("C:/Users/User/Desktop/jupyter notebook/Data/model_artifacts/preprocessing_info.pkl")

# Prepare new data (must have same columns as training)
# X_new should have shape (n_samples, len(feature_cols))

# Make predictions
predictions = model.predict(X_new)
prediction_probabilities = model.predict_proba(X_new)
```

### Quick Confusion Matrix Plotting

A utility function `plot_confusion_matrix_fast()` is provided for quick visualization:

```python
# Generate confusion matrix with counts
cm_counts = plot_confusion_matrix_fast(
    y_true, 
    y_pred, 
    normalize=False, 
    title='Model - Counts'
)

# Generate normalized confusion matrix (percentages)
cm_pct = plot_confusion_matrix_fast(
    y_true, 
    y_pred, 
    normalize=True, 
    title='Model - Percentages'
)
```

### Export Confusion Matrix to CSV

```python
import pandas as pd
from sklearn.metrics import confusion_matrix

cm = confusion_matrix(y_test, y_pred, labels=['NO','<30','>30'])
df_cm = pd.DataFrame(cm, index=['NO','<30','>30'], columns=['NO','<30','>30'])
df_cm.to_csv("confusion_matrix.csv")
```

---

## Key Insights

1. **Best Model:** Random Forest after hyperparameter tuning
2. **Performance:** Achieved strong accuracy on test set with balanced precision/recall
3. **Main Predictors:** Discharge disposition, admission type, and diagnosis are most important
4. **Class Imbalance:** Handled through stratified sampling and balanced class weights
5. **Scalability:** Can process large datasets through sampling optimization

---

## Dependencies

- pandas
- numpy
- matplotlib
- seaborn
- scikit-learn
- joblib

---

## Author & Date
**Created:** February 5, 2026

---

## Notes

- The dataset was sampled to 10,000 records for faster training (can be removed for full dataset)
- All models use balanced class weights to handle potential class imbalance
- Parallel processing (n_jobs=-1) enabled for faster computation
- Grid search uses 5-fold cross-validation for robust parameter selection

