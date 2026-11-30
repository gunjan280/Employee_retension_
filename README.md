# Employee Attrition Prediction Using Deep Learning Techniques

## Project Overview

This project develops and evaluates machine learning and deep learning models for employee attrition prediction using the IBM HR Employee Attrition dataset.

The objective is to predict whether an employee is likely to leave the organization based on employee-related information. The project compares multiple predictive models and evaluates their performance using repeated stratified cross-validation.

The notebook also includes leakage-testing procedures to examine whether the evaluation process follows appropriate machine learning practices.

## Project Structure

The project is implemented in a single Jupyter Notebook / Google Colab `.ipynb` file.

The notebook is organized as follows:

| Notebook Cells | Description |
|---|---|
| Cell 1 | Imports required libraries and dependencies |
| Cell 2 | Data preparation, feature engineering, model configuration, and model creation |
| Cell 3 | Model training, repeated cross-validation, prediction, evaluation, and saving model artifacts |
| Further cells | Leakage testing, validation checks, fold metadata inspection, and leakage audit reporting |

## Models Implemented

The notebook evaluates the following models:

- TabPFN
- RealMLP
- TabM
- CatBoost
- Logistic Regression
- Mean Ensemble
- Weighted Ensemble

The models are compared using multiple classification and probability-quality metrics.

## Dataset

The project uses the IBM HR Employee Attrition dataset.

The dataset contains employee-related attributes and the target variable:

- `Attrition`: Indicates whether an employee left the organization.
- `EmployeeNumber`: Employee identifier used for employee-level identification and lookup.

`EmployeeNumber` is excluded from the predictive feature set and is not used as a model input.

## Feature Engineering

The project uses original HR attributes along with engineered features derived from employee-related variables.

The engineered features include:

- Income per year of experience
- Tenure ratio
- Promotion gap ratio
- Manager tenure ratio
- Companies worked per year of experience
- Mean employee satisfaction
- Overtime indicator
- Long commute indicator

The final model feature schema contains 38 predictor features.

## Model Evaluation

The models are evaluated using **5-fold stratified cross-validation repeated twice**, resulting in 10 outer evaluation folds.

The evaluation includes:

- ROC-AUC
- PR-AUC
- Accuracy
- Balanced Accuracy
- Precision
- Recall
- F1-score
- Matthews Correlation Coefficient (MCC)
- Brier Score
- Classification threshold

The notebook reports pooled out-of-fold metrics and fold-level performance summaries.

## Leakage Testing and Validation

The later notebook cells contain leakage-testing code that checks the saved model artifacts and cross-validation metadata.

The audit includes the following checks:

1. Feature-selection procedure review
2. Oversampling placement review
3. Threshold and ensemble-weight selection review
4. Outer-fold train/test index overlap
5. Exclusion of `EmployeeNumber` and `Attrition` from model features
6. Inspection of saved model feature schemas
7. Inspection of saved fold metadata

The audit generates a CSV report containing the check name, status, and supporting evidence.

### Current Leakage Audit Summary

The current audit reported:

- 103 PASS checks
- 5 WARNING checks
- 0 FAIL checks

The saved fold models contained 38 features, with `EmployeeNumber` and `Attrition` excluded from the inspected model feature schemas.

No direct train/test index overlap was detected in the inspected fold metadata.

The warnings indicate checks that require further code-level or experiment-history verification. Therefore, the audit should be interpreted as evidence of leakage control rather than absolute proof that every possible leakage source has been eliminated.

## Saved Artifacts

The notebook saves trained fold models, evaluation outputs, and leakage audit results.

The output directory is:

`attrition_dl_outputs_5x2F_CV/`

It contains model artifacts and evaluation-related files, including:

- Saved fold models
- Fold metadata
- Evaluation metrics
- Generated figures
- Leakage audit report

The leakage audit report is saved as:

`attrition_dl_outputs_5x2F_CV/leakage_audit_report.csv`

## Requirements

The notebook uses Python and machine learning libraries such as:

- pandas
- NumPy
- scikit-learn
- CatBoost
- TabPFN
- RealMLP
- TabM
- joblib
- matplotlib

Additional dependencies may be required depending on the installed model implementations and notebook environment.

## How to Run

1. Download the IBM HR Analytics Employee Attrition Dataset: https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset
2. Open the `.ipynb` notebook in Google Colab or Jupyter Notebook.
3. Run Cell 1 to import the required libraries.
4. Run Cell 2 to prepare the data and configure the models.
5. Run Cell 3 to train and evaluate the models.
6. Run the subsequent cells to perform leakage testing and inspect the audit report.
7. Review the generated metrics, figures, saved models, and leakage audit results.

## Research Scope

This project focuses on comparative evaluation of tabular machine learning and deep learning models for employee attrition prediction.

The research investigates model performance, engineered HR features, threshold optimization, ensemble methods, and leakage-controlled evaluation.

The results are intended for research and employee retention risk assessment. Predictions represent statistical risk estimates and should not be interpreted as causal explanations or definitive decisions about individual employees.

## Disclaimer

This project uses a public HR benchmark dataset and is intended for academic research and educational purposes.

Model performance on this dataset does not guarantee equivalent performance on real-world organizational employee data. External validation, calibration assessment, and responsible use are required before practical deployment.
