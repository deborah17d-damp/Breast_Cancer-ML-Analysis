# Predicting Breast Cancer Diagnosis: A Comparative Analysis of Classification Models

**Author:** Deborah Damptey · North Dakota State University

---

## Overview

Early, accurate diagnosis of breast masses is central to effective treatment
planning. This project applies supervised machine learning to classify breast
masses as **malignant** or **benign** using quantitative features of cell
nuclei extracted from fine-needle aspirate (FNA) images. Several
classification algorithms are developed, tuned, and compared to identify the
most accurate approach and the most informative predictors.

---

## Research Questions

1. How accurately can malignant and benign breast masses be distinguished
   using cell-nucleus features derived from FNA images?
2. Which features are the most important predictors of a malignant diagnosis?
3. Which classification algorithm (Logistic Regression, Support Vector
   Machine, or Random Forest) gives the best predictive performance on unseen
   data?
4. Which SVM kernel (linear, polynomial, or radial basis function) best suits
   this classification task?

---

## Data Description

| Attribute | Description |
|---|---|
| Dataset | Breast Cancer Wisconsin (Diagnostic) |
| Source | UCI Machine Learning Repository (Wolberg, Mangasarian, Street & Street, 1993), [doi:10.24432/C5DW2B](https://doi.org/10.24432/C5DW2B) |
| Observations | 569 FNA samples |
| Variables | 32: one ID, one diagnosis label, 30 numeric features |
| Target | `diagnosis`: Benign (B) or Malignant (M) |
| Missing values | None |

The 30 features describe ten characteristics of the cell nuclei: radius,
texture, perimeter, area, smoothness, compactness, concavity, concave
points, symmetry, and fractal dimension. Each characteristic is recorded
three ways: the **mean**, the **standard error**, and the **worst** (the mean
of the three largest values).

---

## Findings from the Data

- **Class distribution:** 357 benign cases (62.7%) and 212 malignant cases
  (37.3%), a moderate imbalance toward benign.
- **Strong correlations between predictors:** the size-related features are
  almost perfectly correlated. For example, `perimeter_worst` and
  `radius_worst` have *r* = 0.99, and `area_worst` and `radius_worst` have
  *r* = 0.98. The shape features are also strongly related, such as
  `concave.points_mean` and `concavity_mean` (*r* = 0.92). All observed
  correlations among the selected predictors are positive.
- **Distributions:** nine of the eleven selected predictors are
  right-skewed. The most skewed are `area_se` and `area_worst`. The other
  two are approximately symmetric.
- **Size and shape separate the classes:** malignant masses tend to have
  larger, more irregular nuclei, with higher area, perimeter, radius,
  concavity, and concave-point values than benign masses. For example,
  the median `area_worst` is 1,303 for malignant masses vs. 547 for benign
  ones, and the median `concave.points_mean` is 0.086 vs. 0.023.

**Summary statistics of the selected predictors**

| Variable | Min | Median | Mean | Max |
|---|---:|---:|---:|---:|
| area_worst | 185.20 | 686.50 | 880.58 | 4254.00 |
| perimeter_worst | 50.41 | 97.66 | 107.26 | 251.20 |
| radius_worst | 7.93 | 14.97 | 16.27 | 36.04 |
| texture_worst | 12.02 | 25.41 | 25.68 | 49.54 |
| concave.points_worst | 0.000 | 0.100 | 0.115 | 0.291 |
| concavity_worst | 0.000 | 0.227 | 0.272 | 1.252 |
| smoothness_worst | 0.071 | 0.131 | 0.132 | 0.223 |
| concave.points_mean | 0.000 | 0.034 | 0.049 | 0.201 |
| concavity_mean | 0.000 | 0.062 | 0.089 | 0.427 |
| texture_mean | 9.71 | 18.84 | 19.29 | 39.28 |
| area_se | 6.80 | 24.53 | 40.34 | 542.20 |

---

## Methods

1. **Exploratory data analysis:** summary statistics, correlation analysis,
   pairwise scatterplots, and distribution plots.
2. **Feature selection:** Recursive Feature Elimination (RFE) with a Random
   Forest model and 10-fold cross-validation, reducing the 30 features to
   **11 key predictors**. This lowers model complexity and the redundancy
   among highly correlated features.
3. **Data partitioning:** 70% training (398 samples) and 30% testing
   (171 samples).
4. **Model development:** each model was trained and tuned with 5-fold
   cross-validation:
   - Logistic Regression (binomial GLM)
   - Support Vector Machine with linear, polynomial, and radial basis
     function (RBF) kernels
   - Random Forest
5. **Evaluation:** classification accuracy, Cohen's Kappa, misclassification
   (error) rate, and confusion matrices on the training and test sets.

**Tools:** R (`caret`, `kernlab`, `randomForest`, `e1071`, `ggplot2`,
`corrplot`, `dplyr`), with an equivalent Python implementation
(`scikit-learn`, `pandas`, `matplotlib`, `seaborn`).

---

## Results

### Logistic Regression

| Metric | Value |
|---|---:|
| Cross-validated accuracy | 94.46% |
| Kappa | 0.878 |
| Training accuracy | 97.74% |
| Test accuracy | 97.08% |
| Test error | 2.92% |

### Support Vector Machine: kernel comparison

| Kernel | Tuned parameters | Training accuracy | Test accuracy | Test error |
|---|---|---:|---:|---:|
| Linear | C = 1 | 96.66% | **98.83%** | **1.17%** |
| Polynomial | degree = 2, scale = 0.1, C = 0.5 | 97.99% | 97.66% | 2.34% |
| Radial (RBF) | σ = 0.142, C = 1 | 98.49% | 98.25% | 1.75% |

The **linear kernel** gave the highest test accuracy and the lowest test
error of the three kernels.

### Random Forest

| Metric | Value |
|---|---:|
| Optimal `mtry` | 6 |
| Cross-validated accuracy | 97.24% |
| Kappa | 0.939 |
| Test accuracy | 95.91% |
| Test error | 4.09% |

---

## Summary of Model Performance

| Model | Test accuracy | Test error | Rank |
|---|---:|---:|:---:|
| SVM (linear kernel) | **98.83%** | **1.17%** | 1 |
| Logistic Regression | 97.08% | 2.92% | 2 |
| Random Forest | 95.91% | 4.09% | 3 |

All three models classified breast masses with high accuracy, above 95% on
the test set. The linear SVM performed best, followed closely by Logistic
Regression. Random Forest performed well but had the highest test error.

---

## Conclusion

A small set of 11 cell-nucleus features is enough to distinguish malignant
from benign breast masses with high accuracy. The **SVM with a linear
kernel** gave the best overall performance, and **Logistic Regression**
offered nearly equal accuracy with the added benefit of simplicity and
interpretability. Both linear models outperformed the more complex
Random Forest, which suggests the relationship between these features and
diagnosis is largely linear. Size- and shape-related features of the
"worst" (most extreme) nuclei were among the most informative predictors.

---

*Data: Wolberg, W., Mangasarian, O., Street, N., & Street, W. (1993).
Breast Cancer Wisconsin (Diagnostic) [Dataset]. UCI Machine Learning
Repository. https://doi.org/10.24432/C5DW2B. Licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).*
