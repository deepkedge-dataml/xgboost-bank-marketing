# XGBoost – Portuguese Bank Marketing

This project demonstrates an end-to-end machine learning workflow using **XGBoost** on the **Portuguese Bank Marketing dataset**.  
The goal is to predict whether a customer will subscribe to a term deposit (`y = yes / no`) based on demographic, financial, and campaign-related features.

---

## Project Overview

- Dataset: Portuguese Bank Marketing (UCI / Kaggle)
- Problem Type: Binary Classification
- Model: XGBoost (tree-based boosting)
- Key Focus:
  - Exploratory Data Analysis (EDA)
  - Feature engineering
  - Handling class imbalance
  - Proper model evaluation

---

## Exploratory Data Analysis (EDA)

The EDA phase includes:
- Dataset structure and basic sanity checks
- Missing value inspection
- Target imbalance analysis
- Correlation heatmap for numeric features
- Boxplots for numeric feature distributions

> Note: Correlation analysis is used for understanding relationships, not for automatic feature removal, as XGBoost handles correlated features effectively.

---

## Feature Engineering

Key engineered features:
- `age_group` – age bucketization
- `balance_group` – balance bucketization
- `long_call` – binary flag for long call duration
- `contacted_before` – whether customer was contacted previously
- `previous_contact_flag` – prior campaign indicator
- `balance_campaign_ratio` – balance normalized by campaign count

The target variable `y` is mapped as:
- `yes → 1`
- `no → 0`

---

## Class Imbalance Handling

The dataset is highly imbalanced.  
To address this, **`scale_pos_weight`** is computed and passed to XGBoost:

```text
scale_pos_weight = number_of_negative_samples / number_of_positive_samples
