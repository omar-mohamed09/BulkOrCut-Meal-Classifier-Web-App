# BulkOrCut Meal Classifier

An end-to-end Machine Learning project and interactive **Streamlit** web application that classifies meals as **Cutting** or **Bulking** based on nutritional attributes and domain-engineered features.

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://bulkorcut-meal-classifier-web-app.streamlit.app/)

- **Live Web App:** [https://bulkorcut-meal-classifier-web-app.streamlit.app/](https://bulkorcut-meal-classifier-web-app.streamlit.app/)
- **GitHub Repository:** [https://github.com/omar-mohamed09/BulkOrCut-Meal-Classifier-Web-App](https://github.com/omar-mohamed09/BulkOrCut-Meal-Classifier-Web-App)

---

## Problem Statement

In nutrition and fitness planning, evaluating meals based solely on raw calories or serving weight often overlooks **calorie density** relative to portion weight and **how each macronutrient (protein, carbohydrates, and fats) contributes to total energy**. While many meal ideas and recipes exist online, the real challenge arises when someone creates **their own custom meal** with specific ingredients and portion sizes: **how can they quickly and objectively know whether that meal aligns with their goal (`Cutting` vs. `Bulking`)?** Relying on guesswork or rough comparisons makes meal selection inconsistent and error-prone.

**BulkOrCut Meal Classifier** addresses this by learning patterns from structured nutrition data (`meals_nutrition_bulking_cutting_v2.csv`) and engineered nutrition ratios to classify custom meals reliably.

---

## Key Features & Pipeline Overview

- **Nutrition Feature Engineering:** Derives domain-informed features using serving weight and macronutrient energy contributions, including calorie density per 100g (`cal_density_100g`) and macronutrient calorie shares (`prot_cal_share`, `carbs_cal_share`, and `fat_cal_share`).
- **13 Feature Scaling & Normalization Techniques Benchmarked:** Evaluates and compares 13 scaling/normalization methods—including `MinMaxScaler` (`[0, 1]` and `[-1, 1]`), `StandardScaler` (Z-Score), `Arithmetic Mean`, `Geometric Mean`, `Equibration`, `IBM MPSX`, `de Buchet`, and `Lp` norms (`L1`, `L2`, `L∞`)—with mathematical formulations documented[cite: 1].
- **Multi-Model Benchmarking:** Compares **KNN**, **Logistic Regression**, **Random Forest**, and **XGBoost** across scaling techniques using cross-validation (`StratifiedKFold`) on **840 meals**, evaluating **Accuracy**, **Precision**, **Recall**, **Train/Test F1-Score**, **ROC-AUC**, **Overfit Gap (%)**, and **CPU Execution Time (s)**[cite: 1, 3].
- **Production Model Artifact & Web UI:** Exports the selected pipeline to `best_meal_model.joblib` and serves predictions through an interactive **Streamlit** application (`App_V1.py`).

---

## Selected Model Performance (`KNN Classifier` + `Z Score`)

After benchmarking across candidate model-scaler combinations, **KNN Classifier with Z-Score scaling** achieved strong predictive accuracy, minimal overfitting, and fast CPU inference[cite: 1, 3]:

| Model | Scaling Technique | Accuracy (%) | Precision (%) | Recall (%) | Train F1 Score (%) | Test F1 Score (%) | ROC_AUC | Overfit Gap (%) | CPU Time (s) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **KNN Classifier** | **Z Score** | `97.619` | `96.629` | `98.851` | `98.124` | `97.727` | `0.98` | `0.397` | `0.002` |

[cite: 3]

---

## Repository Structure

```text
BulkOrCut-Meal-Classifier-Web-App/
├── .devcontainer/                        # Dev container configuration
├── .streamlit/                           # Streamlit theme & configuration (config.toml)
├── App_V1.py                             # Streamlit web application
├── BulkOrCut_Meal_Classifier.ipynb       # EDA, feature engineering, scaling benchmark & training notebook
├── best_meal_model.joblib                # Saved model / pipeline artifact
├── meals_nutrition_bulking_cutting_v2.csv # Meal nutrition dataset
└── requirements.txt                      # Python dependencies
```[cite: 2]

---

## Getting Started Locally

1. **Clone the repository:**
   ```bash
   git clone [https://github.com/omar-mohamed09/BulkOrCut-Meal-Classifier-Web-App.git](https://github.com/omar-mohamed09/BulkOrCut-Meal-Classifier-Web-App.git)
   cd BulkOrCut-Meal-Classifier-Web-App
