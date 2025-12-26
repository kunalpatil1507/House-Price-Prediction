# 🏠 House Price Prediction System

A complete **Machine Learning–based House Price Prediction system** that predicts property prices using structured housing data.  
The project covers the **entire ML lifecycle** — from data preprocessing and model comparison to online testing (Kaggle) and backend deployment using FastAPI.

---

## 📌 Project Highlights
- End-to-end ML pipeline
- Multiple model comparison
- Regression + classification-based evaluation
- Kaggle-based online inference
- FastAPI backend for real-time prediction
- Clean GitHub-ready project structure

---

## 🔍 Problem Statement
To build a predictive system that estimates **house prices** based on features such as:
- Area
- Number of bedrooms & bathrooms
- Stories
- Road access
- Parking
- Furnishing status
- Location preferences and amenities

---

## 🧠 Models Implemented & Compared
| Model | Purpose |
|-----|--------|
| Linear Regression | Baseline model |
| Gradient Boosting Regressor | **Final selected model** |
| XGBoost Regressor | Experimental / advanced model |

### ✅ Final Model Selection
**Gradient Boosting Regressor** was selected due to:
- Best R² score
- Lower MAE and RMSE
- Stable classification metrics
- Better performance on small–medium datasets

---

## 📊 Model Performance (Final – Gradient Boosting)
| Metric | Value |
|-----|-----|
| R² Score | ~0.67 |
| MAE | ~9.3 Lakhs |
| RMSE | ~12.8 Lakhs |
| Accuracy | ~81% |
| Precision | ~85% |
| Recall | ~78% |
| F1 Score | ~82% |

> Prices are evaluated in Indian Rupees (₹).

---

## ⚙️ Tech Stack
- **Python**
- **Pandas, NumPy**
- **Scikit-learn**
- **XGBoost**
- **Matplotlib & Seaborn**
- **FastAPI**
- **Joblib**
- **Kaggle Notebook**

---
