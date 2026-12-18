# MLNN Individual Assignment (2026A): Diabetes Prediction with Random Forest & XGBoost

- **Student Name:** Mahitha Yadav Kondaraju  
- **Student ID:** 25004229  
- **Module:** Machine Learning and Neural Networks  

## Overview
This repository contains two complete, independently runnable machine learning pipelines comparing **Random Forest** and **XGBoost** on `MLNN_assignment_data_2026A.xlsx`, reflecting two GenAI-assisted implementations:
1. `chatgpt_pipeline/chatgpt_diabetes_pipeline.py` — Uses median imputation inside `scikit-learn` pipelines, `GridSearchCV` (optimising F1-score), and evaluates 80/20 and 70/30 stratified splits.
2. `claude_pipeline/claude_diabetes_pipeline.py` — Uses multivariate `IterativeImputer` (MICE), class-imbalance weighting (`class_weight='balanced'` / `scale_pos_weight`), `RandomizedSearchCV` (optimising ROC-AUC), and evaluates 80/20, 75/25, and 70/30 stratified splits.

## Setup & Execution
```bash
# 1. Clone the repository and enter the directory
git clone https://github.com/mahithayadav449/individual-assignment
cd mlnn-diabetes-rf-xgboost-2026

# 2. Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate        # On Windows: .venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run both pipelines (generates all EDA & evaluation plots in outputs/)
python chatgpt_pipeline/chatgpt_diabetes_pipeline.py
python claude_pipeline/claude_diabetes_pipeline.py