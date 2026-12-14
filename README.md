# CM2604_Telco_Customer_Churn

This project predicts whether a telecom customer will churn (cancel their service) using three classification models: **K-Nearest Neighbours (KNN)**, **Logistic Regression** and **Random Forest**. It covers exploratory data analysis, preprocessing, hyperparameter tuning, model comparison and a basic fairness check.

## Author

| Detail | Information |
|---|---|
| Name | M.A. Yethma Chamodi Madurasinghe |
| RGU Student ID | 2609811 |
| IIT Student ID | 20251116 |
| Programme | BSc (Hons) Artificial Intelligence and Data Science |
| Module | CM2604 Machine Learning |
| Assessment | Coursework – Part 01 Individual Assignment |
| Institution | Informatics Institute of Technology (IIT), in collaboration with Robert Gordon University (RGU) |


## Dataset

[Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) (IBM sample data, via Kaggle).

- 7,043 customers and 21 columns
- Target: `Churn` (Yes/No)
- About 26.5% of customers churned, so the classes are imbalanced

## Project structure

```
CM2604_Telco_Customer_Churn/
├── data/
│   └── WA_Fn-UseC_-Telco-Customer-Churn.csv
├── notebooks/
│   ├── 01_eda.ipynb          # Exploratory data analysis
│   └── 02_modelling.ipynb    # Preprocessing, models, tuning, evaluation, fairness check
├── figures/                  # Saved plots and model_results.csv
├── requirements.txt
└── README.md
```

## What was done

**Exploratory data analysis**
- Found 11 hidden blank values in `TotalCharges` (new customers not yet billed)
- Looked at how churn changes with tenure, charges, contract type, services and demographics
- Checked correlations between the numeric features

**Preprocessing**
- Dropped `customerID`, filled the 11 blanks with 0, encoded the target as 1/0
- One-hot encoded categorical features and scaled numeric features
- 80/20 stratified train/test split, with all preprocessing inside scikit-learn pipelines to avoid data leakage

**Modelling**, in two settings:
1. **Baseline:** default hyperparameters, no imbalance handling
2. **Tuned:** `GridSearchCV` with 5-fold stratified cross-validation (F1 scoring), plus `class_weight="balanced"` for Logistic Regression and Random Forest, and SMOTE for KNN

**Fairness check**
- Compared the best model's results across gender and senior-citizen groups
- Retrained without `gender` to see if it was needed

## Results (test set)

| Model | Setting | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|---|
| KNN | Baseline | 0.757 | 0.542 | 0.553 | 0.548 | 0.788 |
| Logistic Regression | Baseline | 0.806 | 0.657 | 0.559 | 0.604 | 0.842 |
| Random Forest | Baseline | 0.782 | 0.613 | 0.487 | 0.542 | 0.818 |
| KNN | Tuned | 0.711 | 0.475 | 0.832 | 0.604 | 0.826 |
| Logistic Regression | Tuned | 0.742 | 0.509 | 0.786 | 0.618 | 0.841 |
| **Random Forest** | **Tuned** | **0.758** | **0.530** | **0.786** | **0.633** | **0.842** |

The tuned Random Forest had the best F1-score. Tuning with imbalance handling raised recall from about 0.5 to around 0.8 for all three models. The main drivers of churn were contract type, tenure, internet service, payment method and missing support services.

## How to run

1. Clone the repository:
   ```bash
   git clone https://github.com/ChamodiMadurasinghe/CM2604_Telco_Customer_Churn.git
   cd CM2604_Telco_Customer_Churn
   ```
2. Create a virtual environment and install the requirements:
   ```bash
   python -m venv venv
   venv\Scripts\activate            # Windows
   # source venv/bin/activate       # Mac/Linux
   pip install -r requirements.txt
   ```
3. Open the notebooks in VS Code or Jupyter and run them in order:
   - `notebooks/01_eda.ipynb`
   - `notebooks/02_modelling.ipynb`

A fixed random seed (`random_state=42`) is used throughout, so the results can be reproduced. The Random Forest tuning cell takes a few minutes to run.

## Tools

Python, pandas, NumPy, Matplotlib, seaborn, scikit-learn, imbalanced-learn, Jupyter, Git