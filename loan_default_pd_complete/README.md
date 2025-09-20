# Loan Default Probability (PD) — Logistic vs Decision Tree

**Author:** Michael Ogbe  
**Goal:** Train and compare baseline models to estimate **probability of default (PD)** on a synthetic retail loan dataset, and expose a helper to compute **expected loss** assuming 10% recovery (LGD = 90%).

## 🔍 What’s inside
- `synthetic_loans.csv` — self-contained synthetic dataset
- `Loan_Default_PD.ipynb` — end-to-end workflow:
  - Train/test split & scaling
  - **Logistic Regression** and **Decision Tree**
  - Metrics: ROC-AUC, Log Loss, Brier score
  - **Calibration curve**
  - `predict_expected_loss(sample, model='logit')` → returns PD and expected loss %

## 🧪 Quick start
```bash
pip install -r requirements.txt
# Then open the notebook:
jupyter notebook Loan_Default_PD.ipynb
```

## 🧠 Expected Loss Helper
Inside the notebook:
```python
predict_expected_loss({
    'income': 42000,
    'total_loans': 12000,
    'debt_to_income': 12000/42000,
    'credit_util': 0.35,
    'prev_default': 0,
    'fico_score': 710
}, model='logit')
```
Returns: `{'pd': <probability>, 'expected_loss_pct': <pd*0.9>}`

## 🧭 Why this matters
- PD modelling is foundational for **credit risk** (loss allowance, pricing, capital).
- Even simple baselines demonstrate a robust workflow: split → fit → evaluate → calibrate.

## ✅ Environment
- See `requirements.txt` (pandas, numpy, scikit-learn, matplotlib).

## 📄 License
MIT — free to use for learning and interviews.
