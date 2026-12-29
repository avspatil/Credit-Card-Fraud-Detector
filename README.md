# Credit Card Fraud Detection

Predicts whether a credit card transaction is normal (`0`) or fraudulent (`1`). Only about 0.17% of the transactions in the dataset are fraud, so accuracy is misleading: always guessing "normal" would score about 99.8%.

## Files

| File | What it is |
|---|---|
| `fraud-detection.ipynb` | Current, most updated notebook. **Use this one.** |
| `credit_card_model.pkl` | Current model, most updated, made by the current notebook |
| `fraud-detection.original.ipynb` | First version, used as reference |
| `credit_card_model.original.pkl` | First model, used as reference |
| `data/creditcard.csv` | The dataset (download separately, see Setup) |

## Setup

```
pip install pandas scikit-learn imbalanced-learn seaborn joblib ipykernel
```

The dataset is too large for GitHub, so it is not in this repo. Download it from [Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud), unzip it, and put the file at `data/creditcard.csv`.

To retrain the model, open `fraud-detection.ipynb` and run all cells. This would overwrite `credit_card_model.pkl`.

## The notebooks

### Current: `fraud-detection.ipynb`

1. Removes duplicate rows and splits the data into training and test sets.
2. Compares logistic regression, a decision tree and a random forest, each with no resampling, undersampling and SMOTE.
3. Picks the best model and decision threshold using the training data only.
4. Tests the winner once on the untouched test set, then saves it.

The best is a random forest with SMOTE. Test set results:

| Precision | Recall | F1 | PR-AUC |
|---|---|---|---|
| 0.92 | 0.74 | 0.82 | 0.80 |

It caught 70 of 95 frauds, with 6 false alarms among 56,651 normal transactions.

### Original: `fraud-detection.original.ipynb`

Compares logistic regression and a decision tree, then saves a decision tree trained with SMOTE. When the approach was evaluated, only about 39% of its fraud alerts were correct.

Running this notebook also writes to `credit_card_model.pkl`, which would replace the current model.

## Using the models

Both models expect the columns `V1` to `V28`, then `Amount`, in that order, without `Time`. Run these examples from the project folder.

### Current model

Pass in the raw `Amount`. Scaling and the 0.64 threshold are built in.

```python
import joblib
import pandas as pd

model = joblib.load("credit_card_model.pkl")

transactions = pd.read_csv("data/creditcard.csv", nrows=5).drop(columns=["Time", "Class"])

print(model.predict(transactions))              # 0 = normal, 1 = fraud
print(model.predict_proba(transactions)[:, 1])  # fraud score from 0 to 1
```

To catch more fraud at the cost of more false alarms, use a lower threshold:

```python
flagged = model.predict_proba(transactions)[:, 1] >= 0.3
```

The score is useful for ranking transactions, but it is not an exact probability of fraud.

### Original model

This model needs `Amount` to be scaled first, and its scaler was never saved, so it has to be rebuilt from the dataset:

```python
import joblib
import pandas as pd
from sklearn.preprocessing import StandardScaler

model = joblib.load("credit_card_model.original.pkl")

data = pd.read_csv("data/creditcard.csv")
scaler = StandardScaler().fit(data[["Amount"]])

transactions = data.head(5).drop(columns=["Time", "Class"])
transactions["Amount"] = scaler.transform(transactions[["Amount"]])

print(model.predict(transactions))
```

