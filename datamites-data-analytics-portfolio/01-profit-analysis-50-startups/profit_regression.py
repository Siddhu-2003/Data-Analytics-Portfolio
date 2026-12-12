"""PRDA-01 Profit Analysis: multiple linear regression on the 50 Startups data.
Usage:  python profit_regression.py startup.csv
Export the `startup` table from project_profit_analysis to CSV first.
Expected columns: R&D Spend, Administration, Marketing Spend, State, Profit
(adjust COLS below if your column names differ)."""
import sys, pandas as pd, numpy as np
from scipy import stats
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error

RD, ADM, MKT, ST, PROFIT = "R&D Spend", "Administration", "Marketing Spend", "State", "Profit"
df = pd.read_csv(sys.argv[1])
print(df.describe(include="all"), "\nNulls:\n", df.isna().sum(), "\n")
print("Correlation with Profit:\n", df[[RD, ADM, MKT, PROFIT]].corr()[PROFIT], "\n")
print("Mean profit by state:\n", df.groupby(ST)[PROFIT].mean(), "\n")

X = pd.get_dummies(df[[RD, ADM, MKT, ST]], columns=[ST], drop_first=True).astype(float)
y = df[PROFIT]

# 1) OLS on all data -> coefficients, p-values, R2 (put this table in the report)
A = np.column_stack([np.ones(len(X)), X.values]); names = ["const"] + list(X.columns)
beta, *_ = np.linalg.lstsq(A, y.values, rcond=None)
resid = y.values - A @ beta; dof = len(y) - A.shape[1]
se = np.sqrt(np.diag(resid @ resid / dof * np.linalg.inv(A.T @ A)))
t = beta / se; p = 2 * stats.t.sf(np.abs(t), dof)
r2 = 1 - resid @ resid / ((y - y.mean()) ** 2).sum()
adj = 1 - (1 - r2) * (len(y) - 1) / dof
print(pd.DataFrame({"coef": beta, "std err": se, "t": t, "p-value": p}, index=names).round(4))
print(f"\nR2={r2:.4f}  Adj R2={adj:.4f}\n")

# 2) sklearn hold-out check
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42)
lr = LinearRegression().fit(Xtr, ytr)
print(f"Test R2={r2_score(yte, lr.predict(Xte)):.3f}  MAE={mean_absolute_error(yte, lr.predict(Xte)):,.0f}\n")

# 3) The two predictions requested in the brief (no State given -> state dummies = 0,
#    i.e. the baseline state. Say this in your report.)
new = pd.DataFrame([[21892.92, 81910.77, 164270.7],
                    [23940.93, 96489.63, 137001.1]], columns=[RD, ADM, MKT])
for c in X.columns:
    if c not in new: new[c] = 0.0
new = new[X.columns]
final = LinearRegression().fit(X, y)
new["Predicted Profit"] = final.predict(new)
print(new[[RD, ADM, MKT, "Predicted Profit"]])
