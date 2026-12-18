"""Generate a synthetic 'Mall Customers' style dataset.

Run this only if you don't have your own data. It writes data/customers.csv
with the columns: CustomerID, Gender, Age, Annual_Income_k, Spending_Score.
"""
import os

import numpy as np
import pandas as pd

RNG = np.random.default_rng(42)

# (income mean, income std, spending mean, spending std, age mean, age std, n)
GROUPS = [
    (26, 7, 20, 8, 45, 10, 40),   # low income, low spending
    (26, 7, 78, 8, 25, 6, 40),    # low income, high spending
    (55, 8, 50, 8, 38, 10, 70),   # average income, average spending
    (88, 9, 18, 8, 42, 9, 35),    # high income, low spending
    (88, 9, 82, 8, 32, 6, 35),    # high income, high spending
]


def main(out_path: str = "data/customers.csv") -> None:
    rows = []
    for inc_m, inc_s, sp_m, sp_s, age_m, age_s, n in GROUPS:
        income = RNG.normal(inc_m, inc_s, n).clip(10, 140)
        spend = RNG.normal(sp_m, sp_s, n).clip(1, 100)
        age = RNG.normal(age_m, age_s, n).clip(18, 70)
        gender = RNG.choice(["Male", "Female"], n, p=[0.44, 0.56])
        rows.append(pd.DataFrame({
            "Gender": gender,
            "Age": age.round().astype(int),
            "Annual_Income_k": income.round().astype(int),
            "Spending_Score": spend.round().astype(int),
        }))

    df = pd.concat(rows, ignore_index=True).sample(frac=1, random_state=1).reset_index(drop=True)
    df.insert(0, "CustomerID", range(1, len(df) + 1))

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    df.to_csv(out_path, index=False)
    print(f"Saved {len(df)} customers to {out_path}")


if __name__ == "__main__":
    main()
