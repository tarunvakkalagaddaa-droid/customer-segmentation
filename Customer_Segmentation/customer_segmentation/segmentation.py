"""Customer Segmentation using K-Means clustering.

Pipeline:
    1. Load data
    2. Quick exploratory analysis
    3. Scale features
    4. Choose k (Elbow method + Silhouette score)
    5. Fit K-Means and label customers
    6. Profile each segment and save plots / results

Usage:
    python segmentation.py                       # uses data/customers.csv
    python segmentation.py --data my_file.csv --k 5
"""
import argparse
import os

import matplotlib

matplotlib.use("Agg")  # works without a display
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

FEATURES = ["Annual_Income_k", "Spending_Score"]  # columns used for clustering
OUT_DIR = "output"


def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    missing = [c for c in FEATURES if c not in df.columns]
    if missing:
        raise ValueError(f"Data is missing required columns: {missing}")
    return df.dropna(subset=FEATURES).reset_index(drop=True)


def explore(df: pd.DataFrame) -> None:
    print("\n=== Data preview ===")
    print(df.head())
    print("\n=== Summary statistics ===")
    print(df.describe().round(2))

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    sns.histplot(df["Age"], bins=20, kde=True, ax=axes[0], color="#4C72B0")
    axes[0].set_title("Age distribution")
    sns.histplot(df["Annual_Income_k"], bins=20, kde=True, ax=axes[1], color="#55A868")
    axes[1].set_title("Annual income (k$)")
    sns.histplot(df["Spending_Score"], bins=20, kde=True, ax=axes[2], color="#C44E52")
    axes[2].set_title("Spending score")
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/01_distributions.png", dpi=120)
    plt.close()


def find_best_k(X_scaled, k_range=range(2, 11)):
    inertias, sil_scores = [], []
    for k in k_range:
        km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(X_scaled)
        inertias.append(km.inertia_)
        sil_scores.append(silhouette_score(X_scaled, km.labels_))

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(list(k_range), inertias, "o-", color="#4C72B0")
    axes[0].set_title("Elbow method")
    axes[0].set_xlabel("Number of clusters (k)")
    axes[0].set_ylabel("Inertia")
    axes[1].plot(list(k_range), sil_scores, "o-", color="#C44E52")
    axes[1].set_title("Silhouette score")
    axes[1].set_xlabel("Number of clusters (k)")
    axes[1].set_ylabel("Score")
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/02_elbow_silhouette.png", dpi=120)
    plt.close()

    best_k = list(k_range)[sil_scores.index(max(sil_scores))]
    print("\n=== Choosing k ===")
    for k, s in zip(k_range, sil_scores):
        print(f"k={k:2d}  silhouette={s:.3f}")
    print(f"Best k by silhouette score: {best_k}")
    return best_k


def level(value, low_cut, high_cut) -> str:
    if value < low_cut:
        return "low"
    if value > high_cut:
        return "high"
    return "average"


def name_segment(row, income_cuts, spend_cuts) -> str:
    """Label a cluster Low / Average / High on income and spending.

    Cut-offs are the 33rd and 67th percentiles of the whole customer base.
    """
    inc = level(row["Annual_Income_k"], *income_cuts)
    spd = level(row["Spending_Score"], *spend_cuts)
    return f"{inc.capitalize()} income, {spd} spending"


def plot_clusters(df: pd.DataFrame, centers: pd.DataFrame) -> None:
    plt.figure(figsize=(9, 6))
    sns.scatterplot(
        data=df, x="Annual_Income_k", y="Spending_Score",
        hue="Segment", palette="tab10", s=60, edgecolor="white",
    )
    plt.scatter(
        centers["Annual_Income_k"], centers["Spending_Score"],
        c="black", s=250, marker="X", label="Centroids",
    )
    plt.title("Customer segments")
    plt.xlabel("Annual income (k$)")
    plt.ylabel("Spending score (1-100)")
    plt.legend(bbox_to_anchor=(1.02, 1), loc="upper left")
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/03_customer_segments.png", dpi=120)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Customer segmentation with K-Means")
    parser.add_argument("--data", default="data/customers.csv", help="path to CSV file")
    parser.add_argument("--k", type=int, default=None, help="number of clusters (auto if omitted)")
    args = parser.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)

    if not os.path.exists(args.data):
        print(f"{args.data} not found - generating sample data...")
        from generate_data import main as generate
        generate(args.data)

    df = load_data(args.data)
    explore(df)

    X = df[FEATURES]
    X_scaled = StandardScaler().fit_transform(X)

    k = args.k or find_best_k(X_scaled)
    if args.k:
        find_best_k(X_scaled)  # still produce the elbow/silhouette plot
    print(f"\nFitting K-Means with k={k}")

    model = KMeans(n_clusters=k, n_init=10, random_state=42).fit(X_scaled)
    df["Cluster"] = model.labels_

    # Profile clusters
    profile = df.groupby("Cluster").agg(
        Customers=("Cluster", "size"),
        Avg_Age=("Age", "mean"),
        Avg_Income_k=("Annual_Income_k", "mean"),
        Avg_Spending=("Spending_Score", "mean"),
    ).round(1)

    income_cuts = df["Annual_Income_k"].quantile([0.33, 0.67]).tolist()
    spend_cuts = df["Spending_Score"].quantile([0.33, 0.67]).tolist()
    names = {}
    for c, row in df.groupby("Cluster")[FEATURES].mean().iterrows():
        names[c] = f"C{c}: " + name_segment(row, income_cuts, spend_cuts)
    df["Segment"] = df["Cluster"].map(names)
    profile["Segment"] = profile.index.map(names)

    print("\n=== Segment profiles ===")
    print(profile.to_string())

    # Centroids back in original units
    centers = pd.DataFrame(
        StandardScaler().fit(X).inverse_transform(model.cluster_centers_),
        columns=FEATURES,
    )
    plot_clusters(df.sort_values("Cluster"), centers)

    df.to_csv(f"{OUT_DIR}/customers_with_segments.csv", index=False)
    profile.to_csv(f"{OUT_DIR}/segment_profiles.csv")
    print(f"\nDone. Results and plots saved in '{OUT_DIR}/'")


if __name__ == "__main__":
    main()
