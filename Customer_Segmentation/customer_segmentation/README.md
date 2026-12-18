# Customer Segmentation (K-Means)

A simple machine-learning project that groups customers into segments based on
their **annual income** and **spending score**, so a business can target each
group differently (marketing, offers, loyalty programs).

## Project structure

```
customer_segmentation/
├── data/customers.csv        # dataset (auto-generated if missing)
├── generate_data.py          # creates a synthetic mall-customers dataset
├── segmentation.py           # main script: EDA -> scaling -> K-Means -> profiling
├── requirements.txt
└── output/                   # created when you run the script
    ├── 01_distributions.png
    ├── 02_elbow_silhouette.png
    ├── 03_customer_segments.png
    ├── customers_with_segments.csv
    └── segment_profiles.csv
```

## How to run

```bash
# 1. (optional) create a virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 2. install dependencies
pip install -r requirements.txt

# 3. run the project
python segmentation.py

# optional: choose k yourself or use your own CSV
python segmentation.py --k 5
python segmentation.py --data path/to/your_file.csv
```

## Using your own data

Your CSV needs at least these columns: `Annual_Income_k`, `Spending_Score`
(and `Age` for the age plot / profile). To cluster on other columns, edit the
`FEATURES` list at the top of `segmentation.py`.

## How it works

1. **Load & explore** - summary statistics and distribution plots.
2. **Scale** - `StandardScaler` so both features carry equal weight.
3. **Choose k** - Elbow method and Silhouette score.
4. **Cluster** - K-Means with the chosen k.
5. **Profile** - average age, income and spending per segment, with readable
   names such as "High income, high spending".
6. **Visualise & save** - scatter plot of segments plus CSV outputs.

## Typical segments

| Segment | Meaning | Suggested action |
|---|---|---|
| High income, high spending | Best customers | Loyalty / premium offers |
| High income, low spending | Untapped potential | Targeted promotions |
| Low income, high spending | Enthusiastic buyers | Discounts, budget bundles |
| Low income, low spending | Low value | Low-cost outreach |
| Average income, average spending | Core customers | Regular campaigns |

## Ideas to extend

- Add Age and Gender as features (3-D clustering).
- Try DBSCAN or Hierarchical clustering and compare results.
- Build a Streamlit dashboard on top of `customers_with_segments.csv`.
