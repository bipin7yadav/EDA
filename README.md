# Waze User Churn Analysis (EDA)

A simple exploratory data analysis of the Waze user churn dataset (`14,999` users, `13` columns) using **Pandas, NumPy, and Matplotlib**. No ML models — just clean data checks, group comparisons, and straightforward charts to see how churned users differ from retained users.

![Retained vs Churned Users](images/01_churn_vs_retained.png)

## Folder structure

```text
waze-churn-analysis/
├── data/
│   └── waze_dataset.csv
├── src/
│   └── analyze_waze.py          # runs all checks and saves the 4 charts
├── notebooks/
│   └── waze_churn_eda.ipynb     # step-by-step notebook version
├── images/
│   ├── 01_churn_vs_retained.png
│   ├── 02_device_breakdown.png
│   ├── 03_driving_days_comparison.png
│   └── 04_km_and_drives_per_day.png
├── requirements.txt
└── README.md
```

## Main findings

- **Missing labels look representative:** Only `label` has missing values (`700` rows, ~4.7%). Their device split is `63.9%` iPhone / `36.1%` Android, almost matching the full dataset (`64.5%` / `35.5%`). No duplicate rows found.
- **Churn rate:** `11,763` retained (**82.3%**) vs. `2,536` churned (**17.7%**).
- **Fewer active days, way more intense driving days:**
  - Retained users have a median of **17 active days** and **14 driving days** last month, vs. **8 active days** and **6 driving days** for churned users.
  - Per drive distance is nearly the same (~73–74 km/drive), **but** churned users log almost **2×** more km per driving day (**523 vs. 273 km**) and drives per driving day (**7.5 vs. 3.8**).

![Median Active Days and Driving Days](images/03_driving_days_comparison.png)

![Median km and Drives per Driving Day](images/04_km_and_drives_per_day.png)

- **Longer-term users stay more:** Median `n_days_after_onboarding` is **1,843 days** for retained users vs. **1,321 days** for churned users.
- **No device difference:** iPhone vs. Android share stays almost flat across overall (`64.5% / 35.5%`), retained (`64.4% / 35.6%`), and churned (`64.9% / 35.1%`).

![Device Share Comparison](images/02_device_breakdown.png)

## Quick data-cleaning note

There are `1,024` rows where `driving_days == 0` and `106` rows where `drives == 0`. Leaving division results as `inf` skews medians up, and replacing them with `0` pulls medians down. I replaced `inf` with `NaN` so the per-day and per-drive medians only reflect users with non-zero denominators.

## How to run

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python src/analyze_waze.py
```

Or open `notebooks/waze_churn_eda.ipynb` in Jupyter / VS Code and run all cells.

## What I'd check next

- Why are some users logging `driven_km_drives > 0` on `0` driving days? (Likely a logging definition quirk or data glitch worth checking with the product team.)
- Whether long-distance / high-drives-per-day users are delivery or commercial drivers who churn for different reasons than regular commuters.
