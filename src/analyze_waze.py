import os
import pandas as pd
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

os.makedirs("images", exist_ok=True)

# 1. Load data
df = pd.read_csv("data/waze_dataset.csv")
print("Shape:", df.shape)
print("\nMissing values:")
print(df.isnull().sum()[df.isnull().sum() > 0])
print("\nDuplicate rows:", df.duplicated().sum())

# 2. Compare rows with missing label vs rows with label
null_df = df[df["label"].isnull()]
not_null_df = df[df["label"].notnull()]

print("\nMissing label device counts:")
print(null_df["device"].value_counts())
print("\nMissing label device %:")
print((null_df["device"].value_counts(normalize=True) * 100).round(2))
print("\nFull dataset device %:")
print((df["device"].value_counts(normalize=True) * 100).round(2))

# 3. Overall churn vs retained
print("\nChurn vs retained counts:")
print(df["label"].value_counts())
print("\nChurn vs retained %:")
print((df["label"].value_counts(normalize=True) * 100).round(2))

# 4. Median comparison by label
print("\nMedian values by label:")
medians = df.groupby("label").median(numeric_only=True)
print(medians.round(2))

# 5. Simple extra columns (use NaN when dividing by 0 so medians aren't skewed by inf or fake 0s)
df["km_per_drive"] = (df["driven_km_drives"] / df["drives"]).replace(np.inf, np.nan)
df["km_per_driving_day"] = (df["driven_km_drives"] / df["driving_days"]).replace(np.inf, np.nan)
df["drives_per_driving_day"] = (df["drives"] / df["driving_days"]).replace(np.inf, np.nan)

print("\nZero-denominator rows excluded from ratio medians:")
print("  drives == 0:", (df["drives"] == 0).sum())
print("  driving_days == 0:", (df["driving_days"] == 0).sum())

extra_medians = df.groupby("label")[["km_per_drive", "km_per_driving_day", "drives_per_driving_day"]].median()
print("\nMedian derived metrics:")
print(extra_medians.round(2))

# 6. Device breakdown inside churned vs retained
print("\nDevice counts by label:")
print(df.groupby(["label", "device"]).size())
print("\nDevice % by label:")
device_pct = df.groupby("label")["device"].value_counts(normalize=True).unstack() * 100
print(device_pct.round(2))

# 7. Charts (simple beginner-friendly matplotlib)

# Chart 1: Churned vs retained counts
counts = df["label"].value_counts()
pcts = df["label"].value_counts(normalize=True) * 100

plt.figure(figsize=(7, 4.5))
plt.bar(counts.index, counts.values, color=["#2b7a78", "#c0392b"], width=0.5)
for i, (cnt, pct) in enumerate(zip(counts.values, pcts.values)):
    plt.text(i, cnt + 250, f"{cnt:,} ({pct:.1f}%)", ha="center", fontsize=10)
plt.title("Waze Users: Retained vs. Churned")
plt.ylabel("Number of Users")
plt.ylim(0, counts.max() * 1.18)
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig("images/01_churn_vs_retained.png", dpi=150)
plt.close()

# Chart 2: Device split across full data, churned, retained
overall_dev = df["device"].value_counts(normalize=True) * 100
dev_table = pd.DataFrame({
    "Overall": overall_dev,
    "Retained": device_pct.loc["retained"],
    "Churned": device_pct.loc["churned"],
}).T

dev_table[["iPhone", "Android"]].plot(kind="bar", stacked=True, color=["#2c3e50", "#d4a017"], figsize=(7.5, 4.5))
plt.title("Device Share: Overall vs. Retained vs. Churned")
plt.ylabel("Percentage (%)")
plt.xticks(rotation=0)
plt.ylim(0, 112)
plt.legend(loc="upper center", ncol=2)
plt.grid(axis="y", alpha=0.3)
for i, row in enumerate(dev_table.itertuples()):
    plt.text(i, row.iPhone / 2, f"{row.iPhone:.1f}%", ha="center", va="center", color="white", fontsize=9)
    plt.text(i, row.iPhone + row.Android / 2, f"{row.Android:.1f}%", ha="center", va="center", color="black", fontsize=9)
plt.tight_layout()
plt.savefig("images/02_device_breakdown.png", dpi=150)
plt.close()

# Chart 3: Median activity_days vs driving_days
days_df = medians[["activity_days", "driving_days"]]
x = np.arange(len(days_df.index))
width = 0.35

plt.figure(figsize=(7.5, 4.5))
plt.bar(x - width / 2, days_df["activity_days"], width, label="Activity Days", color="#2c3e50")
plt.bar(x + width / 2, days_df["driving_days"], width, label="Driving Days", color="#16a085")
for i in range(len(x)):
    plt.text(i - width / 2, days_df["activity_days"].iloc[i] + 0.5, f"{days_df['activity_days'].iloc[i]:.0f}", ha="center", fontsize=9)
    plt.text(i + width / 2, days_df["driving_days"].iloc[i] + 0.5, f"{days_df['driving_days'].iloc[i]:.0f}", ha="center", fontsize=9)
plt.title("Median Active Days & Driving Days (Last Month)")
plt.ylabel("Days")
plt.xticks(x, days_df.index.str.title())
plt.ylim(0, 22)
plt.legend()
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig("images/03_driving_days_comparison.png", dpi=150)
plt.close()

# Chart 4: Median km per driving day & drives per driving day
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.5))

labels_clean = extra_medians.index.str.title()
colors = ["#c0392b", "#2b7a78"]

ax1.bar(labels_clean, extra_medians["km_per_driving_day"], color=colors, width=0.5)
ax1.set_title("Median km per Driving Day")
ax1.set_ylabel("Kilometers")
ax1.set_ylim(0, extra_medians["km_per_driving_day"].max() * 1.2)
ax1.grid(axis="y", alpha=0.3)
for i, val in enumerate(extra_medians["km_per_driving_day"]):
    ax1.text(i, val + 20, f"{val:.0f} km", ha="center", fontsize=9)

ax2.bar(labels_clean, extra_medians["drives_per_driving_day"], color=colors, width=0.5)
ax2.set_title("Median Drives per Driving Day")
ax2.set_ylabel("Drives")
ax2.set_ylim(0, extra_medians["drives_per_driving_day"].max() * 1.2)
ax2.grid(axis="y", alpha=0.3)
for i, val in enumerate(extra_medians["drives_per_driving_day"]):
    ax2.text(i, val + 0.3, f"{val:.1f}", ha="center", fontsize=9)

plt.tight_layout()
plt.savefig("images/04_km_and_drives_per_day.png", dpi=150)
plt.close()

# 8. Also check days since onboarding (quick extra insight)
print("\nMedian n_days_after_onboarding by label:")
print(medians["n_days_after_onboarding"])

print("\nDone! Saved 4 charts to images/")
