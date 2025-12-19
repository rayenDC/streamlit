# analysis_kaggle.py — optional chart builder (same paths/fallbacks used by report.py)

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

ROOT   = Path(__file__).parent.resolve()
DATA   = ROOT / "data" / "steam_clean.csv"
CHARTS = ROOT / "charts"
CHARTS.mkdir(parents=True, exist_ok=True)
p = str

df = pd.read_csv(p(DATA))

for c in ["price_usd","userscore","ccu","positive","negative","required_age","release_year"]:
    if c in df.columns:
        df[c] = pd.to_numeric(df[c], errors="coerce")

# 1) Price distribution
if "price_usd" in df.columns:
    s = df["price_usd"].dropna()
    if not s.empty:
        fig, ax = plt.subplots(figsize=(8,5))
        s.clip(upper=s.quantile(0.98)).hist(bins=40, ax=ax)
        ax.set_title("Distribution of Game Prices (trimmed 98th percentile)")
        ax.set_xlabel("Price (USD)"); ax.set_ylabel("Count")
        fig.tight_layout(); fig.savefig(p(CHARTS / "price_distribution.png")); plt.close(fig)
        print("✅ charts/price_distribution.png")

# 2) Price vs User Score
if {"price_usd","userscore"} <= set(df.columns):
    s = df[["price_usd","userscore"]].dropna()
    if not s.empty:
        fig, ax = plt.subplots(figsize=(8,6))
        ax.scatter(s["price_usd"], s["userscore"], alpha=0.3)
        ax.set_title("Price vs User Score"); ax.set_xlabel("Price (USD)"); ax.set_ylabel("User Score")
        fig.tight_layout(); fig.savefig(p(CHARTS / "price_vs_rating.png")); plt.close(fig)
        print("✅ charts/price_vs_rating.png")

# 3) Free vs Paid (Avg Score & Avg CCU)
if "is_free" in df.columns:
    df["is_free"] = df["is_free"].fillna(False).astype(bool)
    cols = [c for c in ["userscore","ccu"] if c in df.columns]
    if cols:
        stats = df.groupby("is_free")[cols].mean().round(2)
        fig, ax = plt.subplots(figsize=(8,5))
        stats.plot(kind="bar", ax=ax)
        ax.set_title("Free vs Paid Games (Averages)"); ax.set_ylabel("Average Value")
        fig.tight_layout(); fig.savefig(p(CHARTS / "free_vs_paid.png")); plt.close(fig)
        print("✅ charts/free_vs_paid.png")

# 4) Median Price per Genre
if {"genres","price_usd"} <= set(df.columns):
    g = df.copy()
    def norm_genres(val):
        if isinstance(val, list): return val
        if isinstance(val, str) and val.strip():
            return [t.strip() for t in val.split(";")]
        return np.nan
    g["genres"] = g["genres"].apply(norm_genres)
    g = g.explode("genres")
    ser = g["genres"].dropna().astype(str).str.strip()
    ser = ser[ser != ""]
    if not ser.empty and "price_usd" in g.columns:
        genre_price = g.groupby("genres")["price_usd"].median().sort_values(ascending=False).head(15)
        fig, ax = plt.subplots(figsize=(9,6))
        genre_price.sort_values().plot(kind="barh", ax=ax)
        ax.set_title("Median Price per Genre"); ax.set_xlabel("Price (USD)")
        fig.tight_layout(); fig.savefig(p(CHARTS / "median_price_genre.png")); plt.close(fig)
        print("✅ charts/median_price_genre.png")

# 5) Releases per Year
if "release_year" in df.columns:
    years = pd.to_numeric(df["release_year"], errors="coerce").dropna().astype(int)
    years = years[(years >= 1980) & (years <= 2025)]
    year_count = years.value_counts().sort_index()
    if not year_count.empty:
        fig, ax = plt.subplots(figsize=(10,5))
        year_count.plot(kind="bar", ax=ax)
        ax.set_title("Games Released per Year"); ax.set_xlabel("Year"); ax.set_ylabel("Game Count")
        fig.tight_layout(); fig.savefig(p(CHARTS / "releases_per_year_detailed.png")); plt.close(fig)
        print("✅ charts/releases_per_year_detailed.png")

print("🎉 Charts ready in ./charts")
