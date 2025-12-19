# prep_kaggle.py
# Converts a Kaggle Steam dataset to the schema expected by report.py

import os, sys, re
import pandas as pd
import numpy as np
from pathlib import Path

ROOT = Path(__file__).parent.resolve()
DATA_DIR = ROOT / "data"
OUT_PATH = DATA_DIR / "steam_clean.csv"

# --- 1) pick an input file ---
candidates = [
    "steam.csv",                    # nikdavis/steam-store-games
    "steam_games.csv",
    "steam_games_full.csv",
    "steam-200k.csv",
]
in_path = None
if len(sys.argv) > 1:
    in_path = Path(sys.argv[1])
else:
    for c in candidates:
        p = DATA_DIR / c
        if p.exists():
            in_path = p
            break

if not in_path or not Path(in_path).exists():
    raise FileNotFoundError(
        f"Could not find a Kaggle steam CSV in {DATA_DIR}. "
        f"Pass the path explicitly: python prep_kaggle.py data\\<yourfile>.csv"
    )

print(f"📥 Loading: {in_path}")
df = pd.read_csv(in_path)

# Normalize column names (lowercase, underscores)
df.columns = [re.sub(r"\s+", "_", c.strip().lower()) for c in df.columns]

# --- 2) build the clean frame expected by report.py ---
out = pd.DataFrame()

# appid
for k in ["appid", "app_id", "id", "steam_appid"]:
    if k in df.columns:
        out["appid"] = df[k]
        break

# game_name
for k in ["name", "title"]:
    if k in df.columns:
        out["game_name"] = df[k]
        break

# price_usd
if "price" in df.columns:
    out["price_usd"] = pd.to_numeric(df["price"], errors="coerce")
elif "price_final" in df.columns:
    out["price_usd"] = pd.to_numeric(df["price_final"], errors="coerce")

# discount (optional)
for k in ["discount", "discount_pct"]:
    if k in df.columns:
        out["discount"] = pd.to_numeric(df[k], errors="coerce")

# userscore (or derive)
if "userscore" in df.columns:
    out["userscore"] = pd.to_numeric(df["userscore"], errors="coerce")
else:
    pos = pd.to_numeric(df.get("positive_ratings"), errors="coerce")
    neg = pd.to_numeric(df.get("negative_ratings"), errors="coerce")
    total = pos.add(neg, fill_value=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(total > 0, pos / total, np.nan)
    out["userscore"] = ratio

# metacritic
if "metacritic" in df.columns:
    out["metacritic"] = pd.to_numeric(df["metacritic"], errors="coerce")

# ccu (if present)
for k in ["ccu", "concurrent_users", "peak_ccu"]:
    if k in df.columns:
        out["ccu"] = pd.to_numeric(df[k], errors="coerce")
        break

# positive / negative
if "positive_ratings" in df.columns:
    out["positive"] = pd.to_numeric(df["positive_ratings"], errors="coerce")
if "negative_ratings" in df.columns:
    out["negative"] = pd.to_numeric(df["negative_ratings"], errors="coerce")

# developer / publisher
for k in ["developer", "developers"]:
    if k in df.columns:
        out["developer"] = df[k]
        break
for k in ["publisher", "publishers"]:
    if k in df.columns:
        out["publisher"] = df[k]
        break

# is_free
if "is_free" in df.columns:
    out["is_free"] = df["is_free"].astype(str).str.lower().isin(["1","true","yes"])
else:
    if "price_usd" in out.columns:
        out["is_free"] = out["price_usd"].fillna(0) == 0

# required_age
for k in ["required_age", "min_age"]:
    if k in df.columns:
        out["required_age"] = pd.to_numeric(df[k], errors="coerce")
        break

# genres (list-like)
if "genres" in df.columns:
    g = df["genres"].astype(str).replace({"nan": None})
    out["genres"] = g.apply(lambda x: [t.strip() for t in x.split(";")] if isinstance(x, str) else np.nan)

# release_year
for k in ["release_date", "release", "release_year"]:
    if k in df.columns:
        try:
            if k == "release_year":
                out["release_year"] = pd.to_numeric(df[k], errors="coerce").astype("Int64")
            else:
                dt = pd.to_datetime(df[k], errors="coerce", utc=True)
                out["release_year"] = dt.dt.year.astype("Int64")
            break
        except Exception:
            pass

# final clean
if "appid" in out.columns:
    out = out.drop_duplicates(subset=["appid"])

order = ["appid", "game_name", "price_usd", "discount", "userscore", "metacritic",
         "ccu", "positive", "negative", "developer", "publisher",
         "genres", "is_free", "required_age", "release_year"]
out = out[[c for c in order if c in out.columns]]

DATA_DIR.mkdir(parents=True, exist_ok=True)
out.to_csv(OUT_PATH, index=False)
print(f"✅ Wrote clean file: {OUT_PATH}")
print("🔢 Rows:", len(out), "| Columns:", len(out.columns))
print("📋 Columns:", list(out.columns))
