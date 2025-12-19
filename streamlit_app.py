# streamlit_app.py
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# ---------- Paths ----------
ROOT = Path(__file__).parent.resolve()
DATA_PATH = ROOT / "data" / "steam_clean.csv"

st.set_page_config(
    page_title="Steam Insights – Streamlit",
    layout="wide",
)

# ---------- Data loading & prep (same logic as your report) ----------
@st.cache_data
def load_data():
    df = pd.read_csv(DATA_PATH)

    # Coerce numeric columns like in report.py
    for c in [
        "userscore", "ccu", "required_age", "positive", "negative",
        "review_score", "metacritic", "price_usd", "release_year", "discount"
    ]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    # Engagement & revenue_proxy (same idea as in report.py)
    if "positive" in df.columns or "negative" in df.columns:
        df["engagement"] = (
            df.get("positive", 0).fillna(0) +
            df.get("negative", 0).fillna(0)
        )
    else:
        df["engagement"] = np.nan

    if "price_usd" in df.columns:
        df["revenue_proxy"] = df["price_usd"].fillna(0) * df["engagement"].fillna(0)
    else:
        df["revenue_proxy"] = np.nan

    # Normalize genres → genres_norm (like report.py)
    if "genres" in df.columns:
        def normalize_genres(val):
            if isinstance(val, (list, tuple, set)):
                return [str(x).strip() for x in val if str(x).strip()]
            if isinstance(val, str) and val.strip():
                if ";" in val:
                    return [t.strip() for t in val.split(";") if t.strip()]
                return [val.strip()]
            return np.nan

        df["genres_norm"] = df["genres"].apply(normalize_genres)
    else:
        df["genres_norm"] = np.nan

    return df


df = load_data()
n_rows, n_cols = df.shape
n_publishers = df["publisher"].nunique() if "publisher" in df.columns else None
n_devs = df["developer"].nunique() if "developer" in df.columns else None
n_free = int(df["is_free"].fillna(False).sum()) if "is_free" in df.columns else None

# Correlation for numeric columns
numeric_df = df.select_dtypes(include=["number"])
corr_df = numeric_df.corr(numeric_only=True).round(3)

corr_price_score = None
if {"price_usd", "userscore"} <= set(df.columns):
    s = df[["price_usd", "userscore"]].dropna()
    if not s.empty:
        corr_price_score = float(s.corr("pearson").iloc[0, 1])

# ---------- Sidebar ----------
st.sidebar.title("Steam Insights")
st.sidebar.markdown("This app wraps your Kaggle Steam analysis into an interactive dashboard.")

st.sidebar.markdown("### Filters")
year_min, year_max = None, None
if "release_year" in df.columns:
    valid_years = df["release_year"].dropna().astype(int)
    if not valid_years.empty:
        year_min, year_max = int(valid_years.min()), int(valid_years.max())
        sel_year_min, sel_year_max = st.sidebar.slider(
            "Release year range",
            min_value=year_min,
            max_value=year_max,
            value=(year_min, year_max),
        )
        df = df[
            df["release_year"]
            .fillna(0)
            .between(sel_year_min, sel_year_max)
        ]

st.sidebar.markdown("---")
show_raw = st.sidebar.checkbox("Show sample of raw data", value=False)

# ---------- Main title ----------
st.title("🎮 Steam Insights – Streamlit Report")

st.caption(
    "Interactive overview of your cleaned Kaggle Steam dataset "
    "with the same ideas as `analysis_kaggle.py` and `report.py` "
    "(price distributions, scores, free vs paid, genres, etc.)."
)

# ---------- KPI row ----------
kpi_cols = st.columns(5)

kpi_cols[0].metric("Games", f"{len(df):,}")
kpi_cols[1].metric("Columns", f"{n_cols}")
kpi_cols[2].metric(
    "Publishers",
    f"{n_publishers:,}" if n_publishers is not None else "—"
)
kpi_cols[3].metric(
    "Developers",
    f"{n_devs:,}" if n_devs is not None else "—"
)
kpi_cols[4].metric(
    "Free titles",
    f"{n_free:,}" if n_free is not None else "—"
)

if corr_price_score is not None:
    st.info(f"Price ↔ User score correlation (Pearson): **{corr_price_score:.3f}**")

if show_raw:
    st.subheader("Sample of raw data")
    st.dataframe(df.head(20))

# ---------- Tabs / Sections ----------
tab_overview, tab_price, tab_free, tab_genres, tab_reviews, tab_about = st.tabs(
    [
        "Overview & Correlations",
        "Price & Scores",
        "Free vs Paid",
        "Genres",
        "Reviews & Revenue",
        "About the Data",
    ]
)

# ---------- 1) Overview & Correlations ----------
with tab_overview:
    st.subheader("Correlation heatmap (numeric columns)")

    if corr_df.empty:
        st.warning("No numeric columns available for correlation.")
    else:
        fig, ax = plt.subplots(figsize=(8, 6))
        im = ax.imshow(corr_df.values, interpolation="nearest")
        ax.set_xticks(range(len(corr_df.columns)))
        ax.set_yticks(range(len(corr_df.columns)))
        ax.set_xticklabels(corr_df.columns, rotation=45, ha="right")
        ax.set_yticklabels(corr_df.columns)
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        st.pyplot(fig, clear_figure=True)

    st.markdown("---")
    st.subheader("Releases per year")
    if "release_year" in df.columns:
        years = pd.to_numeric(df["release_year"], errors="coerce").dropna().astype(int)
        years = years[(years >= 1980) & (years <= 2025)]
        year_count = years.value_counts().sort_index()
        if year_count.empty:
            st.info("No usable release_year values found.")
        else:
            fig, ax = plt.subplots(figsize=(10, 4))
            year_count.plot(kind="bar", ax=ax)
            ax.set_xlabel("Year")
            ax.set_ylabel("Game count")
            ax.set_title("Games released per year")
            st.pyplot(fig, clear_figure=True)
    else:
        st.info("Column `release_year` not found.")

# ---------- 2) Price & Scores ----------
with tab_price:
    st.subheader("Price distribution")

    if "price_usd" in df.columns:
        s = df["price_usd"].dropna()
        if s.empty:
            st.info("No price data found.")
        else:
            fig, ax = plt.subplots(figsize=(8, 4))
            s.clip(upper=s.quantile(0.98)).hist(bins=40, ax=ax)
            ax.set_xlabel("Price (USD)")
            ax.set_ylabel("Count")
            ax.set_title("Distribution of Game Prices (trimmed 98th percentile)")
            st.pyplot(fig, clear_figure=True)
    else:
        st.info("Column `price_usd` not found.")

    st.markdown("---")
    st.subheader("Price vs user score (prices > 150 shown at 150+)")

    if {"price_usd", "userscore"} <= set(df.columns):
        d = df[["price_usd", "userscore"]].dropna().copy()
        if d.empty:
            st.info("No overlapping data for `price_usd` and `userscore`.")
        else:
            d["price_clip"] = d["price_usd"].clip(upper=150)
            fig, ax = plt.subplots(figsize=(8, 5))
            ax.scatter(d["price_clip"], d["userscore"], alpha=0.35, s=16)
            ax.set_xlabel("Price (USD, >150 → 150+)")
            ax.set_ylabel("User score")
            ax.set_title("Price vs user score (clipped at 150 USD)")
            st.pyplot(fig, clear_figure=True)
    else:
        st.info("Need both `price_usd` and `userscore` columns for this chart.")

# ---------- 3) Free vs Paid ----------
with tab_free:
    st.subheader("Free vs paid – median metrics")

    if "is_free" not in df.columns:
        st.info("Column `is_free` not found.")
    else:
        df_f = df.copy()
        df_f["is_free"] = df_f["is_free"].fillna(False).astype(bool)

        cols = [c for c in ["userscore", "ccu"] if c in df_f.columns]
        if not cols:
            st.info("No numeric metrics (like `userscore` or `ccu`) to compare.")
        else:
            med = df_f.groupby("is_free")[cols].median(numeric_only=True).round(2)
            if med.empty:
                st.info("No data for free vs paid comparison.")
            else:
                fig, ax = plt.subplots(figsize=(6, 4))
                med.plot(kind="bar", ax=ax)
                ax.set_xlabel("Is free")
                ax.set_ylabel("Median value")
                ax.set_title("Free vs paid games – median metrics")
                st.pyplot(fig, clear_figure=True)

# ---------- 4) Genres ----------
with tab_genres:
    st.subheader("Top single-genre games by median revenue_proxy")

    if {"genres_norm", "revenue_proxy"} <= set(df.columns):
        g1 = df[df["genres_norm"].apply(lambda x: isinstance(x, list) and len(x) == 1)].copy()
        if g1.empty:
            st.info("No games with exactly one genre.")
        else:
            g1["only_genre"] = g1["genres_norm"].apply(lambda l: l[0])
            top_single = (
                g1.groupby("only_genre")["revenue_proxy"]
                .median()
                .sort_values(ascending=False)
                .head(20)
            )
            fig, ax = plt.subplots(figsize=(8, max(4, 0.35 * len(top_single))))
            top_single.sort_values().plot(kind="barh", ax=ax)
            ax.set_xlabel("Median revenue proxy")
            ax.set_ylabel("Genre")
            ax.set_title("Top single-genre titles – median revenue proxy")
            st.pyplot(fig, clear_figure=True)
    else:
        st.info("Need both `genres_norm` and `revenue_proxy` for this chart.")

    st.markdown("---")
    st.subheader("Genre pair heatmap (median revenue_proxy)")

    if {"genres_norm", "revenue_proxy"} <= set(df.columns):
        g = df.explode("genres_norm")
        ser = g["genres_norm"].dropna().astype(str).str.strip()
        if ser.empty:
            st.info("No genre data available.")
        else:
            top_genres = ser.value_counts().head(15).index.tolist()
            pivot_genres = top_genres
            mat = pd.DataFrame(index=pivot_genres, columns=pivot_genres, dtype=float)

            for gi in pivot_genres:
                mask_i = df["genres_norm"].apply(
                    lambda xs: isinstance(xs, list) and gi in xs
                )
                for gj in pivot_genres:
                    mask_j = df["genres_norm"].apply(
                        lambda xs: isinstance(xs, list) and gj in xs
                    )
                    mask = mask_i & mask_j
                    vals = df.loc[mask, "revenue_proxy"].dropna()
                    mat.loc[gi, gj] = float(vals.median()) if not vals.empty else np.nan

            fig, ax = plt.subplots(figsize=(8, 6))
            im = ax.imshow(mat.fillna(0).values, interpolation="nearest")
            ax.set_xticks(range(len(pivot_genres)))
            ax.set_yticks(range(len(pivot_genres)))
            ax.set_xticklabels(pivot_genres, rotation=45, ha="right")
            ax.set_yticklabels(pivot_genres)
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            ax.set_title("Median revenue proxy – genre pairs")
            st.pyplot(fig, clear_figure=True)
    else:
        st.info("Need both `genres_norm` and `revenue_proxy` for this heatmap.")

# ---------- 5) Reviews & Revenue ----------
with tab_reviews:
    st.subheader("Negative & positive reviews vs revenue_proxy (clipped 98th percentile)")

    has_neg = "negative" in df.columns
    has_pos = "positive" in df.columns

    if "revenue_proxy" not in df.columns:
        st.info("Column `revenue_proxy` not found.")
    else:
        if not (has_neg or has_pos):
            st.info("Need `negative` or `positive` review columns for this chart.")
        else:
            cols = []
            if has_neg:
                cols.append("negative")
            if has_pos:
                cols.append("positive")
            cols.append("revenue_proxy")

            d = df[cols].dropna().copy()
            if d.empty:
                st.info("No overlapping review + revenue data.")
            else:
                # Clip outliers by 98th percentile
                for c in d.columns:
                    q = d[c].quantile(0.98)
                    d[c] = d[c].clip(upper=q)

                fig, ax = plt.subplots(figsize=(8, 5))

                if has_neg:
                    ax.scatter(
                        d["negative"],
                        d["revenue_proxy"],
                        alpha=0.45,
                        s=18,
                        label="Negative reviews",
                    )
                if has_pos:
                    ax.scatter(
                        d["positive"],
                        d["revenue_proxy"],
                        alpha=0.45,
                        s=18,
                        label="Positive reviews",
                    )

                ax.set_xlabel("Reviews")
                ax.set_ylabel("Revenue proxy")
                ax.set_title("Reviews vs revenue proxy (98th percentile clipped)")
                ax.legend()
                st.pyplot(fig, clear_figure=True)

# ---------- 6) About the data ----------
with tab_about:
    st.subheader("Column summary & missing values")

    col_summary = pd.DataFrame(
        {
            "column": df.columns,
            "dtype": df.dtypes.astype(str).values,
            "non_null": df.notna().sum().values,
        }
    )
    col_summary["missing"] = len(df) - col_summary["non_null"]
    col_summary["missing_%"] = (
        col_summary["missing"] / len(df) * 100
    ).round(2)

    st.dataframe(col_summary)

    st.markdown("---")
    st.subheader("Sample of 20 games (all columns)")
    st.dataframe(df.head(20))

    st.markdown(
        "This dataset comes from the cleaned file `steam_clean.csv`, "
        "which is created by your `prep_kaggle.py` step."
    )
