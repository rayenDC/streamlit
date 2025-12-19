# report.py — Premium Steam Report (Vivid 2025)
# Updates per request:
# - Remove "Anomalies — Expensive but Low Score" and "Correlation Table"
# - Big correlation heatmap spanning both columns
# - Price vs Score caps price at 150 (150+ bucket mapped to 150 on chart)
# - Free vs Paid uses MEDIANS, plots only columns that exist (handles missing 'ccu')
# - Top Genres (single-genre only) median revenue_proxy
# - Genre-pair heatmap (median revenue_proxy for pairs of top genres)
# - Negative vs revenue_proxy + Positive vs revenue_proxy scatter with r
# - "About the Data" section with Dataset Overview + Sample of 20
# - Robust paths; chart auto-fallbacks

import os, base64, traceback, math
from pathlib import Path
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")  # headless
import matplotlib.pyplot as plt

# ---------- paths (robust regardless of CWD) ----------
ROOT        = Path(__file__).parent.resolve()
DATA_PATH   = ROOT / "data" / "steam_clean.csv"
CHART_DIR   = ROOT / "charts"
REPORT_DIR  = ROOT / "reports"
REPORT_FILE = REPORT_DIR / "steam_report.html"

CHART_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)
p = str  # stringify Path


# ---------- helpers ----------
def log(msg: str):
    print("•", msg)

def embed_png(path: Path) -> str:
    """Embed a PNG as base64 <img>. If missing, show a placeholder."""
    if not path.exists():
        name = path.name
        return f"<div class='empty'><div class='empty-icon'>{icon('image')}</div><div>Chart not found: <code>{name}</code></div></div>"
    with open(path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode("ascii")
    return f'<img src="data:image/png;base64,{b64}" alt="{path.name}" />'

def df_html(dfi, index=True):
    if dfi is None: return "<p class='muted'>Not available.</p>"
    if isinstance(dfi, pd.Series): dfi = dfi.to_frame("value")
    if hasattr(dfi, "__len__") and len(dfi) == 0: return "<p class='muted'>No data.</p>"
    return dfi.to_html(border=0, classes="table", index=index, justify="left", escape=False)

def save_scatter_xy(df, x, y, title, outfile, cap=None, annotate_r=False):
    cols = [x, y]
    if not set(cols) <= set(df.columns): 
        log(f"skip {title} — missing cols")
        return False
    d = df[cols].dropna().copy()
    if d.empty: 
        log(f"skip {title} — empty")
        return False
    if cap is not None:
        d[x] = d[x].clip(upper=cap)
    fig, ax = plt.subplots(figsize=(8,6))
    ax.scatter(d[x], d[y], alpha=0.35, s=16)
    ax.set_title(title)
    ax.set_xlabel(x.replace("_"," ").title())
    ax.set_ylabel(y.replace("_"," ").title())
    if annotate_r:
        try:
            r = float(d[x].corr(d[y]))
            ax.set_title(f"{title}  (r = {r:.3f})")
        except Exception:
            pass
    fig.tight_layout()
    fig.savefig(p(outfile), dpi=120)
    plt.close(fig)
    log(f"saved {outfile}")
    return True

def save_scatter_two(df, x1, x2, y, title, outfile, cap=None, cap_quantile=0.98, annotate_r=True):
  """Plot two x-series against the same y on one scatter plot, with simple outlier handling.

  - Clips each axis to the provided numeric cap or to the given quantile (default 0.98).
  - Computes and displays Pearson r for each series (on the unclipped values where possible).
  """
  cols = {x1, x2, y}
  if not cols <= set(df.columns):
    log(f"skip {title} — missing cols")
    return False
  d = df[[x1, x2, y]].dropna().copy()
  if d.empty:
    log(f"skip {title} — empty")
    return False

  # compute clipping thresholds
  def quantile_cap(series, q):
    try:
      return float(series.quantile(q))
    except Exception:
      return None

  cap_x1 = cap if cap is not None else quantile_cap(d[x1], cap_quantile)
  cap_x2 = cap if cap is not None else quantile_cap(d[x2], cap_quantile)
  cap_y  = cap if cap is not None else quantile_cap(d[y], cap_quantile)

  dplot = d.copy()
  if cap_x1 is not None:
    dplot[x1] = dplot[x1].clip(upper=cap_x1)
  if cap_x2 is not None:
    dplot[x2] = dplot[x2].clip(upper=cap_x2)
  if cap_y is not None:
    dplot[y] = dplot[y].clip(upper=cap_y)

  fig, ax = plt.subplots(figsize=(9,6))
  ax.scatter(dplot[x1], dplot[y], alpha=0.45, s=18, c="tab:red", label="Negative")
  ax.scatter(dplot[x2], dplot[y], alpha=0.45, s=18, c="tab:green", label="Positive")
  ax.set_title(title)
  ax.set_xlabel("Reviews")
  ax.set_ylabel(y.replace("_"," ").title())

  # annotate Pearson r (computed on available numeric pairs)
  if annotate_r:
    try:
      r1 = float(d[x1].corr(d[y]))
      r2 = float(d[x2].corr(d[y]))
      ax.legend(title=f"{x1} r={r1:.3f}    {x2} r={r2:.3f}")
    except Exception:
      ax.legend()
  else:
    ax.legend()

  # show caps as dashed lines if we clipped
  if cap_x1 is not None:
    ax.axvline(cap_x1, color="tab:red", linestyle="--", linewidth=0.8, alpha=0.6)
  if cap_x2 is not None:
    ax.axvline(cap_x2, color="tab:green", linestyle="--", linewidth=0.8, alpha=0.6)
  if cap_y is not None:
    ax.axhline(cap_y, color="#888888", linestyle="--", linewidth=0.7, alpha=0.5)

  fig.tight_layout()
  fig.savefig(p(outfile), dpi=120)
  plt.close(fig)
  log(f"saved {outfile}")
  return True

def save_barh(series: pd.Series, title: str, outfile: Path):
    if series is None or series.empty:
        log(f"skip {title} — no data")
        return False
    s = series.sort_values().head(30) if len(series) > 30 else series.sort_values()
    fig, ax = plt.subplots(figsize=(10, max(5, 0.35*len(s))))
    s.plot(kind="barh", ax=ax)
    ax.set_title(title)
    ax.set_xlabel("")
    fig.tight_layout()
    fig.savefig(p(outfile), dpi=120)
    plt.close(fig)
    log(f"saved {outfile}")
    return True

def save_corr_heatmap(corr_df: pd.DataFrame, out_path: Path, title="Correlation Heatmap", big=False) -> bool:
    if corr_df is None or corr_df.empty:
        log("skip correlation heatmap — no numeric data")
        return False
    labels = corr_df.columns.tolist()
    w = max(12 if big else 8, len(labels)*0.8 if big else len(labels)*0.6)
    h = max(9 if big else 6, len(labels)*0.8 if big else len(labels)*0.6)
    fig, ax = plt.subplots(figsize=(w, h))
    cax = ax.imshow(corr_df.values, interpolation="nearest")
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticklabels(labels)
    ax.set_title(title)
    fig.colorbar(cax, ax=ax, fraction=0.046, pad=0.04)
    # annotate cells
    for i in range(len(labels)):
        for j in range(len(labels)):
            val = corr_df.values[i, j]
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=8, color="black")
    fig.tight_layout()
    fig.savefig(p(out_path), dpi=120)
    plt.close(fig)
    log(f"saved {out_path}")
    return True

def icon(name: str) -> str:
    svgs = {
        "image":  "<svg viewBox='0 0 24 24' width='18' height='18' fill='currentColor'><path d='M21 19V5a2 2 0 0 0-2-2H5a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h14a2 2 0 0 0 2-2Zm-2 0H5V5h14v14ZM8 11a2 2 0 1 0 0-4 2 2 0 0 0 0 4Zm11 6-5-7-4 5-2-3-4 5h15Z'/></svg>",
        "heat":  "<svg viewBox='0 0 24 24' width='18' height='18' fill='currentColor'><path d='M3 3h18v2H3zM3 7h14v2H3zM3 11h10v2H3zM3 15h6v2H3zM3 19h2v2H3z'/></svg>",
        "chart": "<svg viewBox='0 0 24 24' width='18' height='18' fill='currentColor'><path d='M4 22h16v-2H4V4H2v18h2Zm14-2V8h-2v12h2ZM10 20V12H8v8h2Zm4 0v-5h-2v5h2Z'/></svg>",
        "spark": "<svg viewBox='0 0 24 24' width='18' height='18' fill='currentColor'><path d='m3 13 4-4 4 6 4-8 6 10-2 1-4-7-4 8-4-6-2 2Z'/></svg>",
        "info":  "<svg viewBox='0 0 24 24' width='18' height='18' fill='currentColor'><path d='M12 2a10 10 0 1 0 .001 20.001A10 10 0 0 0 12 2Zm1 15h-2v-6h2v6Zm0-8h-2V7h2v2Z'/></svg>"
    }
    return f"<span class='ico'>{svgs.get(name,'')}</span>"


try:
    # ---------- Load ----------
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Could not find {p(DATA_PATH)}. Run your prep step first.")

    df = pd.read_csv(p(DATA_PATH))

    # numeric coercions
    for c in ["userscore","ccu","required_age","positive","negative","review_score",
              "metacritic","price_usd","release_year","discount"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    # ---------- Overview ----------
    n_rows, n_cols = df.shape
    n_publishers = df["publisher"].nunique() if "publisher" in df.columns else None
    n_devs       = df["developer"].nunique() if "developer" in df.columns else None
    n_free       = int(df["is_free"].fillna(False).sum()) if "is_free" in df.columns else None

    # correlations / metrics
    corr_df = df.corr(numeric_only=True).round(3)
    corr_price_score = None
    if {"price_usd","userscore"} <= set(df.columns):
        s = df[["price_usd","userscore"]].dropna()
        if not s.empty:
            corr_price_score = float(s.corr("pearson").iloc[0,1])

    # engagement / revenue_proxy
    df["engagement"] = (df.get("positive", 0).fillna(0) + df.get("negative", 0).fillna(0)) if ("positive" in df.columns or "negative" in df.columns) else np.nan
    if "price_usd" in df.columns:
        df["revenue_proxy"] = df["price_usd"].fillna(0) * df["engagement"].fillna(0)

    # normalize genres
    if "genres" in df.columns:
        def normalize_genres(val):
            if isinstance(val, (list, tuple, set)): return [str(x).strip() for x in val if str(x).strip()]
            if isinstance(val, str) and val.strip():
                if ";" in val: return [t.strip() for t in val.split(";") if t.strip()]
                return [val.strip()]
            return np.nan
        df["genres_norm"] = df["genres"].apply(normalize_genres)
    else:
        df["genres_norm"] = np.nan

    # ---------- Derived: Top single-genre revenue ----------
    top_single_genre_rev = None
    if {"genres_norm","revenue_proxy"} <= set(df.columns):
        g1 = df[df["genres_norm"].apply(lambda x: isinstance(x, list) and len(x)==1)].copy()
        if not g1.empty:
            g1["only_genre"] = g1["genres_norm"].apply(lambda l: l[0])
            top_single_genre_rev = g1.groupby("only_genre")["revenue_proxy"].median().sort_values(ascending=False).head(20)

    # ---------- Genre pair heatmap (median revenue_proxy) ----------
    pair_heat_path = CHART_DIR / "genre_pair_heatmap.png"
    def save_genre_pair_heatmap():
        if not {"genres_norm","revenue_proxy"} <= set(df.columns): 
            return False
        g = df.explode("genres_norm")
        ser = g["genres_norm"].dropna().astype(str).str.strip()
        if ser.empty: 
            return False
        top_genres = ser.value_counts().head(15).index.tolist()
        # build matrix
        pivot_genres = top_genres
        mat = pd.DataFrame(index=pivot_genres, columns=pivot_genres, dtype=float)
        for i, gi in enumerate(pivot_genres):
            mask_i = df["genres_norm"].apply(lambda xs: isinstance(xs,list) and gi in xs)
            for j, gj in enumerate(pivot_genres):
                mask_j = df["genres_norm"].apply(lambda xs: isinstance(xs,list) and gj in xs)
                mask = mask_i & mask_j
                vals = df.loc[mask, "revenue_proxy"].dropna()
                mat.iloc[i,j] = float(vals.median()) if not vals.empty else np.nan
        # heatmap
        return save_corr_heatmap(mat.fillna(0), pair_heat_path, title="Median Revenue Proxy — Genre Pairs", big=False)
    save_genre_pair_heatmap()

    # ---------- Charts paths ----------
    corr_png_big         = CHART_DIR / "correlation_heatmap_big.png"
    price_vs_rating_png  = CHART_DIR / "price_vs_rating_capped.png"
    price_dist_png       = CHART_DIR / "price_distribution.png"
    free_vs_paid_png     = CHART_DIR / "free_vs_paid_medians.png"
    top_single_png       = CHART_DIR / "top_single_genre_rev.png"
    neg_vs_rev_png       = CHART_DIR / "negative_vs_revenue_proxy.png"
    pos_vs_rev_png       = CHART_DIR / "positive_vs_revenue_proxy.png"
    combined_rev_png     = CHART_DIR / "pos_neg_vs_revenue_proxy.png"
    releases_year_png    = CHART_DIR / "releases_per_year_detailed.png"  # reuse if you already generate it
    pair_heat_png        = pair_heat_path

    # ---------- Generate/refresh charts ----------
    # Big correlation heatmap
    save_corr_heatmap(corr_df, corr_png_big, title="Correlation Heatmap", big=True)

    # Price distribution (trim to 98% for viz)
    if "price_usd" in df.columns:
        s = df["price_usd"].dropna()
        if not s.empty:
            fig, ax = plt.subplots(figsize=(8,5))
            s.clip(upper=s.quantile(0.98)).hist(bins=40, ax=ax)
            ax.set_title("Distribution of Game Prices (trimmed 98th percentile)")
            ax.set_xlabel("Price (USD)"); ax.set_ylabel("Count")
            fig.tight_layout(); fig.savefig(p(price_dist_png), dpi=120); plt.close(fig); log(f"saved {price_dist_png}")

    # Price vs User Score — CAP at 150 (150+ shown at 150)
    if {"price_usd","userscore"} <= set(df.columns):
        # we’ll clip to 150; points above 150 become 150
        save_scatter_xy(df, "price_usd", "userscore",
                        "Price vs User Score (prices > 150 shown at 150+)", price_vs_rating_png,
                        cap=150, annotate_r=True)

    # Free vs Paid — MEDIANS; only plot what exists (avoid ccu errors)
    if "is_free" in df.columns:
        df["is_free"] = df["is_free"].fillna(False).astype(bool)
        cols = [c for c in ["userscore","ccu"] if c in df.columns]
        if cols:
            tmp = df.groupby("is_free")[cols].median(numeric_only=True).round(2)
            if not tmp.empty:
                fig, ax = plt.subplots(figsize=(8,5))
                tmp.plot(kind="bar", ax=ax)
                ax.set_title("Free vs Paid — Median Values (Only available metrics)")
                ax.set_ylabel("Median")
                fig.tight_layout(); fig.savefig(p(free_vs_paid_png), dpi=120); plt.close(fig); log(f"saved {free_vs_paid_png}")

    # Top single-genre revenue_proxy
    if top_single_genre_rev is not None:
        save_barh(top_single_genre_rev, "Top Single-Genre — Median Revenue Proxy", top_single_png)

    # Negative & Positive vs revenue_proxy: combined chart with outlier clipping
    has_neg = "negative" in df.columns
    has_pos = "positive" in df.columns
    if "revenue_proxy" in df.columns:
        if has_neg and has_pos:
            save_scatter_two(df, "negative", "positive", "revenue_proxy",
                             "Negative & Positive Reviews vs Revenue Proxy (98th pct clipped)",
                             combined_rev_png, cap_quantile=0.98, annotate_r=True)
        else:
            # fallback to single plots if only one series exists
            if has_neg:
                save_scatter_xy(df, "negative", "revenue_proxy",
                                "Negative Reviews vs Revenue Proxy", neg_vs_rev_png, annotate_r=True)
            if has_pos:
                save_scatter_xy(df, "positive", "revenue_proxy",
                                "Positive Reviews vs Revenue Proxy", pos_vs_rev_png, annotate_r=True)

    # ---------- Tables for “About the Data” ----------
    column_summary = pd.DataFrame({
        "column": df.columns,
        "dtype": df.dtypes.astype(str).values,
        "non_null": df.notna().sum().values,
    })
    column_summary["missing"]   = n_rows - column_summary["non_null"]
    column_summary["missing_%"] = (column_summary["missing"] / n_rows * 100).round(2)

    overview_html = f"<p><b>Shape:</b> {n_rows:,} rows × {n_cols} columns</p>"
    column_summary_html = df_html(column_summary, index=False)
    sample20_html = df_html(df.head(20), index=True)

    # ---------- CSS ----------
    css = """
    :root{
      --bg1:#0e1020; --bg2:#0a0c18; --card:#13162a; --ink:#f8fbff; --muted:#aeb6c7; --line:#1f2440;
      --accent:#19c3c9; --accent2:#8a5cff; --chip:#1a213a; --glow:rgba(137,92,255,.35);
      --ok:#34c759; --warn:#ffd60a; --bad:#ff453a;
    }
    *{box-sizing:border-box}
    body{
      margin:0; padding:44px 20px; color:var(--ink);
      background: radial-gradient(1200px 600px at 20% -10%, rgba(137,92,255,.18), transparent 60%),
                  radial-gradient(1000px 600px at 120% 10%, rgba(25,195,201,.16), transparent 55%),
                  linear-gradient(180deg,var(--bg1),var(--bg2));
      font-family: ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, "Helvetica Neue", Arial;
    }
    .shell{max-width:1200px; margin:0 auto}
    header{
      position:sticky; top:0; z-index:10; backdrop-filter:saturate(160%) blur(14px);
      background:rgba(10,12,24,.55); border-bottom:1px solid var(--line); padding:14px 0; margin:-44px -20px 30px
    }
    .title{max-width:1200px; margin:0 auto; padding:0 20px; display:flex; gap:12px; align-items:center}
    .dot{width:10px;height:10px;border-radius:999px;background:linear-gradient(90deg,var(--accent),var(--accent2));
      box-shadow:0 0 22px var(--glow); animation:pulse 2.2s infinite}
    @keyframes pulse{0%{transform:scale(1)}50%{transform:scale(1.18)}100%{transform:scale(1)}}
    h1{font-size:28px; font-weight:800; letter-spacing:.2px; margin:0}

    .kpis{display:flex; flex-wrap:wrap; gap:10px; margin:18px 0 28px}
    .badge{
      display:flex; gap:8px; align-items:center; background:linear-gradient(180deg,#1a1f3a,#12162a);
      border:1px solid var(--line); color:var(--ink); padding:10px 12px; border-radius:12px; font-weight:700;
      box-shadow:inset 0 1px 0 rgba(255,255,255,.06), 0 10px 24px rgba(0,0,0,.3);
    }
    .badge .ico{opacity:.95}

    .grid{display:grid; gap:18px}
    .row{display:grid; gap:18px; grid-template-columns:1fr;}
    @media(min-width:880px){ .row{ grid-template-columns:1fr 1fr; } }

    .card{
      background:linear-gradient(180deg,rgba(23,27,55,.9),rgba(16,19,38,.92));
      border:1px solid var(--line); border-radius:18px;
      padding:16px 16px 12px;
      box-shadow:
        0 12px 32px rgba(0,0,0,.35),
        inset 0 1px 0 rgba(255,255,255,.05);
      transition:transform .18s ease, box-shadow .18s ease, border-color .18s ease;
    }
    .card:hover{transform:translateY(-2px); box-shadow:0 16px 36px rgba(0,0,0,.42); border-color:#2a3260}
    .wide{grid-column:1 / -1;} /* span both columns */
    h2{font-size:20px; margin:6px 6px 12px; display:flex; gap:8px; align-items:center}
    .muted{color:var(--muted)}
    img{
      max-width:100%; height:auto; display:block; border-radius:14px; border:1px solid var(--line);
      transition: transform .2s ease, box-shadow .2s ease; box-shadow:0 6px 16px rgba(0,0,0,.28);
    }
    img:hover{ transform: scale(1.01); box-shadow:0 10px 26px rgba(0,0,0,.38) }
    .scroll{overflow:auto; max-width:100%}
    .table{width:100%; border-collapse:collapse; font-size:13px; color:var(--ink); background:transparent}
    .table thead th{position:sticky; top:0; background:#191f3a; color:#e7ebff; font-weight:800}
    .table th,.table td{border-bottom:1px solid var(--line); padding:10px 8px; text-align:left; vertical-align:top}
    .hint{font-size:12px; color:var(--muted); margin:6px 6px 12px}
    .callout{
      border-left:3px solid var(--accent); padding:10px 12px;
      background:linear-gradient(180deg,rgba(25,195,201,.08),rgba(137,92,255,.06));
      border-radius:10px; margin:6px
    }
    .empty{display:flex; gap:10px; align-items:center; padding:12px; border:1px dashed var(--line);
      border-radius:12px; color:var(--muted); background:rgba(20,24,44,.5)}
    .ico{display:inline-flex; vertical-align:middle}
    code{background:#151b33; padding:2px 6px; border-radius:6px; border:1px solid var(--line)}
    """

    # ---------- HTML ----------
    html = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>Steam Insights — Premium Report</title>
<meta name="viewport" content="width=device-width, initial-scale=1" />
<style>{css}</style>
</head>
<body>
  <header><div class="title"><div class="dot"></div><h1>Steam Insights — Premium Report</h1></div></header>
  <div class="shell">
    <div class="kpis">
      <div class="badge">{icon('spark')} Games: {n_rows:,}</div>
      <div class="badge">{icon('chart')} Publishers: {n_publishers if n_publishers is not None else "—"}</div>
      <div class="badge">{icon('chart')} Developers: {n_devs if n_devs is not None else "—"}</div>
      <div class="badge">{icon('chart')} Free titles: {n_free if n_free is not None else "—"}</div>
      <div class="badge">{icon('heat')} Price↔Score corr: {round(corr_price_score,3) if corr_price_score is not None else "—"}</div>
    </div>

    <!-- BIG heatmap replaces correlation table and its old spot -->
    <div class="card wide">
      <h2>{icon('heat')} Correlation Heatmap</h2>
      <div class="hint">Shows linear relationships between numeric columns (Pearson). Enlarged to fill the page width.</div>
      {embed_png(corr_png_big)}
    </div>

    <div class="row">
      <div class="card">
        <h2>{icon('image')} Price vs User Score (≤ 150 shown; 150+ bucketed)</h2>
        {embed_png(price_vs_rating_png)}
      </div>
      <div class="card">
        <h2>{icon('image')} Price Distribution</h2>
        {embed_png(price_dist_png)}
      </div>
    </div>

    <div class="row">
      <div class="card">
        <h2>{icon('image')} Free vs Paid — Medians</h2>
        {embed_png(free_vs_paid_png)}
      </div>
      <div class="card">
        <h2>{icon('chart')} Top Single-Genre — Median Revenue Proxy</h2>
        <div class="hint">Only games that have exactly one genre are included (e.g., pure “Action”).</div>
        {embed_png(top_single_png)}
      </div>
    </div>

    <div class="row">
      <div class="card">
        <h2>{icon('heat')} Genre Pair Heatmap (Median Revenue Proxy)</h2>
        <div class="hint">What happens when you combine two popular genres?</div>
        {embed_png(pair_heat_png)}
      </div>
      <div class="card">
        <h2>{icon('image')} Releases per Year</h2>
        {embed_png(releases_year_png)}
      </div>
    </div>

    <div class="row">
      <div class="card">
        <h2>{icon('image')} Negative Reviews vs Revenue Proxy</h2>
        {embed_png(neg_vs_rev_png)}
      </div>
      <div class="card">
        <h2>{icon('image')} Positive Reviews vs Revenue Proxy</h2>
        {embed_png(pos_vs_rev_png)}
      </div>
    </div>

    <div class="card">
      <h2>{icon('spark')} Anomalies — Free but Huge Engagement</h2>
      <div class="hint">Free titles with engagement (positive+negative) in the top 5%.</div>
      <div class="scroll">{df_html(
          df.assign(engagement=df["engagement"])
            .query("is_free == True")
            .assign(_pct=lambda d: d["engagement"].rank(pct=True))
            .query("_pct >= 0.95")
            .sort_values("engagement", ascending=False)[["appid","game_name","engagement","publisher"]]
            .head(15)
        , index=False)}</div>
    </div>

    <div class="card">
      <h2>{icon('info')} About the Data</h2>
      {overview_html}
      <div class="hint">Columns present in <b>steam_clean.csv</b> after preprocessing; missing % helps you judge data quality.</div>
      <div class="scroll">{column_summary_html}</div>
      <h2 style="margin-top:18px">{icon('image')} Sample of 20 Games (all columns)</h2>
      <div class="scroll">{sample20_html}</div>
    </div>

  </div>
</body>
</html>
"""

    with open(p(REPORT_FILE), "w", encoding="utf-8") as f:
        f.write(html)

    print(f"✅ Report created: {p(REPORT_FILE)}")

except Exception as e:
    print("\n❌ ERROR while generating report:")
    print(type(e).__name__, "—", e)
    print("Traceback:")
    print(traceback.format_exc())

# Try to auto-open on Windows (ignored if PowerShell context fails)
try:
    os.startfile(p(REPORT_FILE))  # type: ignore[attr-defined]
except Exception:
    print(f"👉 Open manually: {p(REPORT_FILE)}")
