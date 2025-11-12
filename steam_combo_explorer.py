
import streamlit as st
import pandas as pd
import numpy as np
from itertools import combinations

st.set_page_config(page_title="Steam Tag Combo Explorer (2024–2025)", layout="wide")

@st.cache_data(show_spinner=False)
def load_games(path):
    usecols = [
        "name","steam_appid","release_date","price","genres","categories","platforms",
        "followers","total_reviews","estimated_revenue","estimated_wishlists"
    ]
    df = pd.read_csv(path, usecols=usecols, low_memory=False)
    df["release_date"] = pd.to_datetime(df["release_date"], errors="coerce")
    for c in ["price","followers","total_reviews","estimated_revenue","estimated_wishlists"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df

def tokenize(s):
    if pd.isna(s): return []
    return [t.strip() for t in str(s).split(",") if t.strip()]

def parse_platforms(s):
    s = str(s).lower()
    return pd.Series({
        "on_windows": "windows" in s,
        "on_mac": "mac" in s,
        "on_linux": "linux" in s,
    })

def build_tags(df, use_genres, use_categories):
    g = df["genres"].apply(tokenize) if use_genres else [[] for _ in range(len(df))]
    c = df["categories"].apply(tokenize) if use_categories else [[] for _ in range(len(df))]
    tags = []
    for gi, ci in zip(g, c):
        tags.append(sorted(set(gi + ci)))
    return tags

def include_all(selected, tags):
    return all(t in tags for t in selected)

def exclude_any(excluded, tags):
    return any(t in tags for t in excluded)

def filter_games(df, year_min, year_max, price_min, price_max, use_genres, use_categories,
                 include_tags, exclude_tags, require_platforms):
    work = df.copy()
    work = work[(work["release_date"].dt.year>=year_min) & (work["release_date"].dt.year<=year_max)]
    work = work[(work["price"]>=price_min) & (work["price"]<=price_max)]
    plat = work["platforms"].apply(parse_platforms)
    work = pd.concat([work, plat], axis=1)
    # platforms
    for key, required in require_platforms.items():
        if required:
            work = work[work[key]]
    # tags
    work["__tags"] = build_tags(work, use_genres, use_categories)
    if include_tags:
        work = work[work["__tags"].apply(lambda t: include_all(include_tags, t))]
    if exclude_tags:
        work = work[~work["__tags"].apply(lambda t: exclude_any(exclude_tags, t))]
    return work

def compute_combos(df, combo_k=2, min_count=25):
    # build combos from __tags
    df = df.copy()
    df = df[df["__tags"].apply(lambda ts: len(ts)>=combo_k)]
    def combos_of(ts, k):
        return [tuple(sorted(x)) for x in combinations(ts, k)]
    df["__combos"] = df["__tags"].apply(lambda ts: combos_of(ts, combo_k))
    exploded = df.explode("__combos").dropna(subset=["__combos"])
    if exploded.empty:
        return pd.DataFrame()
    keys = [f"tag_{i+1}" for i in range(combo_k)]
    exploded[keys] = pd.DataFrame(exploded["__combos"].tolist(), index=exploded.index)
    def agg_block(x):
        est = x["estimated_revenue"].dropna()
        return pd.Series({
            "count": len(x),
            "med_price": x["price"].median(),
            "med_reviews": x["total_reviews"].median(),
            "p75_rev": est.quantile(0.75) if len(est) else np.nan,
            "p90_rev": est.quantile(0.90) if len(est) else np.nan,
            "share_ge_40k": float((est>=40000).mean()) if len(est) else np.nan,
            "share_ge_60k": float((est>=60000).mean()) if len(est) else np.nan,
        })
    grp = exploded.groupby(keys).apply(agg_block).reset_index()
    grp = grp[grp["count"]>=min_count].sort_values(["share_ge_60k","p90_rev","count"], ascending=False)
    return grp

def mk_link(appid):
    try:
        i = int(appid)
        return f"https://store.steampowered.com/app/{i}"
    except:
        return None

# Sidebar – file inputs & global filters
st.sidebar.header("Data source")
default_games = "feb-25-released-games.csv"
games_path = st.sidebar.text_input("Games CSV path", value=default_games)
year_min, year_max = st.sidebar.slider("Release year range", 2024, 2025, (2024, 2025))
price_min, price_max = st.sidebar.slider("Price range (USD)", 0.0, 60.0, (0.0, 4.99), step=0.5)

st.sidebar.header("Tags")
use_genres = st.sidebar.checkbox("Use Genres", value=True)
use_categories = st.sidebar.checkbox("Use Categories", value=True)

st.sidebar.header("Platforms (require)")
require_platforms = {
    "on_windows": st.sidebar.checkbox("Windows", value=True),
    "on_mac": st.sidebar.checkbox("Mac", value=False),
    "on_linux": st.sidebar.checkbox("Linux", value=False),
}

st.sidebar.header("Combo builder")
combo_k = st.sidebar.selectbox("Combo size (k tags)", options=[2,3], index=0)
min_combo_count = st.sidebar.number_input("Min games per combo", min_value=5, max_value=500, value=25, step=5)

with st.spinner("Loading data..."):
    df = load_games(games_path)

# Build a tag vocabulary for UI
df["__tags"] = build_tags(df, use_genres, use_categories)
all_tags = sorted({t for row in df["__tags"] for t in row})

st.header("Steam Tag Combo Explorer (2024–2025)")
st.caption("Pick tags, filter, sort, and export. Works best with your provided CSV.")

# Tag filters
include_tags = st.multiselect("Include ALL of these tags", options=all_tags, default=[])
exclude_tags = st.multiselect("Exclude ANY of these tags", options=all_tags, default=[])

# Filtered games table
work = filter_games(df, year_min, year_max, price_min, price_max, use_genres, use_categories,
                    include_tags, exclude_tags, require_platforms)

st.subheader("Filtered games")
left, right = st.columns([3,1])
with right:
    sort_col = st.selectbox("Sort by", options=[
        "estimated_revenue","total_reviews","followers","price","release_date","name"
    ], index=0)
    ascending = st.checkbox("Ascending sort", value=False)
    top_n = st.number_input("Show top N rows", min_value=10, max_value=5000, value=200, step=10)

disp = work.copy()
disp["steam_link"] = disp["steam_appid"].apply(mk_link)
disp = disp.sort_values(sort_col, ascending=ascending).head(top_n)

with left:
    st.dataframe(disp[[
        "name","release_date","price","followers","total_reviews","estimated_revenue","steam_link","genres","categories"
    ]], use_container_width=True)

# Download
csv_bytes = disp.to_csv(index=False).encode("utf-8")
st.download_button("Download filtered CSV", data=csv_bytes, file_name="filtered_games.csv", mime="text/csv")

st.divider()

# Combo analysis
st.subheader(f"Tag combo performance (k={combo_k})")
combo_df = compute_combos(work, combo_k=combo_k, min_count=min_combo_count)
if combo_df.empty:
    st.info("No combos met the minimum count with the current filters. Try reducing min count or widening filters.")
else:
    # Sorting controls
    c1, c2, c3 = st.columns([1,1,1])
    with c1:
        combo_sort = st.selectbox("Sort combos by", options=[
            "share_ge_60k","share_ge_40k","p90_rev","p75_rev","count","med_reviews"
        ], index=0)
    with c2:
        combo_asc = st.checkbox("Ascending", value=False)
    with c3:
        combo_topn = st.number_input("Show top N combos", min_value=5, max_value=1000, value=100, step=5)

    keys = [c for c in combo_df.columns if c.startswith("tag_")]
    show_cols = keys + ["count","med_price","med_reviews","p75_rev","p90_rev","share_ge_40k","share_ge_60k"]
    combo_view = combo_df.sort_values(combo_sort, ascending=combo_asc).head(combo_topn)
    st.dataframe(combo_view[show_cols], use_container_width=True)

    # Click-to-drill: choose a combo and list the exact games
    st.markdown("### Drill into a combo")
    if len(keys) == 2:
        pick = st.selectbox("Pick a 2-tag combo", options=[tuple(x) for x in combo_view[keys].itertuples(index=False, name=None)])
    else:
        pick = st.selectbox("Pick a 3-tag combo", options=[tuple(x) for x in combo_view[keys].itertuples(index=False, name=None)])

    if pick:
        # Filter games that have ALL selected tags
        want = set(pick)
        detail = work[work["__tags"].apply(lambda ts: want.issubset(set(ts)))].copy()
        detail["steam_link"] = detail["steam_appid"].apply(mk_link)
        st.write(f"Games matching combo {pick} (N={len(detail)})")
        st.dataframe(detail[[
            "name","release_date","price","followers","total_reviews","estimated_revenue","steam_link","genres","categories"
        ]].sort_values("estimated_revenue", ascending=False), use_container_width=True)
        st.download_button("Download games for this combo", data=detail.to_csv(index=False).encode("utf-8"),
                           file_name="combo_games.csv", mime="text/csv")

st.sidebar.caption("Tip: Start wide (many tags allowed), then tighten with include/exclude and price/year filters.")
