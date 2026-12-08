# %% imports, constants, helper functions

import json
import re

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from IPython.display import display
from matplotlib.ticker import EngFormatter
from pandas.core.frame import DataFrame

from charts import (
    CLOUD_CLI_ALIASES,
    CLOUD_CLI_PACKAGES,
    ChartType,
    conn,
    get_chart_data,
    get_descriptions,
)
from fetch import (
    DUMPS_DIR,
    KIND_SPECS,
    MIN_INSTALLS,
    dump_path,
    fetch_json,
    metadata_index,
    parse_num,
    read_dump,
)

descriptions = get_descriptions()

def top_trend(
    df: DataFrame, title: str | None = None, *, y_scale: str = "linear"
) -> None:
    df["date"] = pd.to_datetime(df["date"], format="%Y%m%d")
    latest_date = df["date"].max()

    # order names by their value on the last date (descending)
    last_values = df[df["date"] == latest_date].set_index("name")["count"]
    order = last_values.sort_values(ascending=False).index.tolist()

    # names with no data on the last date go at the end
    order += [n for n in df["name"].unique() if n not in order]

    plt.figure(figsize=(9, 4), layout="constrained")
    ax = sns.lineplot(
        data=df,
        x="date",
        y="count",
        hue="name",
        hue_order=order,
        style="name",
        markers=True,
        dashes=False,
    )
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1))
    ax.set_yscale(y_scale)
    ax.yaxis.set_major_formatter(EngFormatter())
    plt.xticks(rotation=90)
    plt.ylabel("Installs")
    plt.title(f"{title if title else 'Top list'}")
    plt.show()


# %% total install counts from SQLite

df_totals = pd.read_sql_query(
    """
    SELECT 'formula_install_on_request' AS name, date, formula_total AS count
    FROM totals WHERE formula_total IS NOT NULL
    UNION ALL
    SELECT 'cask_install' AS name, date, cask_total AS count
    FROM totals WHERE cask_total IS NOT NULL
    ORDER BY date, name
    """,
    conn,
)
top_trend(df_totals, "Total Installs over Time by Category")


# %% menubar apps

query = r"""
SELECT names.name, names.description, names.homepage,
       COALESCE(totals.total_count, 0) AS total_count
FROM names
LEFT JOIN (
    SELECT name_id, SUM(count) AS total_count
    FROM counts
    GROUP BY name_id
) AS totals ON totals.name_id = names.name_id
WHERE names.description REGEXP '(?i)menu\s*bar'
ORDER BY total_count DESC, names.name, names.kind_id
"""
df = pd.read_sql_query(query, conn)
display(df)


# %% static website generators

# Established reference tools (summaries, not necessarily Homebrew descriptions):
# Hugo: configurable static site generator.
# Zola: static site generator with templates, Sass, and content processing built in.
# Jekyll: generates static websites and blogs from text files and templates.
# Eleventy: static site generator supporting multiple template languages.
# Gatsby: React-based framework for generating static websites.
# Hexo: blog framework that generates static websites from Markdown.
# Pelican: Python static site generator for blogs and other websites.
#
# Database exploration: explicit static-site wording, broader website/blog
# generation wording, and Markdown/documentation searches all found Hugo and
# Zola as general-purpose static site generators. The other reference tools
# above have no entries. MkDocs and sphinx-doc are documentation generators;
# astro here is an unrelated Airflow tool. Neither names nor Markdown alone
# reliably identify this category.
#
# Match site/blog wording together with generation wording in either order.
# This discovers similarly described tools without a package-name allowlist.
# Descriptions that only say "framework" or "publishing" may be missed;
# results are candidates for review, not a complete inventory.
static_site_subject = r"\b(?:static[\s-]+(?:web[\s-]*)?sites?|blogs?|blogging)\b"
static_site_generation = r"\bgenerat(?:or|ors|e|es|ing|ion)\b"
static_site_pattern = (
    rf"(?i){static_site_subject}.*{static_site_generation}"
    rf"|{static_site_generation}.*{static_site_subject}"
)

query = """
SELECT names.name, names.description, names.homepage,
       COALESCE(totals.total_count, 0) AS total_count
FROM names
LEFT JOIN (
    SELECT name_id, SUM(count) AS total_count
    FROM counts
    GROUP BY name_id
) AS totals ON totals.name_id = names.name_id
WHERE names.description REGEXP ?
ORDER BY total_count DESC, names.name, names.kind_id
"""
# Follow the menubar block's ranking. These are sums of overlapping rolling
# 30-day snapshots, not distinct installs over the whole observation period.
df_static_site_generators = pd.read_sql_query(
    query, conn, params=(static_site_pattern,)
)
display(df_static_site_generators)


# %% cloud platform CLIs

# Reviewed CLIs for provisioning public cloud infrastructure or deploying apps
# to managed runtimes. Shared packages such as gcloud-cli have one series
# because Homebrew does not report which services their commands are used for.
# The shared OpenStack client covers Rackspace and other OpenStack clouds.
# Use paired archives so each date covers both kinds, including below-cutoff
# events and both sides of Azure's formula-to-cask migration.
cloud_dumps = {
    kind.name: {
        path.name.removesuffix(f"{kind.name}.zst"): path
        for path in DUMPS_DIR.glob(f"*{kind.name}.zst")
    }
    for kind in KIND_SPECS
}
cloud_snapshot_dates = sorted(
    set.intersection(*(set(paths) for paths in cloud_dumps.values()))
)
cloud_records = []
for snapshot_date in cloud_snapshot_dates:
    for kind in KIND_SPECS:
        for item in read_dump(cloud_dumps[kind.name][snapshot_date])["items"]:
            package = item[kind.name]
            cli_name = CLOUD_CLI_ALIASES.get(package, package)
            if cli_name in CLOUD_CLI_PACKAGES:
                cloud_records.append((snapshot_date, cli_name, parse_num(item["count"])))

df_cloud_provider_clis = (
    pd.DataFrame(cloud_records, columns=["date", "name", "count"])
    .groupby(["date", "name"], as_index=False)["count"]
    .sum()
)
cloud_metadata = pd.read_sql_query(
    f"""
    SELECT name, MAX(description) AS description, MAX(homepage) AS homepage
    FROM names WHERE name IN ({", ".join("?" for _ in CLOUD_CLI_PACKAGES)})
    GROUP BY name
    """,
    conn,
    params=tuple(CLOUD_CLI_PACKAGES),
)
latest_cloud_date = max(cloud_snapshot_dates, default=None)
latest_cloud_counts = df_cloud_provider_clis.loc[
    df_cloud_provider_clis["date"].eq(latest_cloud_date), ["name", "count"]
]
latest_cloud_provider_clis = (
    pd.DataFrame(CLOUD_CLI_PACKAGES.items(), columns=["name", "provider"])
    .merge(latest_cloud_counts, on="name", how="left")
    .merge(cloud_metadata, on="name", how="left")
    .assign(date=latest_cloud_date, count=lambda table: table["count"].astype("Int64"))
    .sort_values(["count", "name"], ascending=[False, True])
    [["provider", "name", "description", "homepage", "date", "count"]]
)
# A missing table count means the package was absent from the paired snapshot.
display(latest_cloud_provider_clis.reset_index(drop=True))
charted_cloud_clis = latest_cloud_provider_clis.loc[
    latest_cloud_provider_clis["count"].ge(MIN_INSTALLS), "name"
]
cloud_trends = df_cloud_provider_clis.loc[
    df_cloud_provider_clis["name"].isin(charted_cloud_clis)
].copy()
if not cloud_trends.empty:
    top_trend(
        cloud_trends, "Cloud platform CLIs · 30-day Homebrew installs", y_scale="log"
    )


# %% top 25 games available through Homebrew

# Some playable titles and dedicated clients have descriptions that omit
# explicit game wording. Use kind and canonical token for these exceptions.
game_titles = {
    ("formula", "chocolate-doom"),
    ("formula", "unciv"),
    ("cask", "eve-online"),
    ("cask", "luanti"),
    ("cask", "openra"),
    ("cask", "roblox"),
    ("cask", "runelite"),
}
game_description = re.compile(
    r"\b(?:game|rogue-?like|dungeon crawler|nethack)(?:$| (?:based on|like)\b)"
    r"|\btetris(?: clone)?$",
    re.IGNORECASE,
)

# Use a shared date and read the full archives, which retain counts below
# SQLite's cutoff. Check current availability against both official catalogs.
game_snapshot_dates = [
    {path.stem.removesuffix(kind.name) for path in DUMPS_DIR.glob(f"*{kind.name}.zst")}
    for kind in KIND_SPECS
]
latest_game_date = max(set.intersection(*game_snapshot_dates))
game_records = []
for kind in KIND_SPECS:
    catalog = json.loads(fetch_json(f"https://formulae.brew.sh/api/{kind.name}.json"))
    packages = metadata_index(catalog, kind)
    snapshot = read_dump(dump_path(DUMPS_DIR, latest_game_date, kind.name))
    identity = "token" if kind.name == "cask" else "name"
    for item in snapshot["items"]:
        matches = packages.get(item[kind.name], [])
        if len(matches) != 1 or matches[0].get("disabled") is not False:
            continue
        package = matches[0]
        name = package[identity]
        description = package.get("desc") or ""
        if (kind.name, name) in game_titles or game_description.search(description):
            game_records.append(
                (
                    kind.name,
                    name,
                    description,
                    package.get("homepage") or "",
                    latest_game_date,
                    parse_num(item["count"]),
                )
            )

game_columns = ["kind", "name", "description", "homepage", "date"]
df_top_games = (
    pd.DataFrame(game_records, columns=[*game_columns, "count"])
    .groupby(game_columns, as_index=False)
    .sum()
    .sort_values(["count", "name", "kind"], ascending=[False, True, True])
    .head(25)
    .reset_index(drop=True)
)
display(df_top_games)


# %% top 10 diagramming formulae

df_diagramming_formulae = pd.read_sql_query(
    r"""
    WITH latest_snapshot AS (
        SELECT MAX(date) AS date FROM counts WHERE kind_id = 0
    ),
    top_formulae AS (
        SELECT names.name_id, names.name, names.description, names.homepage
        FROM names
        JOIN counts ON counts.name_id = names.name_id
        JOIN latest_snapshot ON counts.date = latest_snapshot.date
        WHERE names.kind_id = 0 AND (
            names.description REGEXP '(?i)\b(?:diagrams?|diagramming|flowcharts?|uml|graph (?:visuali[sz]ation|layout|rendering))\b'
            OR names.name IN ('mermaid-cli', 'merman-cli')
        )
        ORDER BY counts.count DESC, names.name
        LIMIT 10
    )
    SELECT counts.date, top_formulae.name, counts.count,
           top_formulae.description, top_formulae.homepage
    FROM counts
    JOIN top_formulae ON counts.name_id = top_formulae.name_id
    ORDER BY counts.date, counts.count DESC, top_formulae.name
    """,
    conn,
)
# Rank the table by the latest rolling 30-day snapshot and plot all stored snapshots.
latest_diagramming = df_diagramming_formulae.loc[
    df_diagramming_formulae["date"] == df_diagramming_formulae["date"].max(),
    ["name", "description", "homepage", "date", "count"],
]
display(latest_diagramming.reset_index(drop=True))
if not df_diagramming_formulae.empty:
    top_trend(df_diagramming_formulae, "Diagramming formulae · 30-day installs on request")


# %% top 10 formulae with git in their description

query = r"""
SELECT names.name, names.description, names.homepage,
       SUM(counts.count) AS total_count
FROM names
JOIN counts ON counts.name_id = names.name_id
WHERE names.kind_id = 0
  AND names.description REGEXP '(?i)\bgit\b'
GROUP BY names.name_id
ORDER BY total_count DESC, names.name
LIMIT 10
"""
# Rank by summed snapshots, as in the discovery blocks above.
df_git_packages = pd.read_sql_query(query, conn)
display(df_git_packages)


# %% published charts

for chart in get_chart_data():
    if chart.chart_type == ChartType.BAR:
        plt.figure(figsize=(9, 4), layout="constrained")
        sns.barplot(x=chart.value_column, y="name", data=chart.df)
        plt.ylabel("Package name")
        plt.xlabel(chart.value_label)
        plt.title(chart.title)
        plt.show()
    elif chart.chart_type == ChartType.LINE:
        top_trend(chart.df, title=chart.title)


# %% load libraries for  clustering descriptions

import hdbscan
import numpy as np
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import squareform
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_distances, euclidean_distances

# %% load and enrich top brew packages with their descriptions

TOP_LIMIT = 500
MIN_CLUSTER_SIZE = 5
MIN_SAMPLES = 2

df = pd.read_sql_query(
    f"""
    SELECT names.name, count
    FROM counts
    JOIN names ON names.name_id = counts.name_id
    WHERE counts.date = (SELECT MAX(date) FROM counts)
    ORDER BY counts.count DESC
    LIMIT {TOP_LIMIT};
    """,
    conn,
)

df["desc"] = df["name"].map(descriptions).fillna("").str.strip()

missing_descriptions = df.loc[df["desc"].eq("")].copy()
print(f"Excluded {len(missing_descriptions)} packages without descriptions:")
display(missing_descriptions)
# Keep row positions aligned with embeddings after excluding missing descriptions.
df = df.loc[df["desc"].ne("")].reset_index(drop=True)

display(df)


# %% sentence transformer based clustering

# 1. Setup & Embeddings

if len(df) < MIN_CLUSTER_SIZE:
    raise ValueError("Too few packages with descriptions to cluster.")

model = SentenceTransformer("all-MiniLM-L6-v2")
embeddings = model.encode(df["desc"].tolist(), normalize_embeddings=True)

# 2. HDBSCAN Clustering via Precomputed Cosine Distance

distance_matrix = cosine_distances(embeddings).astype("float64")
clusterer = hdbscan.HDBSCAN(
    min_cluster_size=MIN_CLUSTER_SIZE,
    min_samples=MIN_SAMPLES,
    metric="precomputed",
    cluster_selection_method="eom",
)
df["cluster"] = clusterer.fit_predict(distance_matrix)
print(
    f"{df.loc[df['cluster'] != -1, 'cluster'].nunique()} clusters; "
    f"{df['cluster'].eq(-1).sum()} of {len(df)} described packages unclustered."
)

# 3. Function to Extract Top Keywords Per Cluster


# Fit once across all described packages so common corpus terms get less weight.
vec = TfidfVectorizer(stop_words="english")
try:
    tfidf_matrix = vec.fit_transform(df["desc"])
except ValueError as error:
    if "empty vocabulary" not in str(error):
        raise
    tfidf_matrix = None


def get_cluster_keywords(row_indices, top_n=3):
    """Summarize a cluster using TF-IDF weights from the full corpus."""
    if tfidf_matrix is None:
        return "General"

    scores = np.asarray(tfidf_matrix[row_indices].mean(axis=0)).ravel()
    words = vec.get_feature_names_out()
    top_indices = scores.argsort()[::-1]
    top_indices = top_indices[scores[top_indices] > 0][:top_n]
    return ", ".join(words[top_indices]) or "General"


# 4. Generate Summary DataFrame (Ordered by total download counts)

cluster_summary = []

for cluster_id, group in df.groupby("cluster"):
    # Sort individual packages inside the cluster by count descending
    sorted_group = group.sort_values(by="count", ascending=False)

    if cluster_id == -1:
        label = "Noise / Outliers (Unclustered)"
    else:
        keywords = get_cluster_keywords(sorted_group.index.to_numpy(), top_n=3)
        label = f"Cluster {cluster_id}: [{keywords}]"

    cluster_summary.append(
        {
            "cluster_id": cluster_id,
            "cluster_description": label,
            "total_downloads": sorted_group["count"].sum(),
            "item_count": len(sorted_group),
            "names": sorted_group["name"].tolist(),
        }
    )

summary_df = pd.DataFrame(cluster_summary)

# Separate valid clusters from noise (-1) and rank by total downloads
outliers = summary_df[summary_df["cluster_id"] == -1]
valid_clusters = summary_df[summary_df["cluster_id"] != -1].sort_values(
    by="total_downloads", ascending=False
)
summary_df = pd.concat([valid_clusters, outliers], ignore_index=True)

# Display results nicely
display(summary_df)


# %% visualize how close the clusters are to each other

from sklearn.manifold import MDS

# 1. Compute a centroid embedding per cluster (skip noise, id == -1)
centroids = {}
for cluster_id, group in df[df["cluster"] != -1].groupby("cluster"):
    centroids[cluster_id] = embeddings[group.index].mean(axis=0)

cluster_ids = sorted(centroids)

if len(cluster_ids) < 2:
    print("Need at least 2 non-noise clusters to compare.")
else:
    centroid_matrix = np.vstack([centroids[c] for c in cluster_ids])
    centroid_distances = cosine_distances(centroid_matrix)
    # Remove numerical asymmetry before converting to condensed distances.
    centroid_distances = (centroid_distances + centroid_distances.T) / 2
    np.fill_diagonal(centroid_distances, 0)

    # Human-readable labels: reuse the TF-IDF keywords from summary_df
    label_map = dict(zip(summary_df["cluster_id"], summary_df["cluster_description"]))
    labels = []
    for cid in cluster_ids:
        kw = label_map[cid].split("[")[-1].rstrip("]")  # extract keyword part
        labels.append(f"C{cid}: {kw[:40]}")

    n = len(labels)

    # Average linkage orders similar clusters together without changing values.
    order = leaves_list(
        linkage(squareform(centroid_distances), method="average", optimal_ordering=True)
    )
    ordered_labels = [labels[i] for i in order]
    heatmap_size = max(8, 0.35 * n)
    fig, hax = plt.subplots(figsize=(heatmap_size + 3, heatmap_size))
    sns.heatmap(
        centroid_distances[np.ix_(order, order)],
        xticklabels=ordered_labels,
        yticklabels=ordered_labels,
        cmap="viridis",
        vmin=0,
        vmax=2,
        square=True,
        cbar_kws={"label": "Cosine distance (0 = identical direction; 2 = opposite)"},
        ax=hax,
    )
    hax.set_title("Cluster centroid distances (lower = more similar)")
    hax.tick_params(axis="both", labelsize=9)
    plt.setp(hax.get_xticklabels(), rotation=90)
    plt.setp(hax.get_yticklabels(), rotation=0)
    fig.tight_layout()
    plt.show()

    # 2D "map" of the clusters via MDS on the centroid distance matrix
    mds = MDS(
        n_components=2,
        metric="precomputed",
        init="classical_mds",
        random_state=42,
    )
    coords = mds.fit_transform(centroid_distances)
    pairs = np.triu_indices(n, k=1)
    original_distances = centroid_distances[pairs]
    projected_distances = euclidean_distances(coords)[pairs]
    projected_sum_squares = np.sum(projected_distances**2)
    stress = (
        np.sqrt(
            np.sum((original_distances - projected_distances) ** 2)
            / projected_sum_squares
        )
        if projected_sum_squares > 0
        else float("nan")
    )
    print(f"2D projection Stress-1: {stress:.3f} (lower = less distance distortion).")

    short_labels = [f"C{cid}" for cid in cluster_ids]

    cmap = plt.get_cmap("tab20")
    colors = [cmap(i % cmap.N) for i in range(n)]

    # Scale figure height with the legend length so the scatter plot
    # gets the same vertical space as the legend
    fig_height = max(6, 0.25 * n)

    # Two-column layout: scatter on the left, legend in its own (blank)
    # axes on the right, both spanning the full figure height
    fig, (ax, lax) = plt.subplots(
        1,
        2,
        figsize=(12, fig_height),
        gridspec_kw={"width_ratios": [2.2, 1]},
    )

    ax.scatter(coords[:, 0], coords[:, 1], s=80, color=colors)
    for i, short in enumerate(short_labels):
        ax.annotate(
            short, coords[i], textcoords="offset points", xytext=(6, 4), fontsize=9
        )

    legend_handles = [
        plt.Line2D([], [], marker="o", linestyle="", color=colors[i], markersize=8)
        for i in range(n)
    ]
    lax.legend(legend_handles, labels, loc="upper left", fontsize=9, title="Clusters")
    lax.axis("off")

    ax.set_title(f"Approximate cluster map (MDS; Stress-1 = {stress:.3f})")
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("MDS 1")
    ax.set_ylabel("MDS 2")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    plt.show()
