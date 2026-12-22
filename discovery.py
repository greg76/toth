# %% imports, constants, helper functions

import json
import re
from functools import cache

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from IPython.display import display
from matplotlib.ticker import EngFormatter
from pandas.core.frame import DataFrame

from charts import LINTER_DESCRIPTION_PATTERN, category_query, conn
from fetch import KIND_SPECS, KindSpec, fetch_json, metadata_index


@cache
def current_catalog(kind: KindSpec) -> dict[str, list[dict]]:
    catalog = json.loads(fetch_json(f"https://formulae.brew.sh/api/{kind.name}.json"))
    return metadata_index(catalog, kind)


def snapshot_counts(kind: KindSpec, date: str | None):
    return conn.execute(
        """
        SELECT names.name, counts.count
        FROM counts JOIN names ON names.name_id = counts.name_id
        WHERE counts.kind_id = ? AND counts.date = ?
        """,
        (kind.kind_id, date),
    )


def top_trend(df: DataFrame, title: str | None = None, *, log_scale: bool = False) -> None:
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
    if log_scale:
        ax.set_yscale("log")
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


# %% linters and static analysers to review

df_linter_candidates = pd.read_sql_query(
    """
    SELECT names.name, names.kind_id, names.description, names.homepage,
           counts.count AS latest_installs
    FROM names
    LEFT JOIN counts ON counts.name_id = names.name_id
                    AND counts.date = (SELECT MAX(date) FROM counts)
    WHERE names.description REGEXP ?
    ORDER BY latest_installs DESC, names.name, names.kind_id
    """,
    conn,
    params=(LINTER_DESCRIPTION_PATTERN,),
)
display(df_linter_candidates)


# %% top command-line email clients

# Include known clients whose formula descriptions omit explicit terminal wording.
email_client_names = {
    "alot",
    "alpine",
    "googleworkspace-cli",
    "mailutils",
    "mutt",
    "neomutt",
    "nmh",
    "s-nail",
}
email_client_description = re.compile(
    r"\b(?:(?:e-?|g)mail[\s-]+(?:client|reader)|client for the Notmuch email system)\b",
    re.IGNORECASE,
)
terminal_description = re.compile(
    r"\b(?:terminal|CLI|TUI|command[ -]line|text[ -]mode)\b", re.IGNORECASE
)

formula_kind = next(kind for kind in KIND_SPECS if kind.name == "formula")
latest_formula_date = conn.execute("SELECT MAX(date) FROM counts WHERE kind_id = 0").fetchone()[0]
formula_packages = current_catalog(formula_kind)
email_records = []
for observed_name, count in snapshot_counts(formula_kind, latest_formula_date):
    matches = formula_packages.get(observed_name, [])
    if len(matches) != 1 or matches[0].get("disabled") is not False:
        continue
    formula = matches[0]
    name = formula["name"]
    description = formula.get("desc") or ""
    if name in email_client_names or (
        email_client_description.search(description)
        and terminal_description.search(description)
    ):
        email_records.append(
            (name, description, formula.get("homepage") or "", count)
        )

email_columns = ["name", "description", "homepage"]
df_email_clients = (
    pd.DataFrame(email_records, columns=[*email_columns, "count"])
    .groupby(email_columns, as_index=False)
    .sum()
    .sort_values(["count", "name"], ascending=[False, True])
    .head(10)
    .reset_index(drop=True)
)
display(df_email_clients)


# %% static website generators

# Established reference tools (summaries, not necessarily Homebrew descriptions):
# Hugo: configurable static site generator.
# Zola: static site generator with templates, Sass, and content processing built in.
# Zensical: static site generator for project documentation.
# Jekyll: generates static websites and blogs from text files and templates.
# Eleventy: static site generator supporting multiple template languages.
# Gatsby: React-based framework for generating static websites.
# Hexo: blog framework that generates static websites from Markdown.
# Pelican: Python static site generator for blogs and other websites.
#
# Match site/blog wording together with generation wording in either order.
# Names and Markdown alone do not identify static site generators.
static_site_subject = r"\b(?:static[\s-]+(?:web[\s-]*)?sites?|blogs?|blogging)\b"
static_site_generation = r"\bgenerat(?:or|ors|e|es|ing|ion)\b"
static_site_pattern = re.compile(
    rf"{static_site_subject}.*{static_site_generation}"
    rf"|{static_site_generation}.*{static_site_subject}",
    re.IGNORECASE,
)

# Search the current catalogs so new packages can appear before their first
# archived count. The windows overlap, so the sum is for ranking.
static_site_records = []
for kind in KIND_SPECS:
    packages = current_catalog(kind)
    identity = "token" if kind.name == "cask" else "name"
    candidates = {}
    for name, matches in packages.items():
        if len(matches) != 1:
            continue
        package = matches[0]
        if package[identity] != name or package.get("disabled") is not False:
            continue
        description = package.get("desc") or ""
        if static_site_pattern.search(description):
            candidates[name] = (description, package.get("homepage") or "")

    totals = {}
    for observed_name, count in conn.execute(
        """
        SELECT names.name, SUM(counts.count)
        FROM names JOIN counts ON counts.name_id = names.name_id
        WHERE names.kind_id = ?
        GROUP BY names.name_id
        """,
        (kind.kind_id,),
    ):
        matches = packages.get(observed_name, [])
        if len(matches) != 1:
            continue
        name = matches[0][identity]
        if name in candidates:
            totals[name] = totals.get(name, 0) + count

    for name, (description, homepage) in candidates.items():
        static_site_records.append((name, description, homepage, kind.name, totals.get(name)))

df_static_site_generators = (
    pd.DataFrame(
        static_site_records, columns=["name", "description", "homepage", "kind", "total_count"]
    )
    .astype({"total_count": "Int64"})
    .sort_values(["total_count", "name", "kind"], ascending=[False, True, True])
    .reset_index(drop=True)
)
display(df_static_site_generators)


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

# Use a shared snapshot date and check availability against both official catalogs.
latest_game_date = conn.execute(
    "SELECT MAX(date) FROM totals WHERE formula_total IS NOT NULL AND cask_total IS NOT NULL"
).fetchone()[0]
game_records = []
for kind in KIND_SPECS:
    packages = current_catalog(kind)
    identity = "token" if kind.name == "cask" else "name"
    for observed_name, count in snapshot_counts(kind, latest_game_date):
        matches = packages.get(observed_name, [])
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
                    count,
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


# %% top 25 formulae matching resource and monitoring descriptions

monitor_subject = re.compile(
    r"\b(?:resources?|apple silicon|perf(?:ormance)?|process(?:es)?|activity)\b",
    re.IGNORECASE,
)
monitor_tool = re.compile(r"\b(?:monitors?|viewers?)\b", re.IGNORECASE)
monitor_records = []
for observed_name, count in snapshot_counts(formula_kind, latest_formula_date):
    matches = formula_packages.get(observed_name, [])
    if len(matches) != 1 or matches[0].get("disabled") is not False:
        continue
    formula = matches[0]
    description = formula.get("desc") or ""
    if (
        formula["name"] != "csview"
        and monitor_subject.search(description)
        and monitor_tool.search(description)
    ):
        monitor_records.append((formula["name"], description, count))

df_monitor_formulae = (
    pd.DataFrame(monitor_records, columns=["name", "description", "count"])
    .groupby(["name", "description"], as_index=False)
    .sum()
    .sort_values(["count", "name"], ascending=[False, True])
    .head(25)
    .reset_index(drop=True)
)
display(df_monitor_formulae)

monitor_top_names = set(df_monitor_formulae.head(10)["name"])
monitor_aliases = {
    alias: matches[0]["name"] for alias, matches in formula_packages.items()
    if len(matches) == 1 and matches[0]["name"] in monitor_top_names
}
if monitor_aliases:
    placeholders = ', '.join('?' for _ in monitor_aliases)
    monitor_history = conn.execute(
        f"""
        SELECT counts.date, names.name, counts.count
        FROM names JOIN counts ON counts.name_id = names.name_id
        WHERE names.kind_id = 0 AND names.name IN ({placeholders})
        ORDER BY counts.date
        """,
        tuple(monitor_aliases),
    )
    df_monitor_history = (
        pd.DataFrame(
            [(date, monitor_aliases[name], count) for date, name, count in monitor_history],
            columns=["date", "name", "count"],
        )
        .groupby(["date", "name"], as_index=False)
        .sum()
    )
    top_trend(
        df_monitor_history[df_monitor_history["count"] > 0].copy(),
        "Top 10 monitoring formulae · 30-day installs on request",
        log_scale=True,
    )


# %% Command-line shells

df = pd.read_sql_query(category_query("Command-line shells"), conn)
if not df.empty:
    top_trend(df, "Command-line shells")


# %% Compression tools

df = pd.read_sql_query(category_query("Compression tools"), conn)
if not df.empty:
    top_trend(df, "Compression tools")


# %% Fonts

df = pd.read_sql_query(category_query("Fonts"), conn)
if not df.empty:
    top_trend(df, "Fonts")


# %% Diagrams as code

df = pd.read_sql_query(category_query("Diagrams as code"), conn)
if not df.empty:
    top_trend(df, "Diagrams as code")


# %% Search tools

df = pd.read_sql_query(category_query("Search tools"), conn)
if not df.empty:
    top_trend(df, "Search tools")
