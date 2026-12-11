"""
AABC Release 2: data cleaning and exploratory analysis.

Loads the AABC non-imaging file, cleans it, runs the exploratory checks used in the
report, and saves a one-row-per-person analysis frame for aabc_estimation.py.

Outputs (in eda_output/):
    cleaning_record.csv              every cleaning rule and how many values it changed
    availability_by_event.csv        % non-missing for key variables by visit type
    descriptives.csv                 summary statistics for numeric variables
    within_between_variation.csv     ICC and within-person SD (cleaned variables)
    figures/*.png                    plots
    analysis_frame.csv               one row per person, t0 and t1 values, exposures A and S
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

pd.set_option("display.max_columns", 50)
pd.set_option("display.width", 200)
pd.set_option("display.float_format", "{:.3f}".format)

# ---------------------------------------------------------------------------
# 0. Setup
# ---------------------------------------------------------------------------
DATA = "/Users/alainaliu/Documents/Project/data/AABC_Release2_Non-imaging_Data-XL.csv"
HEADER_SKIP = 1                      # column names are on row 2 of the file
OUT = os.path.join(os.path.dirname(os.path.dirname(DATA)), "eda_output")
FIG = os.path.join(OUT, "figures")
os.makedirs(FIG, exist_ok=True)

# Variables, grouped by node of the causal diagram
STRUCTURE = ["id_event", "id", "event", "study", "days_from_V1", "age_open", "site", "pedid"]
OUTCOMES = ["FluidIQ_Tr35_60y", "Memory_Tr35_60y", "FluidIQ_Tr60_90y", "Memory_Tr60_90y",
            "CrystIQ_Tr35_60y"]
MAIN_OUTCOMES = ["FluidIQ_Tr35_60y", "Memory_Tr35_60y"]
SLEEP_SELF = ["psqi_global", "psqi4", "psqi_com1", "psqi_com3", "psqi_com4", "psqi_inbed"]
ACTIVITY_SELF = ["ipaq_met", "ipaq_category", "ipaq7hrs", "ipaq_vigmet", "ipaq_modmet",
                 "ipaq_walkmet", "ipaq_vigmins", "ipaq_modmins", "ipaq_walkmins"]
SLEEP_DEVICE = ["cobra_meantst_hrs", "cobra_meansleepefficiency", "cobra_meanwaso",
                "cobra_avg_midsleep", "cobra_avgtimeinbed", "cobra_nights"]
MAIN_EXPOSURES = ["psqi_global", "psqi4", "log_ipaq_met_clean", "ipaq7hrs"]  # cleaned versions
BACKGROUND_CAT = ["sex", "race", "ethnicity", "education", "APOE_Genotype"]
BACKGROUND_NUM = ["aabc_baseline_adi", "income"]
HEALTH = ["cesd_score", "global01", "global09", "global10", "bmi", "hba1c", "hscrp", "psqi_com6"]
DECLINE = ["croms_cog", "diagnosis_mci_ad", "moca_sum", "tics_score"]
FUNCTION = ["tlbx_walk_2_rawscore", "tlbx_walk_4_rawscore", "tlbx_grip_dominant_score", "iadl_score"]
COMPLETENESS = ["PSQI", "IPAQ", "Actigraphy_Cobra", "CogFactors", "CESD"]

ALL_WANTED = list(dict.fromkeys(STRUCTURE + OUTCOMES + SLEEP_SELF + ACTIVITY_SELF + SLEEP_DEVICE
                                + BACKGROUND_CAT + BACKGROUND_NUM + HEALTH + DECLINE + FUNCTION
                                + COMPLETENESS))
CATEGORICAL = set(["id_event", "id", "event", "study", "site", "pedid", "race", "ethnicity",
                   "sex", "education", "APOE_Genotype", "croms_cog",
                   "diagnosis_mci_ad", "ipaq_category"] + COMPLETENESS)
EVENT_ORDER = ["V1", "V2", "V3", "V4", "F1", "F2", "F3", "AF1", "CR"]


def present(cols):
    return [c for c in cols if c in df.columns]


def event_sorted(index):
    return sorted(index, key=lambda e: EVENT_ORDER.index(e) if e in EVENT_ORDER else 99)


def show(table, title=None):
    if title:
        print(f"\n{title}")
    print(table.to_string() if hasattr(table, "to_string") else table)


def save_fig(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, name), dpi=150)
    plt.close(fig)


# Cleaning log: every rule and the number of values it changed
clean_log = []


def log_rule(step, rule, n):
    clean_log.append({"step": step, "rule": rule, "values changed": int(n)})


RANGES = {
    # ranges defined in the data dictionary
    "psqi_global": (0, 21), "psqi_com1": (0, 3), "psqi_com3": (0, 3),
    "psqi_com4": (0, 3), "psqi_com6": (0, 3), "ipaq_category": (1, 3),
    "cesd_score": (0, 60), "global01": (1, 5), "global09": (1, 5),
    "global10": (1, 11), "moca_sum": (0, 30), "aabc_baseline_adi": (1, 100),
    # physical limits
    "psqi4": (0, 24), "psqi_inbed": (0, 24), "ipaq7hrs": (0, 24),
    "ipaq_vigmins": (0, 1440), "ipaq_modmins": (0, 1440), "ipaq_walkmins": (0, 1440),
    # plausibility limits
    "bmi": (12, 70), "hba1c": (3, 20), "age_open": (30, 90),
}


def range_check(data):
    rows = []
    for c, (lo, hi) in RANGES.items():
        if c in data:
            x = data[c]
            rows.append({"variable": c, "valid_range": f"{lo}-{hi}", "n": int(x.notna().sum()),
                         "below": int((x < lo).sum()), "above": int((x > hi).sum()),
                         "min": x.min(), "max": x.max()})
    return pd.DataFrame(rows).set_index("variable")


# ---------------------------------------------------------------------------
# 1. Load the data
# ---------------------------------------------------------------------------
header = pd.read_csv(DATA, skiprows=HEADER_SKIP, nrows=0,
                     encoding="utf-8-sig").columns.str.strip().tolist()
usecols = [c for c in ALL_WANTED if c in header]
missing_cols = [c for c in ALL_WANTED if c not in header]
df = pd.read_csv(DATA, skiprows=HEADER_SKIP, low_memory=False, encoding="utf-8-sig",
                 usecols=lambda c: c.strip() in usecols)
df.columns = df.columns.str.strip()

for c in df.columns:
    if c not in CATEGORICAL:
        df[c] = pd.to_numeric(df[c], errors="coerce")
for c in present(["id", "event", "study", "site", "pedid"]):
    df[c] = df[c].astype(str).str.strip()

df = df.sort_values(["id", "days_from_V1"])
df["visit_num"] = df.groupby("id").cumcount() + 1      # 1st, 2nd, ... row for each person

print(f"Rows (person-visits): {len(df):,}   columns loaded: {len(usecols)} of {len(header)}")
print("Not found in file:", missing_cols if missing_cols else "none")

# ---------------------------------------------------------------------------
# 2. Data cleaning
# ---------------------------------------------------------------------------
# 2.1 Cutoffs
PSQI4_MAX = 24                       # hours slept per night
INBED_LO, INBED_HI = 1, 16           # hours in bed per night
SIT_MAX = 24                         # sitting hours per day
MIN_PER_DAY_MAX = 1440               # minutes of one activity type per day
WALK4_MAX_SPEED = 3.0                # m/s implied by the 4-m walk
INCOME_CODES = [0, 999, 9999, 999999]
INCOME_MIN = 5000                    # implausibly small incomes -> missing
IPAQ_MIN_BOUT, IPAQ_CAP, IPAQ_EXCLUDE = 10, 180, 960   # IPAQ short-form scoring protocol
IPAQ_TYPES = [("ipaq_vigmins", "ipaq_vigmet", 8.0), ("ipaq_modmins", "ipaq_modmet", 4.0),
              ("ipaq_walkmins", "ipaq_walkmet", 3.3)]

# 2.2 Range check before cleaning
show(range_check(df), "Range check before cleaning")

# 2.3 Impossible values -> missing
step = "impossible values"

bad = df["psqi4"] > PSQI4_MAX
show(df.loc[bad, ["id", "event", "psqi4"]], "psqi4 values above 24 h")
log_rule(step, f"psqi4 > {PSQI4_MAX} h -> missing", bad.sum())
df.loc[bad, "psqi4"] = np.nan

bad = (df["psqi_inbed"] < INBED_LO) | (df["psqi_inbed"] > INBED_HI)
log_rule(step, f"psqi_inbed outside {INBED_LO}-{INBED_HI} h -> missing", bad.sum())
df.loc[bad, "psqi_inbed"] = np.nan

bad = df["ipaq7hrs"] > SIT_MAX
log_rule(step, f"ipaq7hrs > {SIT_MAX} h -> missing", bad.sum())
df.loc[bad, "ipaq7hrs"] = np.nan

for mins, met, _ in IPAQ_TYPES:      # also blank the MET values derived from these minutes
    bad = df[mins] > MIN_PER_DAY_MAX
    log_rule(step, f"{mins} > {MIN_PER_DAY_MAX} -> missing (with {met}, ipaq_met)", bad.sum())
    df.loc[bad, [mins, met, "ipaq_met"]] = np.nan

speed = 4 / df["tlbx_walk_4_rawscore"]
bad = speed > WALK4_MAX_SPEED
log_rule(step, f"4-m walk faster than {WALK4_MAX_SPEED} m/s -> missing", bad.sum())
df.loc[bad, "tlbx_walk_4_rawscore"] = np.nan

bad = df["days_from_V1"] < 0
log_rule(step, "days_from_V1 < 0 -> missing", bad.sum())
df.loc[bad, "days_from_V1"] = np.nan

# 2.4 Recodes and missing-value codes
step = "recodes"

bad = df["moca_sum"] > 30            # education bonus pushes a perfect 30 to 31
log_rule(step, "moca_sum > 30 -> 30", bad.sum())
df.loc[bad, "moca_sum"] = 30

df["pain_0_10"] = df["global10"].replace({10: 0, 11: 10})     # 0 = no pain ... 10 = worst
log_rule(step, "global10 -> pain_0_10 (10 -> 0, 11 -> 10)", df["global10"].isin([10, 11]).sum())

for c in ["race", "ethnicity"]:
    unk = df[c].astype(str).str.lower().str.contains("unknown|not reported", na=False)
    log_rule(step, f"{c}: unknown / not reported -> missing", unk.sum())
    df.loc[unk, c] = np.nan

bad = df["income"].isin(INCOME_CODES)
log_rule(step, f"income in {INCOME_CODES} -> missing", bad.sum())
df.loc[bad, "income"] = np.nan
small = df["income"] < INCOME_MIN
log_rule(step, f"income < {INCOME_MIN} -> missing", small.sum())
df.loc[small, "income"] = np.nan
df["log_income"] = np.log(df["income"])

g = df["APOE_Genotype"]
df["apoe_e4"] = np.where(g.isna(), np.nan, g.isin([24, 34, 44]).astype(float))
log_rule(step, "apoe_e4 created (genotype 24, 34 or 44)", df["apoe_e4"].notna().sum())

# 2.5 IPAQ scoring protocol
# MET-minutes for each activity type = MET weight x minutes/day x days/week, so capping the
# minutes scales that type's MET value by the same ratio. ipaq_met is the sum of the three parts.
step = "IPAQ protocol"
ok = df["ipaq_met"].notna()
parts = df[[met for _, met, _ in IPAQ_TYPES]].fillna(0).sum(axis=1)
print(f"\nipaq_met equals sum of parts (within 1): "
      f"{(abs(df.loc[ok, 'ipaq_met'] - parts[ok]) <= 1).mean():.1%}")

bad_days = pd.Series(False, index=df.index)      # MET values implying more than 7 days/week
clean_parts = []
for mins, met, w in IPAQ_TYPES:
    m = df[mins]
    bad_days |= (df[met] / (w * m)) > 7.01
    short = (m > 0) & (m < IPAQ_MIN_BOUT)
    over = m > IPAQ_CAP
    ratio = (m.clip(upper=IPAQ_CAP) / m).where(m > 0, 1)
    clean_parts.append((df[met] * ratio).where(~short, 0).fillna(0))
    log_rule(step, f"{mins}: bouts < {IPAQ_MIN_BOUT} min -> 0", short.sum())
    log_rule(step, f"{mins}: capped at {IPAQ_CAP} min/day", over.sum())

total_mins = df[[mins for mins, _, _ in IPAQ_TYPES]].fillna(0).sum(axis=1)
exclude = total_mins > IPAQ_EXCLUDE
log_rule(step, f"total > {IPAQ_EXCLUDE} min/day -> excluded", (exclude & ok).sum())
log_rule(step, "implied days/week > 7 -> excluded", (bad_days & ok & ~exclude).sum())

df["ipaq_met_clean"] = sum(clean_parts).where(ok & ~exclude & ~bad_days)
df["log_ipaq_met_clean"] = np.log1p(df["ipaq_met_clean"])
MAX_MET = IPAQ_CAP * 7 * sum(w for _, _, w in IPAQ_TYPES)
print(f"ipaq_met_clean max: {df['ipaq_met_clean'].max():.0f} (theoretical max {MAX_MET:.0f})")

# 2.6 Cleaning record and range check after cleaning
record = pd.DataFrame(clean_log).set_index(["step", "rule"])
record.to_csv(os.path.join(OUT, "cleaning_record.csv"))
show(record, "Cleaning record (person-visit rows)")
show(range_check(df), "Range check after cleaning")

# ---------------------------------------------------------------------------
# 3. Structure and timing
# ---------------------------------------------------------------------------
print(f"\nUnique participants: {df['id'].nunique():,}")
ev = df["event"].value_counts()
show(ev.reindex(event_sorted(ev.index)).to_frame("rows"), "Rows by visit type")
ct = pd.crosstab(df["study"], df["event"])
show(ct[event_sorted(ct.columns)], "Visit types by study")
show(df.groupby("id").size().value_counts().sort_index().to_frame("participants"),
     "Rows per participant")

gap = df.groupby("id")["days_from_V1"].diff() / 365.25
show(gap.describe().to_frame("years between rows"), "Years between consecutive rows")
show(df[df["visit_num"] == 1]["age_open"].describe().to_frame("age at first row"))

fam = df.drop_duplicates("id").groupby("pedid").size()     # related participants
print(f"Families: {len(fam):,}; with >1 participant: {(fam > 1).sum():,}; "
      f"participants in those families: {fam[fam > 1].sum():,}")

# ---------------------------------------------------------------------------
# 4. Availability by visit type
# ---------------------------------------------------------------------------
key_vars = present(MAIN_OUTCOMES + MAIN_EXPOSURES + ["cobra_meantst_hrs", "cesd_score",
                   "pain_0_10", "moca_sum", "bmi", "hba1c", "tlbx_walk_2_rawscore"])
avail = df.groupby("event")[key_vars].apply(lambda g: g.notna().mean() * 100)
avail = avail.reindex(event_sorted(avail.index)).round(0)
avail.to_csv(os.path.join(OUT, "availability_by_event.csv"))
show(avail, "% non-missing by visit type")

fig, ax = plt.subplots(figsize=(1 + 0.6 * len(key_vars), 1 + 0.45 * len(avail)))
im = ax.imshow(avail.values, aspect="auto", cmap="Blues", vmin=0, vmax=100)
ax.set_xticks(range(len(key_vars)), key_vars, rotation=60, ha="right", fontsize=8)
ax.set_yticks(range(len(avail)), avail.index)
for i in range(avail.shape[0]):
    for j in range(avail.shape[1]):
        v = avail.values[i, j]
        ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=7,
                color="white" if v > 60 else "black")
fig.colorbar(im, ax=ax, label="% non-missing")
ax.set_title("Availability by visit type")
save_fig(fig, "availability_by_event.png")

# ---------------------------------------------------------------------------
# 5. Longitudinal sample size: outcome and exposure on the same row
# ---------------------------------------------------------------------------
rows = {}
for o in present(MAIN_OUTCOMES):
    for e in present(MAIN_EXPOSURES):
        both = df[o].notna() & df[e].notna()
        per_person = both.groupby(df["id"]).sum()
        rows[f"{o} + {e}"] = {"rows_with_both": int(both.sum()),
                              "people_>=1": int((per_person >= 1).sum()),
                              "people_>=2": int((per_person >= 2).sum()),
                              "people_>=3": int((per_person >= 3).sum())}
show(pd.DataFrame(rows).T, "Rows and people with outcome and exposure measured together")

# ---------------------------------------------------------------------------
# 6. Descriptives
# ---------------------------------------------------------------------------
num_cols = [c for c in df.columns if c not in CATEGORICAL and c != "visit_num"
            and pd.api.types.is_numeric_dtype(df[c])]
desc = df[num_cols].describe(percentiles=[.01, .25, .5, .75, .99]).T
desc["%missing"] = df[num_cols].isna().mean() * 100
desc.to_csv(os.path.join(OUT, "descriptives.csv"))
show(desc, "Numeric variables")

# categorical variables: one row per person, except ipaq_category, which changes by visit
for c in present(BACKGROUND_CAT + ["ipaq_category", "croms_cog", "diagnosis_mci_ad", "site"]):
    base = df if c == "ipaq_category" else df.drop_duplicates("id")
    show(base[c].value_counts(dropna=False).head(15).to_frame("n"), c)

hist_cols = present(MAIN_OUTCOMES + MAIN_EXPOSURES + ["cobra_meantst_hrs"])
ncol = 4
nrow = int(np.ceil(len(hist_cols) / ncol))
fig, axes = plt.subplots(nrow, ncol, figsize=(4 * ncol, 3 * nrow))
for ax, c in zip(np.ravel(axes), hist_cols):
    ax.hist(df[c].dropna(), bins=40)
    ax.set_title(c, fontsize=9)
for ax in np.ravel(axes)[len(hist_cols):]:
    ax.axis("off")
save_fig(fig, "histograms.png")

# ---------------------------------------------------------------------------
# 7. Within- vs between-person variation (ICC), cleaned variables
#    Actigraphy is excluded because it was measured only once per person.
# ---------------------------------------------------------------------------
def icc_oneway(data, col):
    d = data[["id", col]].dropna()
    d = d[d.groupby("id")[col].transform("size") >= 2]
    if d["id"].nunique() < 10:
        return np.nan, np.nan, 0
    within = (d[col] - d.groupby("id")[col].transform("mean")).var()
    between = d.groupby("id")[col].mean().var()
    return between / (between + within), np.sqrt(within), d["id"].nunique()


rows = []
for c in present(MAIN_OUTCOMES + SLEEP_SELF + ["ipaq_met", "ipaq_met_clean", "log_ipaq_met_clean",
                 "ipaq_category", "ipaq7hrs", "cesd_score", "pain_0_10", "bmi"]):
    icc, wsd, n_people = icc_oneway(df, c)
    rows.append({"variable": c, "ICC_between_share": icc, "within_person_SD": wsd,
                 "people_with_>=2": n_people})
icc_df = pd.DataFrame(rows).set_index("variable")
icc_df.to_csv(os.path.join(OUT, "within_between_variation.csv"))
show(icc_df, "ICC and within-person SD")

# ---------------------------------------------------------------------------
# 8. Outcome trajectories and practice effects
# ---------------------------------------------------------------------------
rng = np.random.default_rng(0)
for o in present(MAIN_OUTCOMES):
    d = df[["id", "days_from_V1", o]].dropna()
    multi = d[d.groupby("id")[o].transform("size") >= 2].copy()
    ids = multi["id"].unique()
    pick = rng.choice(ids, size=min(200, len(ids)), replace=False)
    fig, ax = plt.subplots(figsize=(7, 4))
    for pid in pick:
        g = multi[multi["id"] == pid]
        ax.plot(g["days_from_V1"] / 365.25, g[o], color="grey", alpha=0.3, lw=0.8)
    ax.set_xlabel("Years from V1")
    ax.set_ylabel(o)
    ax.set_title(f"{o}: {len(pick)} people with >= 2 visits")
    save_fig(fig, f"trajectories_{o}.png")

    multi["test_num"] = multi.groupby("id").cumcount() + 1
    show(multi.groupby("test_num")[o].agg(["mean", "std", "count"]), f"{o} by assessment number")
    w = multi[multi["test_num"] <= 2].pivot_table(index="id", columns="test_num", values=o)
    diff = (w[2] - w[1]).dropna()
    print(f"Mean change 1st -> 2nd assessment: {diff.mean():.3f} (SD {diff.std():.3f}, n={len(diff)})")

# ---------------------------------------------------------------------------
# 9. Baseline correlations (Spearman, first row per person)
# ---------------------------------------------------------------------------
base = df[df["visit_num"] == 1]
corr_cols = present(MAIN_OUTCOMES + MAIN_EXPOSURES + ["age_open", "aabc_baseline_adi",
                    "cesd_score", "global01", "pain_0_10", "log_income", "apoe_e4", "bmi", "hba1c",
                    "moca_sum", "tlbx_walk_2_rawscore", "tlbx_grip_dominant_score"])
corr_cols = [c for c in corr_cols if base[c].notna().sum() > 20]
cm = base[corr_cols].corr(method="spearman")
fig, ax = plt.subplots(figsize=(1 + 0.55 * len(corr_cols), 0.8 + 0.5 * len(corr_cols)))
im = ax.imshow(cm.values, cmap="RdBu_r", vmin=-1, vmax=1)
ax.set_xticks(range(len(corr_cols)), corr_cols, rotation=60, ha="right", fontsize=8)
ax.set_yticks(range(len(corr_cols)), corr_cols, fontsize=8)
for i in range(len(corr_cols)):
    for j in range(len(corr_cols)):
        ax.text(j, i, f"{cm.values[i, j]:.2f}", ha="center", va="center", fontsize=6)
fig.colorbar(im, ax=ax)
save_fig(fig, "baseline_correlations.png")

# ---------------------------------------------------------------------------
# 10. Self-reported vs actigraphy sleep (same row, AABC only)
# ---------------------------------------------------------------------------
print("\nSelf-reported vs actigraphy sleep:")
for a, b in [("psqi4", "cobra_meantst_hrs"), ("psqi_inbed", "cobra_avgtimeinbed"),
             ("psqi_global", "cobra_meansleepefficiency")]:
    if a in df and b in df:
        d = df[[a, b]].dropna()
        if len(d) >= 10:
            print(f"  {a} vs {b}: Spearman r = {d.corr(method='spearman').iloc[0, 1]:.2f}, n = {len(d)}")

# ---------------------------------------------------------------------------
# 11. Missingness patterns among rows with cognition
# ---------------------------------------------------------------------------
sub = df[df[present(MAIN_OUTCOMES)].notna().any(axis=1)]
cols = present(MAIN_EXPOSURES + ["cesd_score", "bmi", "moca_sum", "cobra_meantst_hrs"])
pattern = sub[cols].notna().astype(int).astype(str).agg("".join, axis=1)
print("\nPattern columns (1 = present):", ", ".join(cols))
show(pattern.value_counts().head(15).to_frame("rows"), "Most common missingness patterns")
for f in present(COMPLETENESS):
    show(pd.crosstab(df["event"], df[f].astype(str)), f"Completeness flag {f} by visit type")

# ---------------------------------------------------------------------------
# 12. Exposure definitions (no cognition outcomes used)
#     t0 / t1 = first and second visits with cognition
# ---------------------------------------------------------------------------
cog = df[df["FluidIQ_Tr35_60y"].notna()].sort_values(["id", "days_from_V1"]).copy()
cog["wave"] = cog.groupby("id").cumcount()

# 12a. IPAQ category transitions between t0 and t1
labels = {1: "1 inactive", 2: "2 minimal", 3: "3 HEPA"}
w = cog[cog["wave"] <= 1].pivot(index="id", columns="wave",
                                values=["ipaq_category", "event", "days_from_V1"])
w.columns = [f"{v}_t{k}" for v, k in w.columns]
pair = w.dropna(subset=["ipaq_category_t0", "ipaq_category_t1"]).copy()
for c in ["ipaq_category_t0", "ipaq_category_t1", "days_from_V1_t0", "days_from_V1_t1"]:
    pair[c] = pd.to_numeric(pair[c])
print(f"\nPeople with an IPAQ category at both t0 and t1: {len(pair):,}")
show(pd.crosstab(pair["ipaq_category_t0"].map(labels), pair["ipaq_category_t1"].map(labels),
                 margins=True, margins_name="total"), "IPAQ category, t0 (rows) x t1 (columns)")
show((pd.crosstab(pair["ipaq_category_t0"].map(labels), pair["ipaq_category_t1"].map(labels),
                  normalize="index") * 100).round(1), "Row percentages")

# 12b. Change in cleaned MET-min/week between t0 and t1
w = cog[cog["wave"] <= 1].pivot(index="id", columns="wave",
                                values=["ipaq_met_clean", "log_ipaq_met_clean"])
w.columns = [f"{v}_t{k}" for v, k in w.columns]
pa = w.dropna(subset=["ipaq_met_clean_t0", "ipaq_met_clean_t1"]).astype(float)
pa["d_met"] = pa["ipaq_met_clean_t1"] - pa["ipaq_met_clean_t0"]
pa["d_log"] = pa["log_ipaq_met_clean_t1"] - pa["log_ipaq_met_clean_t0"]
print(f"\nPeople with cleaned MET-min at both t0 and t1: {len(pa):,}")
show(pa[["ipaq_met_clean_t0", "ipaq_met_clean_t1", "d_met", "d_log"]]
     .describe(percentiles=[.05, .1, .25, .5, .75, .9, .95]).T, "Change in MET-min/week")

defs = {"any increase (> 0)": pa["d_met"] > 0,
        "+150 MET-min/week": pa["d_met"] >= 150,
        "+300 MET-min/week": pa["d_met"] >= 300,
        "+600 MET-min/week": pa["d_met"] >= 600,
        "+50% (log +0.41)": pa["d_log"] >= np.log(1.5),
        "doubling (log +0.69)": pa["d_log"] >= np.log(2)}
show(pd.DataFrame({"improved": {k: int(v.sum()) for k, v in defs.items()},
                   "% improved": {k: round(100 * v.mean(), 1) for k, v in defs.items()}}),
     "People classed as improved under each definition")

# regression to the mean: change by baseline quintile
pa["baseline_quintile"] = pd.qcut(pa["ipaq_met_clean_t0"].rank(method="first"), 5,
                                  labels=["Q1 lowest", "Q2", "Q3", "Q4", "Q5 highest"])
show(pa.groupby("baseline_quintile", observed=True)
       .agg(baseline_median=("ipaq_met_clean_t0", "median"),
            change_median=("d_met", "median"),
            pct_increase=("d_met", lambda x: round(100 * (x > 0).mean(), 1)),
            n=("d_met", "size")), "Change by baseline quintile")

# heaping on round values, and zero reports
show(pa["ipaq_met_clean_t0"].round(0).value_counts().head(10).to_frame("people"),
     "Most common baseline MET-min values")
print("Zero at t0:", int((pa["ipaq_met_clean_t0"] == 0).sum()),
      "| zero at t1:", int((pa["ipaq_met_clean_t1"] == 0).sum()),
      "| zero at both:", int(((pa["ipaq_met_clean_t0"] == 0) & (pa["ipaq_met_clean_t1"] == 0)).sum()))

fig, axes = plt.subplots(1, 3, figsize=(15, 4))
axes[0].hist(pa["d_met"].clip(-8000, 8000), bins=60)
axes[0].axvline(0, color="k", lw=0.8)
axes[0].set_title("Change in MET-min/week (clipped at +/-8000)")
axes[1].hist(pa["d_log"], bins=60)
axes[1].axvline(0, color="k", lw=0.8)
axes[1].set_title("Change in log(1 + MET-min)")
axes[2].scatter(pa["log_ipaq_met_clean_t0"], pa["d_log"], s=6, alpha=0.4)
axes[2].axhline(0, color="k", lw=0.8)
axes[2].set_xlabel("log activity at t0")
axes[2].set_ylabel("change in log activity")
axes[2].set_title("Change vs baseline")
save_fig(fig, "activity_change.png")

# ---------------------------------------------------------------------------
# 13. Analysis frame and feasibility of the joint-effect design
#     Activity improved (A): MET-min/week up by 600 or more
#     Sleep improved (S):    PSQI global down by 3 points or more
#     Outcomes at t1 are saved to the frame but not summarized here.
# ---------------------------------------------------------------------------
PA_CUT, PSQI_CUT = 600, -3

T0_VARS = ["age_open", "sex", "education", "apoe_e4", "log_income", "bmi", "hba1c", "moca_sum",
           "psqi_com6", "cesd_score", "pain_0_10", "aabc_baseline_adi", "ipaq_met_clean",
           "psqi_global", "FluidIQ_Tr35_60y", "Memory_Tr35_60y", "event", "study", "days_from_V1"]
T1_VARS = ["ipaq_met_clean", "psqi_global", "event", "days_from_V1",
           "FluidIQ_Tr35_60y", "Memory_Tr35_60y"]

t0 = cog[cog["wave"] == 0].set_index("id")[present(T0_VARS)].add_suffix("_t0")
t1 = cog[cog["wave"] == 1].set_index("id")[present(T1_VARS)].add_suffix("_t1")
an = t0.join(t1, how="left")
an["has_t1"] = an.index.isin(t1.index)
an["gap_years"] = (an["days_from_V1_t1"] - an["days_from_V1_t0"]) / 365.25
an["d_met"] = an["ipaq_met_clean_t1"] - an["ipaq_met_clean_t0"]
an["d_psqi"] = an["psqi_global_t1"] - an["psqi_global_t0"]
an["A"] = np.where(an["d_met"].isna(), np.nan, (an["d_met"] >= PA_CUT).astype(float))
an["S"] = np.where(an["d_psqi"].isna(), np.nan, (an["d_psqi"] <= PSQI_CUT).astype(float))
grp_names = {(0, 0): "neither", (1, 0): "activity only", (0, 1): "sleep only", (1, 1): "both"}
an["group"] = [grp_names.get((a, s)) if pd.notna(a) and pd.notna(s) else None
               for a, s in zip(an["A"], an["S"])]
order = ["neither", "activity only", "sleep only", "both"]

flow = {"cognition at t0": len(an),
        "cognition at t0 and t1": int(an["has_t1"].sum()),
        "+ activity at both": int(an["d_met"].notna().sum()),
        "+ PSQI at both": int((an["d_met"].notna() & an["d_psqi"].notna()).sum()),
        "+ baseline PSQI >= 3": int((an["group"].notna() & (an["psqi_global_t0"] >= 3)).sum())}
show(pd.Series(flow).to_frame("people"), "Sample flow")
print(f"Years between t0 and t1: median {an['gap_years'].median():.1f}, "
      f"IQR {an['gap_years'].quantile(.25):.1f}-{an['gap_years'].quantile(.75):.1f}")


def four_groups(a, s):
    return pd.crosstab(a.map({0: "activity not improved", 1: "activity improved"}).rename("activity"),
                       s.map({0: "sleep not improved", 1: "sleep improved"}).rename("sleep"),
                       margins=True, margins_name="total")


has_group = an["group"].notna()
restricted = has_group & (an["psqi_global_t0"] >= abs(PSQI_CUT))   # everyone can improve by 3
show(four_groups(an.loc[restricted, "A"], an.loc[restricted, "S"]),
     f"Four groups, baseline PSQI >= {abs(PSQI_CUT)}")
print(f"Spearman correlation of activity change and PSQI change: "
      f"{an.loc[has_group, ['d_met', 'd_psqi']].corr(method='spearman').iloc[0, 1]:.2f}")

# baseline balance across the four groups (t0 values only)
bal_cols = [c for c in [c + "_t0" for c in ["age_open", "apoe_e4", "log_income", "bmi", "hba1c",
            "moca_sum", "psqi_com6", "ipaq_met_clean", "psqi_global", "FluidIQ_Tr35_60y",
            "Memory_Tr35_60y", "cesd_score", "pain_0_10"]] if c in an] + ["gap_years"]
sub = an[restricted]
bal = sub.groupby("group")[bal_cols].mean().T[order]
bal["% missing"] = (sub[bal_cols].isna().mean() * 100).round(1)
show(bal, f"Baseline means by group (n = {len(sub):,})")

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for ax, c, title in [(axes[0], "psqi_global_t0", "Baseline PSQI"),
                     (axes[1], "ipaq_met_clean_t0", "Baseline MET-min/week")]:
    ax.boxplot([sub.loc[sub["group"] == g, c].dropna() for g in order])
    ax.set_xticks(range(1, len(order) + 1), order, rotation=20)
    ax.set_title(f"{title} by group")
save_fig(fig, "baseline_overlap_by_group.png")

# returners vs people seen only once (selective attrition)
ret_cols = [c for c in [c + "_t0" for c in ["age_open", "apoe_e4", "log_income", "bmi", "moca_sum",
            "ipaq_met_clean", "psqi_global", "FluidIQ_Tr35_60y", "Memory_Tr35_60y"]] if c in an]
rd = an.groupby("has_t1")[ret_cols].mean().T.rename(columns={False: "only t0", True: "returned (t1)"})
show(rd, f"Baseline means: returners (n = {int(an['has_t1'].sum())}) vs "
         f"seen once (n = {int((~an['has_t1']).sum())})")

an.to_csv(os.path.join(OUT, "analysis_frame.csv"))
print(f"\nSaved {os.path.join(OUT, 'analysis_frame.csv')} (one row per person)")
