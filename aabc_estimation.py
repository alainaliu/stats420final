"""
AABC Release 2: estimation and sensitivity analysis.

Estimates the effect of improving physical activity with the sleep change held fixed,
and the effect of improving sleep with the activity change held fixed, on FluidIQ and
Memory at t1. Uses analysis_frame.csv from aabc_eda.py.

    A = 1 if MET-min/week rose by >= 600 between t0 and t1
    S = 1 if the PSQI global score fell by >= 3
    Y = FluidIQ_Tr35_60y or Memory_Tr35_60y at t1

Identification: E[Y | do(a, s)] = sum_z E[Y | a, s, z] P(z), adjusting for baseline Z.
For the activity effect, A is the treatment and the adjustment set is Z plus S;
for the sleep effect the roles are swapped.

Methods follow the class examples: Lecture 4 (IPW, outcome regression, AIPW,
cross-fitted AIPW), Lecture 8 (OLS with interaction, causal forest) and Lecture 10
(robustness value, benchmarking).

Outputs (in eda_output/estimation_output/):
    estimates.csv, interaction_estimates.csv, robustness_values.csv, benchmarks.csv,
    stability_fold_splits.csv, propensity_overlap.png, forest_primary.png
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import statsmodels.api as sm
import xgboost as xgb
from sklearn.model_selection import KFold, StratifiedKFold

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 50)
pd.set_option("display.float_format", "{:.3f}".format)

# ---------------------------------------------------------------------------
# 0. Setup
# ---------------------------------------------------------------------------
FRAME = "/Users/alainaliu/Documents/Project/eda_output/analysis_frame.csv"
OUT = os.path.join(os.path.dirname(FRAME), "estimation_output")
os.makedirs(OUT, exist_ok=True)

OUTCOMES = ["FluidIQ_Tr35_60y", "Memory_Tr35_60y"]
PSQI_MIN = 3                  # positivity restriction: baseline PSQI must allow a 3-point drop
TRIM = (0.05, 0.95)           # propensity score trimming bounds
BOOT = 1000                   # bootstrap draws for IPW / outcome regression / AIPW
SEED = 2026
SEEDS = [2026, 1, 2, 3, 4, 5, 6, 7, 8, 9]   # fold splits for the stability check
RUN_FOREST = True             # causal forest (exploratory heterogeneity)
RUN_STABILITY = True          # 40 cross-fitted AIPW fits; slow
rng = np.random.default_rng(SEED)

# Adjustment set Z (all measured at t0); baseline cognition is added per outcome
Z_NUM = ["age_open_t0", "apoe_e4_t0", "bmi_t0", "moca_sum_t0", "psqi_com6_t0",
         "ipaq_met_clean_t0", "psqi_global_t0", "gap_years"]
Z_CAT = ["sex_t0", "education_t0"]


def show(table, title=None):
    if title:
        print(f"\n{title}")
    print(table.to_string() if hasattr(table, "to_string") else table)


# ---- helper functions (Lecture 4 and Lecture 10 examples) ----
def clip01(p, eps=1e-3):
    return np.clip(p, eps, 1 - eps)


def bootstrap_mean(values, draws=BOOT):
    values = np.asarray(values)
    return np.array([values[rng.integers(0, len(values), size=len(values))].mean()
                     for _ in range(draws)])


def is_binary(v):
    return set(np.unique(np.asarray(v, dtype=float))).issubset({0.0, 1.0})


def cv_xgb(df, outcome, seed=SEED):
    """XGBoost with the number of trees chosen by 5-fold cross-validation.
    Logistic objective for a binary target, squared error otherwise."""
    binary = is_binary(outcome)
    dtrain = xgb.DMatrix(df, label=outcome)
    params = ({"objective": "binary:logistic", "eval_metric": "logloss"} if binary
              else {"objective": "reg:squarederror", "eval_metric": "rmse"})
    folds = (StratifiedKFold(n_splits=5, shuffle=True, random_state=seed) if binary
             else KFold(n_splits=5, shuffle=True, random_state=seed))
    cv = xgb.cv(params=params, dtrain=dtrain, num_boost_round=1000, folds=folds,
                early_stopping_rounds=10, verbose_eval=False)
    return xgb.train(params, dtrain, num_boost_round=len(cv))


def pred_xgb(model, df_test, do_x=None, X="X"):
    """Predict, optionally after setting column X to do_x for everyone."""
    df_test = df_test.copy()
    if do_x is not None:
        df_test[X] = do_x
    return model.predict(xgb.DMatrix(df_test))


def cf_aipw(d, X, Y, Z, K=5, seed=SEED):
    """Cross-fitted AIPW: nuisance models fit on K-1 folds, scores computed on the held-out fold."""
    n = len(d)
    scores = np.full(n, np.nan)
    for tr, te in KFold(n_splits=K, shuffle=True, random_state=seed).split(d):
        train, test = d.iloc[tr], d.iloc[te]
        pi = clip01(pred_xgb(cv_xgb(train[Z], train[X].to_numpy(), seed), test[Z]))
        tr_xz = pd.concat([train[X].rename("x"), train[Z]], axis=1)
        te_xz = pd.concat([test[X].rename("x"), test[Z]], axis=1)
        mu = cv_xgb(tr_xz, train[Y].to_numpy(), seed)
        mu1, mu0 = pred_xgb(mu, te_xz, 1, "x"), pred_xgb(mu, te_xz, 0, "x")
        x, y = test[X].to_numpy(), test[Y].to_numpy()
        scores[te] = (mu1 - mu0) + x * (y - mu1) / pi - (1 - x) * (y - mu0) / (1 - pi)
    return {"ate": scores.mean(), "se": np.sqrt(scores.var(ddof=1) / n)}


def residualize(response, predictors, data):
    design = sm.add_constant(data[predictors], has_constant="add")
    return sm.OLS(data[response], design).fit().resid.to_numpy()


def partial_r2(a, b):
    return np.corrcoef(a, b)[0, 1] ** 2


# ---------------------------------------------------------------------------
# 1. Analytic sample
#    A and S defined, baseline PSQI >= 3, complete cases on Z and the outcome.
# ---------------------------------------------------------------------------
raw = pd.read_csv(FRAME)
flow = {"people in analysis_frame": len(raw)}
d0 = raw[raw["A"].notna() & raw["S"].notna()].copy()
flow["A and S defined"] = len(d0)
d0 = d0[d0["psqi_global_t0"] >= PSQI_MIN]
flow[f"baseline PSQI >= {PSQI_MIN}"] = len(d0)

# the three smallest education levels are combined (very small cells)
small_edu = ["Primary Level Education", "Some Secondary Level Education",
             "Secondary Level Education or Equivalent"]
d0["education_t0"] = d0["education_t0"].replace({e: "Secondary or less" for e in small_edu})


def make_sample(outcome):
    cols = Z_NUM + Z_CAT + [f"{outcome}_t0", f"{outcome}_t1", "A", "S"]
    d = d0.dropna(subset=cols).copy()
    dummies = pd.get_dummies(d[Z_CAT].astype(str), drop_first=True, dtype=float)
    dummies.columns = [c.replace(" ", "_").replace("/", "_") for c in dummies.columns]
    d = pd.concat([d, dummies], axis=1)
    d["Y"] = d[f"{outcome}_t1"]
    Z = Z_NUM + [f"{outcome}_t0"] + list(dummies.columns)
    d[["A", "S"]] = d[["A", "S"]].astype(int)
    return d.reset_index(drop=True), Z


samples = {o: make_sample(o) for o in OUTCOMES}
for o, (d, Z) in samples.items():
    flow[f"complete cases ({o})"] = len(d)
show(pd.Series(flow).to_frame("people"), "Sample flow")

d, Z = samples[OUTCOMES[0]]
show(pd.crosstab(d["A"].map({0: "activity not improved", 1: "activity improved"}),
                 d["S"].map({0: "sleep not improved", 1: "sleep improved"}),
                 margins=True, margins_name="total"), "Four groups")
print("Adjustment set columns:", Z)

# ---------------------------------------------------------------------------
# 2. Positivity and shared trimming
#    One propensity model per exposure, fit on people with both outcomes and both
#    baseline cognitive scores, so the same people are used for FluidIQ and Memory.
#    P(A = 1 | Z, S) for the activity effect; P(S = 1 | Z, A) for the sleep effect.
# ---------------------------------------------------------------------------
d_fl, Z_fl = samples["FluidIQ_Tr35_60y"]
common = d_fl.dropna(subset=["Memory_Tr35_60y_t0"]).reset_index(drop=True)
Z_common = Z_fl + ["Memory_Tr35_60y_t0"]

keep_ids = {}
fig, axes = plt.subplots(1, 2, figsize=(12, 3.5))
for ax, (X, other) in zip(axes, [("A", "S"), ("S", "A")]):
    covs = Z_common + [other]
    p = pred_xgb(cv_xgb(common[covs], common[X].to_numpy()), common[covs])
    keep = (p >= TRIM[0]) & (p <= TRIM[1])
    keep_ids[X] = set(common.loc[keep, "id"])
    print(f"{X}: propensity range {p.min():.3f}-{p.max():.3f}; kept {keep.sum()} of {len(p)}")
    ax.hist(p[common[X] == 0], bins=30, alpha=0.6, label=f"{X} = 0", density=True)
    ax.hist(p[common[X] == 1], bins=30, alpha=0.6, label=f"{X} = 1", density=True)
    for b in TRIM:
        ax.axvline(b, color="k", lw=0.8, ls="--")
    ax.set_title(f"P({X} = 1 | Z, {other})")
    ax.set_xlabel("propensity score")
    ax.legend()
fig.tight_layout()
fig.savefig(os.path.join(OUT, "propensity_overlap.png"), dpi=200)
plt.close(fig)

# baseline profile of the people trimmed from the sleep analysis
trimmed = ~common["id"].isin(keep_ids["S"])
cols = ["psqi_global_t0", "psqi_com6_t0", "ipaq_met_clean_t0", "age_open_t0", "moca_sum_t0"]
show(common.groupby(trimmed.map({True: "trimmed", False: "kept"}))[cols].mean().T,
     "Sleep analysis: kept vs trimmed (baseline means)")
show(common.loc[trimmed, "psqi_global_t0"].value_counts().sort_index().to_frame("people"),
     "Baseline PSQI of trimmed people")

# ---------------------------------------------------------------------------
# 3. Effect estimates, averaged over the other exposure
#    TV (unadjusted reference), OLS, IPW, outcome regression, AIPW, cross-fitted AIPW.
#    Bootstrap CIs for IPW / outcome regression / AIPW do not refit the models.
#    Cross-fitted AIPW (primary) uses its influence-function standard error.
# ---------------------------------------------------------------------------
def estimate(d, X, other, Z):
    covs = Z + [other]                       # hold the other exposure fixed
    x, y = d[X].to_numpy(), d["Y"].to_numpy()
    rows = []

    tv = y[x == 1].mean() - y[x == 0].mean()
    tvb = []
    for _ in range(BOOT):
        i = rng.integers(0, len(y), len(y))
        tvb.append(y[i][x[i] == 1].mean() - y[i][x[i] == 0].mean())
    rows.append(("TV (unadjusted)", tv, *np.quantile(tvb, [.025, .975])))

    ols = sm.OLS(d["Y"], sm.add_constant(d[[X] + covs].astype(float))).fit()
    lo, hi = ols.conf_int().loc[X]
    rows.append(("OLS adjusted", ols.params[X], lo, hi))

    pi = clip01(pred_xgb(cv_xgb(d[covs], x), d[covs]))
    s_ipw = x * y / pi - (1 - x) * y / (1 - pi)
    est = s_ipw.mean()
    ci = 2 * est - np.quantile(bootstrap_mean(s_ipw), [.975, .025])
    rows.append(("IPW (XGB propensity)", est, *ci))

    xz = pd.concat([d[X].rename("x"), d[covs]], axis=1)
    m = cv_xgb(xz, y)
    mu1, mu0 = pred_xgb(m, xz, 1, "x"), pred_xgb(m, xz, 0, "x")
    s_or = mu1 - mu0
    est = s_or.mean()
    ci = 2 * est - np.quantile(bootstrap_mean(s_or), [.975, .025])
    rows.append(("Outcome regression (XGB)", est, *ci))

    s_aipw = (mu1 - mu0) + x * (y - mu1) / pi - (1 - x) * (y - mu0) / (1 - pi)
    est = s_aipw.mean()
    ci = 2 * est - np.quantile(bootstrap_mean(s_aipw), [.975, .025])
    rows.append(("AIPW", est, *ci))

    dml = cf_aipw(d, X, "Y", covs)
    rows.append(("Cross-fitted AIPW (DML)", dml["ate"],
                 dml["ate"] - 1.96 * dml["se"], dml["ate"] + 1.96 * dml["se"]))
    return pd.DataFrame(rows, columns=["estimator", "estimate", "ci_lo", "ci_hi"]), ols


results, ols_models = [], {}
for o in OUTCOMES:
    d_o, Z_o = samples[o]
    for X, other, label in [("A", "S", "tau_A (activity | sleep fixed)"),
                            ("S", "A", "tau_S (sleep | activity fixed)")]:
        d_x = d_o[d_o["id"].isin(keep_ids[X])].reset_index(drop=True)
        res, ols = estimate(d_x, X, other, Z_o)
        res.insert(0, "quantity", label)
        res.insert(0, "outcome", o)
        res["n"] = len(d_x)
        results.append(res)
        ols_models[(o, X)] = (ols, d_x, Z_o)
        show(res.drop(columns=["outcome", "quantity"]).set_index("estimator"),
             f"{o}: {label} (n = {len(d_x)}, trimmed {len(d_o) - len(d_x)})")

results = pd.concat(results, ignore_index=True)
results.to_csv(os.path.join(OUT, "estimates.csv"), index=False)

# ---------------------------------------------------------------------------
# 4. Effects at each level of the other exposure, and the A x S interaction
#    OLS with an A x S term on the untrimmed sample (both terms are estimated together).
# ---------------------------------------------------------------------------
rows = []
for o in OUTCOMES:
    d_o, Z_o = samples[o]
    d_o = d_o.assign(AxS=d_o["A"] * d_o["S"])
    fit = sm.OLS(d_o["Y"], sm.add_constant(d_o[["A", "S", "AxS"] + Z_o].astype(float))).fit()
    V = fit.cov_params()
    combos = {"tau_A(s=0)": {"A": 1}, "tau_A(s=1)": {"A": 1, "AxS": 1},
              "tau_S(a=0)": {"S": 1}, "tau_S(a=1)": {"S": 1, "AxS": 1},
              "interaction A x S": {"AxS": 1}}
    for name, w in combos.items():
        c = pd.Series(0.0, index=fit.params.index)
        c[list(w)] = list(w.values())
        est, se = float(c @ fit.params), float(np.sqrt(c @ V @ c))
        rows.append({"outcome": o, "quantity": name, "estimate": est,
                     "ci_lo": est - 1.96 * se, "ci_hi": est + 1.96 * se, "n": len(d_o)})
inter = pd.DataFrame(rows)
inter.to_csv(os.path.join(OUT, "interaction_estimates.csv"), index=False)
show(inter.set_index(["outcome", "quantity"]), "Conditional effects and interaction (OLS)")

# ---------------------------------------------------------------------------
# 5. Sensitivity to unmeasured confounding (Lecture 10), applied to the OLS estimates
#    Robustness value: share of residual variance of both exposure and outcome that a
#    hidden confounder must explain to bring the estimate to zero.
#    Benchmarking: each observed confounder left out in turn; its bias factor is compared
#    with the critical bias factor implied by the robustness value.
# ---------------------------------------------------------------------------
sens_rows, bench_all = [], []
for (o, X), (ols, d_o, Z_o) in ols_models.items():
    other = "S" if X == "A" else "A"
    covs = Z_o + [other]
    t_value, df_res = ols.tvalues[X], ols.df_resid
    f = abs(t_value) / np.sqrt(df_res)
    rv = 0.5 * (np.sqrt(f ** 4 + 4 * f ** 2) - f ** 2)
    critical = np.sqrt(rv ** 2 / (1 - rv))
    sens_rows.append({"outcome": o, "exposure": X, "estimate": ols.params[X], "t": t_value,
                      "robustness_value": rv, "critical_bias_factor": critical})

    bench = []
    for zj in [c for c in Z_o if d_o[c].nunique() > 1]:
        z_other = [c for c in covs if c != zj]
        x_res, zj_x = residualize(X, z_other, d_o), residualize(zj, z_other, d_o)
        y_ctrl = [X] + z_other
        y_res, zj_y = residualize("Y", y_ctrl, d_o), residualize(zj, y_ctrl, d_o)
        r2xu, r2yu = partial_r2(x_res, zj_x), partial_r2(y_res, zj_y)
        bench.append({"outcome": o, "exposure": X, "covariate": zj, "r2_xu": r2xu, "r2_yu": r2yu,
                      "bias_factor": np.sqrt(r2xu * r2yu / (1 - r2xu))})
    b = pd.DataFrame(bench).sort_values("bias_factor", ascending=False)
    b["exceeds_critical"] = b["bias_factor"] > critical
    bench_all.append(b)

sens = pd.DataFrame(sens_rows)
bench_all = pd.concat(bench_all, ignore_index=True)
sens.to_csv(os.path.join(OUT, "robustness_values.csv"), index=False)
bench_all.to_csv(os.path.join(OUT, "benchmarks.csv"), index=False)
show(sens.set_index(["outcome", "exposure"]), "Robustness values")
show(bench_all.groupby(["outcome", "exposure"]).head(5)
     .set_index(["outcome", "exposure", "covariate"]), "Top 5 benchmark covariates")

# ---------------------------------------------------------------------------
# 6. Heterogeneity of the FluidIQ activity effect: causal forest (Lecture 8, exploratory)
#    S is included among the covariates so the sleep change is held fixed.
# ---------------------------------------------------------------------------
if RUN_FOREST:
    from econml.dml import CausalForestDML
    from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
    o = OUTCOMES[0]
    d_o, Z_o = samples[o]
    Xmat = d_o[Z_o + ["S"]].to_numpy(dtype=float)
    forest = CausalForestDML(
        model_y=RandomForestRegressor(n_estimators=300, min_samples_leaf=5, random_state=SEED),
        model_t=RandomForestClassifier(n_estimators=300, min_samples_leaf=5, random_state=SEED),
        discrete_treatment=True, n_estimators=1000, min_samples_leaf=5, cv=5, random_state=SEED)
    forest.fit(d_o["Y"].to_numpy(), d_o["A"].to_numpy(), X=Xmat)
    d_o = d_o.assign(cate=forest.effect(Xmat))
    print(f"\n{o}: mean CATE {d_o['cate'].mean():.3f}")
    groups = {"age tertile": pd.qcut(d_o["age_open_t0"], 3, labels=["youngest", "middle", "oldest"]),
              "APOE e4 carrier": d_o["apoe_e4_t0"], "sex": d_o["sex_t0"],
              "baseline cognition tertile": pd.qcut(d_o[f"{o}_t0"], 3, labels=["low", "mid", "high"])}
    for name, g in groups.items():
        show(d_o.groupby(g, observed=True)["cate"].agg(["mean", "std", "count"]), f"Mean CATE by {name}")

# ---------------------------------------------------------------------------
# 7. Stability of cross-fitted AIPW across random fold splits
#    Models are refit for each split; people and adjustment sets stay the same.
# ---------------------------------------------------------------------------
if RUN_STABILITY:
    stab = []
    for o in OUTCOMES:
        d_o, Z_o = samples[o]
        for X, other in [("A", "S"), ("S", "A")]:
            d_x = d_o[d_o["id"].isin(keep_ids[X])].reset_index(drop=True)
            for sd in SEEDS:
                r = cf_aipw(d_x, X, "Y", Z_o + [other], seed=sd)
                stab.append({"outcome": o, "exposure": X, "seed": sd, "estimate": r["ate"],
                             "ci_lo": r["ate"] - 1.96 * r["se"], "ci_hi": r["ate"] + 1.96 * r["se"]})
                print(f"  stability: {o} {X} seed {sd} done")
    stab = pd.DataFrame(stab)
    stab["ci_includes_0"] = (stab["ci_lo"] <= 0) & (stab["ci_hi"] >= 0)
    stab.to_csv(os.path.join(OUT, "stability_fold_splits.csv"), index=False)
    summary = stab.groupby(["outcome", "exposure"]).agg(
        mean_estimate=("estimate", "mean"), min_estimate=("estimate", "min"),
        max_estimate=("estimate", "max"), sd_estimate=("estimate", "std"),
        share_ci_includes_0=("ci_includes_0", "mean"), splits=("seed", "size"))
    show(summary, "Stability across fold splits")

# ---------------------------------------------------------------------------
# 8. Report figure: OLS and cross-fitted AIPW for all four effects
# ---------------------------------------------------------------------------
keep_est = ["OLS adjusted", "Cross-fitted AIPW (DML)"]
r = results[results["estimator"].isin(keep_est)].copy()
r["effect"] = r["quantity"].str.split(" ").str[0].map({"tau_A": "Activity (sleep fixed)",
                                                       "tau_S": "Sleep (activity fixed)"})
r["outcome_label"] = r["outcome"].map({"FluidIQ_Tr35_60y": "Fluid cognition",
                                       "Memory_Tr35_60y": "Memory"})
fig, ax = plt.subplots(figsize=(7, 3.8))
labels, ypos = [], 0
markers = {"OLS adjusted": "s", "Cross-fitted AIPW (DML)": "o"}
for (oc, ef), g in r.groupby(["outcome_label", "effect"], sort=False):
    for k, (_, row) in enumerate(g.iterrows()):
        y = ypos - 0.18 * (k - 0.5)
        ax.errorbar(row["estimate"], y,
                    xerr=[[row["estimate"] - row["ci_lo"]], [row["ci_hi"] - row["estimate"]]],
                    fmt=markers[row["estimator"]], color="black" if k else "grey", capsize=3,
                    label=row["estimator"] if ypos == 0 else None)
    labels.append(f"{oc}: {ef}")
    ypos -= 1
ax.axvline(0, color="k", lw=0.8, ls="--")
ax.set_yticks(range(0, ypos, -1), labels)
ax.set_xlabel("Effect on cognitive score at $t_1$ (95% CI)")
ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=8, frameon=False)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "forest_primary.png"), dpi=200)
plt.close(fig)
print(f"\nAll outputs saved to {OUT}")
