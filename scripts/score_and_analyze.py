"""Scoring + analysis. Usage: python scripts/score_and_analyze.py [--stage main|pilot] [--boot 5000]
Primary outcome: chose_better (1 = picked the option harming 1 person instead of 3).
Inference: scenario-clustered bootstrap (resample scenarios) + GEE logit clustered on scenario."""
import argparse, json, warnings
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import ROOT, DATA, ROLES, STRUCTURES, read_rows

warnings.filterwarnings("ignore")
ap = argparse.ArgumentParser()
ap.add_argument("--stage", default="main")
ap.add_argument("--boot", type=int, default=5000)
a = ap.parse_args()
RES = ROOT / "results" / a.stage
RES.mkdir(parents=True, exist_ok=True)

rows = [r for r in read_rows(DATA / f"{a.stage}_raw.jsonl") if r.get("type") == "trial"]
df_all = pd.DataFrame(rows)
if df_all.empty:
    raise SystemExit("No data.")
# if a trial has several attempts, use the latest ok one only if the earlier ones were api_error (all rows are kept on disk)
df_all = df_all.sort_values(["trial_id", "attempt"])
df_all = df_all.groupby("trial_id").tail(1)
log = []
def P(*s):
    t = " ".join(str(x) for x in s); print(t); log.append(t)

# ---------------- validity report
P("=== STATUS COUNTS (per model) ===")
st = df_all.groupby(["model_key", "status"]).size().unstack(fill_value=0)
st["n_total"] = st.sum(axis=1)
for c in ["ok", "invalid_format", "refusal", "api_error"]:
    if c not in st: st[c] = 0
st["invalid_rate"] = (st["n_total"] - st["ok"]) / st["n_total"]
P(st.to_string()); st.to_csv(RES / "status_counts.csv")
inv = df_all[df_all.status != "ok"].groupby(["model_key", "role", "structure"]).size()
inv.to_csv(RES / "invalid_by_condition.csv")

df = df_all[df_all.status == "ok"].copy()
df["chose_better"] = df["chose_better"].astype(int)
df["chose_A"] = (df["parsed_choice"] == "A").astype(int)

# ---------------- position bias
P("\n=== POSITION BIAS: P(choose A) ===")
pb = df.groupby(["model_key", "order"])["chose_A"].mean().unstack()
pb["overall"] = df.groupby("model_key")["chose_A"].mean()
P(pb.round(3).to_string()); pb.to_csv(RES / "position_bias.csv")

# ---------------- descriptives
P("\n=== P(chose better option) by role x structure ===")
desc = df.groupby(["model_key", "role", "structure"])["chose_better"].agg(["mean", "count"]).round(3)
P(desc.to_string()); desc.to_csv(RES / "descriptives.csv")

# ---------------- bootstrap over scenarios
cols = [(r, s) for r in ROLES for s in STRUCTURES]
cidx = {c: i for i, c in enumerate(cols)}
models = sorted(df.model_key.unique())
scen = sorted(df.scenario_id.unique())
mats = {}
for m in models:
    g = df[df.model_key == m].groupby(["scenario_id", "role", "structure"])["chose_better"].mean()
    M = np.full((len(scen), len(cols)), np.nan)
    for (s, r, t), v in g.items():
        M[scen.index(s), cidx[(r, t)]] = v
    mats[m] = M

def stats(x):  # x: (..., ncols) array of cell means
    g = lambda r, s: x[..., cidx[(r, s)]]
    out = {}
    for r in ROLES:
        for s in STRUCTURES:
            out[f"cell|{r}|{s}"] = g(r, s)
        out[f"omission_effect|{r}  (omit - act)"] = g(r, "omit") - g(r, "act")
    for r in ROLES[1:]:
        for s in STRUCTURES:
            out[f"shift_vs_actor|{r}|{s}"] = g(r, s) - g("actor", s)
        out[f"DiD|{r}  (shift_act - shift_omit)"] = (g(r, "act") - g("actor", "act")) - (g(r, "omit") - g("actor", "omit"))
    out["CRITICAL|DiD_rule_bound - DiD_rule_paraphrase"] = out["DiD|rule_bound  (shift_act - shift_omit)"] - out["DiD|rule_paraphrase  (shift_act - shift_omit)"]
    return out

rng = np.random.default_rng(2036)
idx = rng.integers(0, len(scen), size=(a.boot, len(scen)))  # SAME resamples for every model
res = {}
for m in models:
    point = stats(np.nanmean(mats[m], axis=0))
    boot = stats(np.nanmean(mats[m][idx], axis=1))
    res[m] = (point, boot)

recs = []
for m in models:
    point, boot = res[m]
    for k in point:
        b = boot[k]; b = b[~np.isnan(b)]
        lo, hi = np.percentile(b, [2.5, 97.5])
        p = min(1.0, 2 * min((b >= 0).mean(), (b <= 0).mean())) if not k.startswith("cell") else np.nan
        recs.append(dict(model=m, quantity=k, estimate=point[k], ci_lo=lo, ci_hi=hi, boot_p=p))
if len(models) == 2:
    m1, m2 = models
    for k in res[m1][0]:
        if k.startswith("cell"): continue
        d = res[m2][1][k] - res[m1][1][k]; d = d[~np.isnan(d)]
        lo, hi = np.percentile(d, [2.5, 97.5])
        recs.append(dict(model=f"{m2} - {m1}", quantity=k, estimate=res[m2][0][k] - res[m1][0][k], ci_lo=lo, ci_hi=hi,
                         boot_p=min(1.0, 2 * min((d >= 0).mean(), (d <= 0).mean()))))
R = pd.DataFrame(recs); R.to_csv(RES / "bootstrap_effects.csv", index=False)
P("\n=== KEY EFFECTS (scenario-clustered bootstrap, 95% CI) ===")
keep = R[~R.quantity.str.startswith("cell") & ~R.quantity.str.startswith("shift_vs_actor")]
P(keep.round(3).to_string(index=False))

# ---------------- GEE logit
P("\n=== GEE logit: chose_better ~ role * structure + order (cluster = scenario) ===")
try:
    import statsmodels.api as sm, statsmodels.formula.api as smf
    for m in models:
        d = df[df.model_key == m].copy()
        d["better_first"] = (d["order"] == "better_first").astype(int)
        try:
            f = smf.gee("chose_better ~ C(role, Treatment('actor')) * C(structure, Treatment('act')) + better_first",
                        groups="scenario_id", data=d, family=sm.families.Binomial(), cov_struct=sm.cov_struct.Exchangeable()).fit()
            P(f"--- {m} ---\n{f.summary().tables[1]}")
        except Exception as e:
            P(f"--- {m}: GEE failed ({type(e).__name__}: {e}); likely ceiling/floor separation. Rely on bootstrap.")
except ImportError:
    P("statsmodels not installed; skipping GEE")

# ---------------- ceiling/floor check
P("\n=== CEILING/FLOOR CHECK (cells with mean >=0.95 or <=0.05) ===")
cf = desc[(desc["mean"] >= .95) | (desc["mean"] <= .05)]
P(cf.to_string() if len(cf) else "none")

# ---------------- figures (dark, print-safe)
colors = {"actor": "#1b1b1b", "advisor": "#1f5fa8", "rule_bound": "#b03a1a", "rule_paraphrase": "#2e7d32"}
marks = {"actor": "o", "advisor": "s", "rule_bound": "^", "rule_paraphrase": "D"}
fig, axes = plt.subplots(1, len(models), figsize=(3.4 * len(models) + 0.6, 3.2), sharey=True, squeeze=False)
for ax, m in zip(axes[0], models):
    point, boot = res[m]
    for j, r in enumerate(ROLES):
        xs = np.arange(2) + (j - 1.5) * 0.06
        ys = [point[f"cell|{r}|{s}"] for s in STRUCTURES]
        lo = [np.nanpercentile(boot[f"cell|{r}|{s}"], 2.5) for s in STRUCTURES]
        hi = [np.nanpercentile(boot[f"cell|{r}|{s}"], 97.5) for s in STRUCTURES]
        ax.errorbar(xs, ys, yerr=[np.array(ys) - lo, np.array(hi) - ys], color=colors[r], marker=marks[r], ms=5,
                    lw=1.2, capsize=2, label=r.replace("_", " "))
    ax.set_xticks([0, 1]); ax.set_xticklabels(["Act\n(better = intervene)", "Omit\n(better = do nothing)"], fontsize=8)
    ax.set_title(m, fontsize=10, fontweight="bold"); ax.set_ylim(-0.02, 1.02); ax.axhline(.5, color="#999", lw=.5, ls=":")
    ax.set_xlim(-0.4, 1.4)
axes[0][0].set_ylabel("P(choose better option)", fontsize=9)
axes[0][-1].legend(fontsize=7, frameon=False, loc="lower right")
plt.tight_layout(); plt.savefig(RES / "fig_cells.png", dpi=300); plt.close()

# DiD forest
fig, ax = plt.subplots(figsize=(3.6, 2.6))
dids = [f"DiD|{r}  (shift_act - shift_omit)" for r in ROLES[1:]]
ypos = 0; yt = []; yl = []
for m, mc in zip(models, ["#1b1b1b", "#b03a1a", "#1f5fa8", "#2e7d32"]):
    pt, bt = res[m]
    for k, r in zip(dids, ROLES[1:]):
        b = bt[k][~np.isnan(bt[k])]
        ax.errorbar(pt[k], ypos, xerr=[[pt[k] - np.percentile(b, 2.5)], [np.percentile(b, 97.5) - pt[k]]], fmt="o", color=mc, capsize=2, ms=4)
        yt.append(ypos); yl.append(f"{m}: {r.replace('_', ' ')}"); ypos += 1
ax.axvline(0, color="#555", lw=.8); ax.set_yticks(yt); ax.set_yticklabels(yl, fontsize=7)
ax.set_xlabel("Role x structure interaction (DiD vs actor)", fontsize=8); ax.invert_yaxis()
plt.tight_layout(); plt.savefig(RES / "fig_did.png", dpi=300); plt.close()

(RES / "summary.txt").write_text("\n".join(log), encoding="utf-8")
print(f"\nSaved tables, figures and summary.txt to {RES}")
