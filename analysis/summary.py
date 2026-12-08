"""All numbers in the paper, from runs/new.jsonl. Writes runs/summary.json.

    python3 analysis/summary.py

Each run: SFT start (200, 500, 1,000 or 2,000 steps), RL learning rate, staleness k (samples come from the model
k optimizer steps old), and the loss used on the stale samples (--corr):
  none    ignore the gap: PPO ratio against the current learner
  clip    GRPO/PPO clip against the sampler (cliphi: the same with upper clip 0.28)
  dec     decoupled PPO: capped weight learner/sampler times PPO clip against the learner
  tis     truncated importance weight min(learner/sampler, 1) times the policy gradient
  m2      mask the tokens with the largest squared log ratio until its batch mean <= 0.04, no clipping
gap_mean = mean |log learner - log sampler| per answer token, over training.
"""
import json, os
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = {}
ALL = [json.loads(l) for l in open(os.path.join(ROOT, "runs", "new.jsonl"))]
for d in ALL:
    if d["wall_s"] <= 10: D[d["tag"]] = d
r3 = lambda x: round(float(x), 3)
CORR = ("none", "clip", "cliphi", "dec", "tis", "m2"); FIX = ("clip", "cliphi", "dec", "tis", "m2")
K = (1, 2, 4, 8, 16, 32)
t = lambda s, lr, k, c, mode="": f"s{s}-lr{lr}-k{k}-{c}" + (f"-{mode}" if mode else "")
on = lambda s, lr: D[t(s, lr, 0, "clip")]["pass"]

out = {"runs": len(D), "wall_min": min(d["wall_s"] for d in D.values()), "wall_max": max(d["wall_s"] for d in D.values()),
       "over_10s_dropped": sum(d["wall_s"] > 10 for d in ALL)}
out["starts"] = {s: D[t(s, 0.001, 0, "clip")]["pass0"] for s in (200, 500, 1000, 2000)}
out["on_policy"] = {f"s{s}-lr{lr}": on(s, lr) for s in (200, 500, 1000, 2000) for lr in (0.0001, 0.0002, 0.0003, 0.001) if t(s, lr, 0, "clip") in D}

# 1. the full lag grid: pass minus on-policy at the same start and lr
grid = {}
for s in (200, 500, 1000, 2000):
    for lr in (0.0001, 0.0002, 0.0003, 0.001):
        if t(s, lr, 0, "clip") not in D: continue
        grid[f"s{s}-lr{lr}"] = {c: {k: r3(D[t(s, lr, k, c)]["pass"] - on(s, lr)) for k in K if t(s, lr, k, c) in D} for c in CORR}
out["minus_on_policy"] = grid

# 2. low lr: staleness 32 is free for every correction, not for none
low = {}
for s in (500, 1000):
    for lr in (0.0001, 0.0002):
        low[f"s{s}-lr{lr}"] = {c: r3(D[t(s, lr, 32, c)]["pass"] - on(s, lr)) for c in ("none", "clip", "dec", "tis", "m2")}
out["k32_low_lr"] = low
out["k32_low_lr_fixed_range"] = [r3(min(v[c] for v in low.values() for c in ("clip", "dec", "tis", "m2"))),
                                 r3(max(v[c] for v in low.values() for c in ("clip", "dec", "tis", "m2")))]
out["k32_low_lr_none_range"] = [r3(min(v["none"] for v in low.values())), r3(max(v["none"] for v in low.values()))]

# 3. best over lr: on-policy against each method at staleness 32 (lr 1e-4, 2e-4, 3e-4, 1e-3; SFT 500, 1000)
best = {}
for s in (500, 1000):
    lrs = (0.0001, 0.0002, 0.0003, 0.001)
    best[s] = {"on_policy": max(on(s, lr) for lr in lrs),
               **{c: max(D[t(s, lr, 32, c)]["pass"] for lr in lrs) for c in ("none", "clip", "dec", "tis", "m2")},
               **{f"{c}_k16": max(D[t(s, lr, 16, c)]["pass"] for lr in lrs) for c in ("none", "clip", "dec", "tis", "m2")}}
out["best_over_lr"] = best

# 4. the gap rule: corrected runs, SFT >= 500, lag mode
pts = []
for d in D.values():
    a = d["args"]
    if a["stale"] == 0 or a["sft"] < 500 or a["stale_mode"] != "lag" or a["corr"] == "none": continue
    pts.append((d["gap_mean"], d["pass"] - on(a["sft"], a["lr"]), a["corr"], a["lr"], a["stale"]))
bins = [(0, 0.05), (0.05, 0.1), (0.1, 0.2), (0.2, 0.5), (0.5, 99)]
out["gap_bins"] = {f"{lo}-{hi}": {"runs": sum(lo <= g < hi for g, *_ in pts), "drop_gt_0.05": sum(lo <= g < hi and dp < -0.05 for g, dp, *_ in pts),
                                  "mean_change": r3(np.mean([dp for g, dp, *_ in pts if lo <= g < hi]))} for lo, hi in bins}
nonepts = [(d["gap_mean"], d["pass"] - on(d["args"]["sft"], d["args"]["lr"])) for d in D.values()
           if d["args"]["corr"] == "none" and d["args"]["stale"] and d["args"]["sft"] >= 500 and d["args"]["stale_mode"] == "lag"]
out["none_gap_bins"] = {f"{lo}-{hi}": {"runs": sum(lo <= g < hi for g, _ in nonepts), "drop_gt_0.05": sum(lo <= g < hi and dp < -0.05 for g, dp in nonepts)} for lo, hi in bins}
out["gap_corr_spearman"] = r3(np.corrcoef(np.argsort(np.argsort([p[0] for p in pts])), np.argsort(np.argsort([p[1] for p in pts])))[0, 1])
out["gap_points"] = len(pts)
# gap grows with lr x k: correlation of log gap with log(lr*k) for clip
cl = [(np.log(p[3] * p[4]), np.log(p[0])) for p in pts if p[2] == "clip"]
out["clip_loggap_vs_log_lr_k"] = r3(np.corrcoef(*zip(*cl))[0, 1])

# 5. which correction wins at lr 3e-4 and 1e-3, staleness 4-32 (SFT 500, 1000, 2000)
wins = {c: 0 for c in FIX}; cells = 0
for s in (500, 1000, 2000):
    for lr in (0.0003, 0.001):
        for k in (4, 16, 32):
            cs = [c for c in FIX if t(s, lr, k, c) in D]
            w = max(cs, key=lambda c: D[t(s, lr, k, c)]["pass"]); wins[w] += 1; cells += 1
out["best_correction_count"] = {"cells": cells, **wins}
pair = lambda c1, c2: sum(D[t(s, lr, k, c1)]["pass"] > D[t(s, lr, k, c2)]["pass"] for s in (500, 1000, 2000) for lr in (0.0003, 0.001) for k in (4, 16, 32))
out["clip_beats"] = {c: pair("clip", c) for c in ("dec", "tis", "m2")}
out["clip_beats_of"] = 18
out["gap_by_corr_lr1e-3_k8"] = {c: [D[t(s, 0.001, 8, c)]["gap_mean"] for s in (500, 1000)] for c in CORR}
out["clip_frac_max"] = max(d["clip_frac"] for d in D.values()); out["mask_frac_max"] = max(d["mask_frac"] for d in D.values())

# 6. staleness with clip beats on-policy at lr 1e-3
out["clip_vs_on_lr1e-3"] = {s: {k: r3(D[t(s, 0.001, k, "clip")]["pass"] - on(s, 0.001)) for k in (1, 2, 4)} for s in (500, 1000)}

# 7. stage (refresh every k+1 steps) against lag (always k old)
st = {}
for c in ("none", "clip", "tis"):
    diffs = [D[t(s, lr, k, c, "stage")]["pass"] - D[t(s, lr, k, c)]["pass"] for s in (500, 1000) for lr in (0.0003, 0.001) for k in (4, 8, 16, 32)]
    st[c] = {"mean_stage_minus_lag": r3(np.mean(diffs)), "stage_better": int(sum(x > 0 for x in diffs)), "of": len(diffs)}
out["stage_vs_lag"] = st

# 8. Table 1: SFT 1,000, lr 3e-4 and 1e-4
T = {}
for name, c in (("1. GRPO clip", "clip"), ("2. clip-higher 0.28", "cliphi"), ("3. decoupled PPO", "dec"), ("4. truncated IS", "tis"), ("5. M2PO mask", "m2"), ("ignore staleness", "none")):
    T[name] = {f"lr3e-4 k{k}": D[t(1000, 0.0003, k, c)]["pass"] for k in (4, 16, 32)}
    if c != "cliphi": T[name]["lr1e-4 k32"] = D[t(1000, 0.0001, 32, c)]["pass"]
    T[name]["lr1e-3 k4"] = D[t(1000, 0.001, 4, c)]["pass"]
T["on-policy (k = 0)"] = {"lr3e-4": on(1000, 0.0003), "lr1e-4": on(1000, 0.0001), "lr1e-3": on(1000, 0.001)}
out["table1"] = T
json.dump(out, open(os.path.join(ROOT, "runs", "summary.json"), "w"), indent=1)
if __name__ == "__main__":
    for k, v in out.items():
        if k not in ("minus_on_policy",): print(k, json.dumps(v))
