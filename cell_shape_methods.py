# Paste into a new code cell AFTER the Experiment 5 cell (needs fam_all, fam_keys, pipe, I50, chronos_total, END, W, H from earlier cells).
#
# Experiment 7: spread Chronos-3's 8-week TOTAL over the weeks so the line is not flat.
#   c_t = Chronos-3 weekly median (flat, carries trend)     p_t = last year's weekly share of the 8-week total (sums to 1)
#   T   = Chronos-3 8-week total (carries the level)        h   = 8 weeks
#
#   flat   s_t = c_t / sum(c)                                  (Chronos-3's own shape, rescaled to T)
#   A      s_t = p_t                                           (last year's pattern only)
#   B(a)   s_t = a*p_t + (1-a)*c_t/sum(c)                      (blend of the two shapes)
#   C      s_t = c_t * p_t / sum(c*p)                          (Chronos line x seasonal pattern)
#   D(l)   s_t = c_t * (1 + l*(h*p_t - 1)) / sum(...)          (Chronos line x shrunk seasonal index; l=0 flat, l=1 full)
#   forecast_t = T * s_t   -> the 8-week total is identical for every method; only the weekly SHAPE changes.
# Score: weekly WAPE = sum |actual_week - forecast_week| / sum actual, pooled over all customer x family series.

H8 = 8
N_WIN = 4

# ---- settings you can change ----
ALPHA = 0.75            # weight on last year's weekly pattern: 0 = Chronos-3's flat shape, 1 = last year's pattern only
PATTERN_YEARS = 2       # years of history averaged to build last year's pattern
PATTERN_SMOOTH = 1      # 1 = raw weekly pattern; 3 = 3-week moving average first (smoother, usually better)
USE_CALENDAR = True     # True = Chronos-3 with holiday / plant-shutdown covariates; False = plain Chronos-3 (history only)

# 1. Chronos-3 once per window (total + weekly median), cached so the grid below is free
cache = []
for k in range(N_WIN):
    cut = END - H8 * W - 8 * k * W
    ks, ins = [], []
    for key in fam_keys:
        s = fam_all[key]
        tr, ho = s.loc[:cut], s.loc[cut + W: cut + H8 * W]
        if len(tr) < 52 or len(ho) < H8:
            continue
        ks.append(key)
        y = tr.values.astype("float32")
        ins.append({"target": y, "past_covariates": covariates(key[0], tr.index),
                    "future_covariates": covariates(key[0], ho.index)} if USE_CALENDAR else y)
    T = chronos_total(ins, H8)
    C = np.array([p[0].numpy()[I50] for p in pipe.predict(ins, prediction_length=H8, cross_learning=False)])
    cache.append(dict(cut=cut, keys=ks, T=T, C=C,
                      actual=np.array([fam_all[key].loc[cut + W: cut + H8 * W].values for key in ks])))
print("Chronos-3 forecasts cached for", [len(c["keys"]) for c in cache], "series in", N_WIN, "windows")


# 2. shapes
def pattern_share(s, cut, h, years, smooth):
    """Average share of each week in the h-week total, from the same weeks `years` years earlier."""
    s = s.rolling(smooth, center=True, min_periods=1).mean() if smooth > 1 else s
    shares = []
    for y in range(1, years + 1):
        v = s.loc[cut + W * (1 - 52 * y): cut + W * (h - 52 * y)].values
        if len(v) == h and v.sum() > 0:
            shares.append(v / v.sum())
    return np.mean(shares, axis=0) if shares else None


def norm(x, fallback):
    x = np.clip(x, 0, None)
    return x / x.sum() if x.sum() > 0 else fallback


YOURS = f"YOUR alpha={ALPHA}"


def final_forecast(T, c, p, alpha=None, h=H8):
    """Final weekly forecast: T (Chronos-3 total) spread by  alpha*p + (1-alpha)*c/sum(c). Uses ALPHA if alpha is None."""
    alpha = ALPHA if alpha is None else alpha
    eq = np.full(h, 1 / h)
    cs = norm(c, eq)
    p = eq if p is None else p
    return T * (alpha * p + (1 - alpha) * cs)


def shapes(c, p, h=H8):
    eq = np.full(h, 1 / h)
    cs = norm(c, eq)
    p = eq if p is None else p
    out = {"flat": cs, "A pure pattern": p, "C chronos x pattern": norm(c * p, cs),
           YOURS: ALPHA * p + (1 - ALPHA) * cs}
    for a in (0.25, 0.5, 0.75):
        out[f"B alpha={a}"] = a * p + (1 - a) * cs
    for lam in (0.25, 0.5, 0.75, 1.0):
        out[f"D lambda={lam}"] = norm(c * np.clip(1 + lam * (h * p - 1), 0, None), cs)
    return out


# 3. score every shape method x pattern setting over the windows
rows = []
for years, smooth in sorted({(1, 1), (2, 1), (2, 3), (PATTERN_YEARS, PATTERN_SMOOTH)}):
    err, act = {}, {}
    for wi, w_ in enumerate(cache):
        for i, key in enumerate(w_["keys"]):
            p = pattern_share(fam_all[key], w_["cut"], H8, years, smooth)
            for name, sh in shapes(w_["C"][i], p).items():
                f = w_["T"][i] * sh
                err[(name, wi)] = err.get((name, wi), 0) + np.abs(w_["actual"][i] - f).sum()
            for name in ("flat",):
                act[wi] = act.get(wi, 0) + w_["actual"][i].sum()
    for name in sorted({n for n, _ in err}):
        r = {"method": name, "years": years, "smooth": smooth}
        for wi in range(N_WIN):
            r[f"w{wi + 1}"] = err[(name, wi)] / act[wi]
        r["mean"] = np.mean([r[f"w{wi + 1}"] for wi in range(N_WIN)])
        rows.append(r)
res7 = pd.DataFrame(rows)
flat_mean = res7[res7.method == "flat"]["mean"].iloc[0]
res7["vs_flat"] = res7["mean"] / flat_mean - 1
res7 = res7.sort_values("mean")
print(f"Weekly WAPE (lower is better); windows w1 = latest. Same 8-week total in every row, only the shape differs.")
display(res7.round(3).reset_index(drop=True))

best = res7.iloc[0]
print(f"flat Chronos-3: {flat_mean:.3f}   best: {best.method} (years={best.years}, smooth={best.smooth}) {best['mean']:.3f}  "
      f"({best.vs_flat:+.1%}). Picked on the same windows it is scored on, so treat the gain as optimistic.")


# 4. Plots: (a) weekly WAPE by shape method and window, (b) customer 1045, latest window, flat vs shaped lines
show = ["flat", YOURS, "A pure pattern"]
sub = res7[(res7.years == PATTERN_YEARS) & (res7.smooth == PATTERN_SMOOTH) & res7.method.isin(show)].set_index("method").loc[show]
ax = sub[["w1", "w2", "w3", "w4"]].T.plot.bar(figsize=(9, 3.6), rot=0, width=0.8,
                                                color=["#d95f02", "#7570b3", "#9aa0a6"])
ax.set_xticklabels(["window 1 (latest)", "window 2", "window 3", "window 4"])
ax.set_ylabel("weekly WAPE")
ax.set_title(f"Weekly error by shape method ({PATTERN_YEARS}-yr pattern, smooth={PATTERN_SMOOTH}); same 8-week total in all")
plt.tight_layout(); plt.show()

CUST = 1045
w0 = cache[0]
ids = [i for i, key in enumerate(w0["keys"]) if key[1] == CUST]
fig, axes = plt.subplots(1, len(ids), figsize=(4.8 * len(ids), 3.6), squeeze=False)
for ax, i in zip(axes.flat, ids):
    key = w0["keys"][i]
    s = fam_all[key]
    idx = s.loc[w0["cut"] + W: w0["cut"] + H8 * W].index
    p = pattern_share(s, w0["cut"], H8, PATTERN_YEARS, PATTERN_SMOOTH)
    sh = shapes(w0["C"][i], p)
    hist = s.loc[:w0["cut"]].iloc[-52:]
    ax.plot(hist.index, hist.values, color="#5f6368", lw=1.1, label="history")
    ax.plot(idx, w0["actual"][i], color="#1a73e8", lw=1.8, marker="o", ms=3, label="actual")
    ax.plot(idx, w0["T"][i] * sh["flat"], color="#d95f02", lw=1.6, marker="o", ms=3, label="flat (Chronos-3)")
    ax.plot(idx, final_forecast(w0["T"][i], w0["C"][i], p), color="#7570b3", lw=1.6, marker="s", ms=3, label=f"final (alpha={ALPHA})")
    ax.plot(idx, w0["T"][i] * sh["A pure pattern"], color="#2e7d32", lw=1.4, marker="^", ms=3, label="A pure pattern")
    ax.axvline(w0["cut"], color="k", ls=":", lw=0.8); ax.set_title(str(key[2]), fontsize=9); ax.tick_params(labelsize=7)
axes.flat[0].legend(fontsize=7, loc="upper left")
fig.suptitle(f"Customer {CUST}, latest 8 weeks: same total, different shapes", y=1.0)
fig.tight_layout(); plt.show()
