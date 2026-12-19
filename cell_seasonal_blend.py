# Paste into a new code cell AFTER the Experiment 5 cell (needs fam_all, fam_keys, covariates, chronos_total, score,
# END, H, W from the earlier cells).
#
# Experiment 6: can seasonal covariates and a blend with seasonal naive fix the under-forecast?
# Same unit as Experiment 5 (customer x product family), same 4 rolling 12-week windows, so the numbers are comparable.
#
#   chronos3            plain, history only
#   chronos3_calendar   + holiday / shutdown days (as before)
#   chronos3_seasonal   + week-of-year sin/cos (yearly cycle; known in advance)
#   chronos3_seas_cal   + both
#   seasonal_naive      same 12 weeks one year earlier
#   blend_50            0.5 * chronos3_seas_cal + 0.5 * seasonal_naive
#   blend_plain_50      0.5 * chronos3 + 0.5 * seasonal_naive   (blend without covariates, for reference)

def seasonal_cov(idx):
    """Yearly-cycle features for the given weekly index: two sin/cos harmonics of the week of year."""
    ang = 2 * np.pi * idx.isocalendar().week.values.astype(float) / 52.18
    return {"sin1": np.sin(ang), "cos1": np.cos(ang), "sin2": np.sin(2 * ang), "cos2": np.cos(2 * ang)}


def with_cov(tenant, idx, use_cal, use_seas):
    c = {}
    if use_cal:
        c.update(covariates(tenant, idx))
    if use_seas:
        c.update(seasonal_cov(idx))
    return c


def backtest_seasonal(keys, cut, h=H):
    rows, ins = [], {"plain": [], "cal": [], "seas": [], "both": []}
    for k in keys:
        s = fam_all[k]
        tr, ho = s.loc[:cut], s.loc[cut + W: cut + h * W]
        if len(tr) < 52 or len(ho) < h:
            continue
        y = tr.values.astype("float32")
        ins["plain"].append(y)
        for name, (cal, seas) in {"cal": (True, False), "seas": (False, True), "both": (True, True)}.items():
            ins[name].append({"target": y,
                              "past_covariates": with_cov(k[0], tr.index, cal, seas),
                              "future_covariates": with_cov(k[0], ho.index, cal, seas)})
        rows.append(dict(customer_id=k[1], family=k[2], actual=ho.sum(), seasonal_naive=tr.values[-52:][:h].sum()))
    df = pd.DataFrame(rows)
    df["chronos3"] = chronos_total(ins["plain"], h)
    df["chronos3_calendar"] = chronos_total(ins["cal"], h)
    df["chronos3_seasonal"] = chronos_total(ins["seas"], h)
    df["chronos3_seas_cal"] = chronos_total(ins["both"], h)
    df["blend_50"] = 0.5 * df.chronos3_seas_cal + 0.5 * df.seasonal_naive
    df["blend_plain_50"] = 0.5 * df.chronos3 + 0.5 * df.seasonal_naive
    return df


M6 = ["chronos3", "chronos3_calendar", "chronos3_seasonal", "chronos3_seas_cal",
      "seasonal_naive", "blend_plain_50", "blend_50"]
res6, frames6 = [], []
for k in range(4):
    cut = END - H * W - 8 * k * W
    r = backtest_seasonal(fam_keys, cut)
    sc = score(r, M6)
    sc["holdout"] = f"{(cut + W).date()} .. {(cut + H * W).date()}"
    sc["n_series"] = len(r)
    res6.append(sc.reset_index())
    frames6.append(r.assign(holdout=sc["holdout"].iloc[0]))
roll6 = pd.concat(res6)
wape6 = roll6.pivot(index="holdout", columns="method", values="WAPE").sort_index()[M6]
bias6 = roll6.pivot(index="holdout", columns="method", values="bias").sort_index()[M6]
print("WAPE of the 12-week total per customer x family (lower is better)"); display(wape6)
print("Bias: sum forecast / sum actual - 1 (closer to 0 is better)"); display(bias6)
summary6 = pd.DataFrame({"mean WAPE": wape6.mean(), "mean bias": bias6.mean(), "mean |bias|": bias6.abs().mean()}).round(3)
print("Average over windows:"); display(summary6)

wape6.plot.bar(figsize=(11, 4), rot=15, width=0.85)
plt.ylabel("WAPE of 12-week total"); plt.legend(fontsize=7, ncol=2); plt.tight_layout(); plt.show()

# How much of the blend gain depends on the 50/50 choice? (picked on these same windows, so treat as optimistic)
allr = pd.concat(frames6)
rows = []
for wt in np.linspace(0, 1, 11):
    for h_, g in allr.groupby("holdout"):
        f = wt * g.chronos3_seas_cal + (1 - wt) * g.seasonal_naive
        rows.append(dict(w_chronos=round(wt, 1), holdout=h_, WAPE=np.abs(g.actual - f).sum() / g.actual.sum(),
                         bias=f.sum() / g.actual.sum() - 1))
sweep = pd.DataFrame(rows).groupby("w_chronos")[["WAPE", "bias"]].mean().round(3)
print("Blend weight on Chronos-3 (seasonal + calendar covariates); the rest is seasonal naive"); display(sweep)
