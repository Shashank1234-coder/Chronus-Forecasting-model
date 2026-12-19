# Paste into a new code cell AFTER the Experiment 5 cell (needs fam_all, pipe, I50, chronos_total, END, W, H8, CUT8, q_lo, q_hi
# from the earlier cells, so run the plot cell first).
# One customer: weekly series vs 2-week buckets. Same 8 hidden weeks (= 4 two-week buckets), same model.
CUST = 1045
BUCKET = 2                                # weeks per bucket; try 4 as well
H8 = 8
CUT8 = END - H8 * W
q_lo, q_hi = pipe.quantiles.index(0.1), pipe.quantiles.index(0.9)
STEPS = H8 // BUCKET


def bucketed(values, b):
    """Sum consecutive b-week blocks, aligned so the last block ends at the cut-off."""
    n = len(values) // b * b
    return values[-n:].reshape(-1, b).sum(axis=1)


ks = [k for k in sorted(fam_all) if k[1] == CUST and len(fam_all[k].loc[:CUT8]) >= 52]
tr_w = {k: fam_all[k].loc[:CUT8].values.astype("float32") for k in ks}
tr_b = {k: bucketed(tr_w[k], BUCKET).astype("float32") for k in ks}

tot_w = chronos_total([tr_w[k] for k in ks], H8)               # 8-week total from the weekly series
tot_b = chronos_total([tr_b[k] for k in ks], STEPS)            # 8-week total from the 2-week buckets
step_b = pipe.predict([tr_b[k] for k in ks], prediction_length=STEPS, cross_learning=False)

rows = []
for i, k in enumerate(ks):
    act = fam_all[k].loc[CUT8 + W: CUT8 + H8 * W].sum()
    rows.append(dict(family=k[2], actual=act, weekly_fcst=tot_w[i], bucket_fcst=tot_b[i],
                     weekly_err=tot_w[i] / act - 1, bucket_err=tot_b[i] / act - 1))
res = pd.DataFrame(rows).set_index("family")
tot = res[["actual", "weekly_fcst", "bucket_fcst"]].sum()
print(f"Customer {CUST}: 8-week total per family, weekly series vs {BUCKET}-week buckets")
display(res.round(2))
print(f"WAPE  weekly: {np.abs(res.actual - res.weekly_fcst).sum() / res.actual.sum():.3f}   "
      f"{BUCKET}-week: {np.abs(res.actual - res.bucket_fcst).sum() / res.actual.sum():.3f}")
print(f"bias  weekly: {tot.weekly_fcst / tot.actual - 1:+.3f}   {BUCKET}-week: {tot.bucket_fcst / tot.actual - 1:+.3f}")

fig, axes = plt.subplots(1, len(ks), figsize=(4.5 * len(ks), 3.2), squeeze=False)
for ax, k, p in zip(axes.flat, ks, step_b):
    s = fam_all[k]
    hist = tr_b[k][-26:]
    act = bucketed(s.loc[CUT8 + W: CUT8 + H8 * W].values, BUCKET)
    x_h = np.arange(-len(hist) + 1, 1)
    x_f = np.arange(1, STEPS + 1)
    ax.plot(x_h, hist, color="#5f6368", lw=1.2, label="history")
    ax.plot(x_f, act, color="#1a73e8", marker="o", lw=1.8, label="actual")
    ax.plot(x_f, p[0].numpy()[I50], color="#d95f02", marker="o", lw=1.8, label="Chronos-3")
    ax.fill_between(x_f, p[0].numpy()[q_lo], p[0].numpy()[q_hi], color="#d95f02", alpha=0.15)
    ax.axvline(0.5, color="k", ls=":", lw=0.8)
    ax.set_title(f"{k[2]} ({BUCKET}-week buckets)", fontsize=9); ax.tick_params(labelsize=7)
axes.flat[0].legend(fontsize=7)
fig.tight_layout(); plt.show()
