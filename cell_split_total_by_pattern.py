# Paste into a new code cell AFTER the Experiment 5 cell (needs fam_all, pipe, I50, chronos_total, END, W from earlier cells).
# Customer 1045: forecast the 8-week TOTAL with Chronos-3, then spread it over the 8 weeks using the weekly pattern of the
# same weeks in previous years (same family). Compared with Chronos-3's own weekly median line (flat).
CUST = 1045
H8 = 8
CUT8 = END - H8 * W                       # last training week; the last 8 weeks of data are hidden
NYEARS = 2                                # average the pattern over this many previous years
SMOOTH = 1                                # 1 = raw weekly pattern; 3 = 3-week moving average of the pattern first
HIST = 52

ks = [k for k in sorted(fam_all) if k[1] == CUST and len(fam_all[k].loc[:CUT8]) >= 52 + 52 * (NYEARS - 1)]
tr = [fam_all[k].loc[:CUT8].values.astype("float32") for k in ks]

total = chronos_total(tr, H8)                                                   # 8-week total (median)
weekly = pipe.predict(tr, prediction_length=H8, cross_learning=False)           # Chronos-3 weekly line


def pattern(s, cut, h, years, smooth):
    """Average share of each week in the h-week total, taken from the same weeks `years` years earlier."""
    s = s.rolling(smooth, center=True, min_periods=1).mean() if smooth > 1 else s
    shares = []
    for y in range(1, years + 1):
        v = s.loc[cut + W * (1 - 52 * y): cut + W * (h - 52 * y)].values
        if len(v) == h and v.sum() > 0:
            shares.append(v / v.sum())
    return np.mean(shares, axis=0) if shares else np.full(h, 1 / h)             # no usable history -> equal weeks


rows = []
fig, axes = plt.subplots(1, len(ks), figsize=(4.8 * len(ks), 3.6), squeeze=False)
for ax, k, t, wk, y in zip(axes.flat, ks, total, weekly, tr):
    s = fam_all[k]
    act = s.loc[CUT8 + W: CUT8 + H8 * W]
    idx = act.index
    split = t * pattern(s, CUT8, H8, NYEARS, SMOOTH)
    flat = wk[0].numpy()[I50]
    hist = s.loc[:CUT8].iloc[-HIST:]
    ax.plot(hist.index, hist.values, color="#5f6368", lw=1.1, label="history")
    ax.plot(idx, act.values, color="#1a73e8", lw=1.8, marker="o", ms=3, label="actual")
    ax.plot(idx, flat, color="#d95f02", lw=1.5, marker="o", ms=3, label="Chronos-3 weekly median")
    ax.plot(idx, split, color="#2e7d32", lw=1.8, marker="s", ms=3, label="total split by last year's pattern")
    ax.axvline(CUT8, color="k", ls=":", lw=0.8)
    ax.set_title(f"{k[2]}  (8-wk total: actual {act.sum():,.0f}, fcst {t:,.0f})", fontsize=9)
    ax.tick_params(labelsize=7)
    a = act.values
    rows.append(dict(family=k[2], actual_total=a.sum(), fcst_total=t,
                     weekly_WAPE_flat=np.abs(a - flat).sum() / a.sum(),
                     weekly_WAPE_split=np.abs(a - split).sum() / a.sum()))
axes.flat[0].legend(fontsize=7, loc="upper left")
fig.suptitle(f"Customer {CUST}: Chronos-3 total spread over weeks ({NYEARS}-yr pattern, smooth={SMOOTH})", y=1.0)
fig.tight_layout(); plt.show()

res = pd.DataFrame(rows).set_index("family")
w_ = res.actual_total                                       # weight each family's WAPE by its actual volume
res.loc["ALL"] = [w_.sum(), res.fcst_total.sum(),
                  (res.weekly_WAPE_flat * w_).sum() / w_.sum(), (res.weekly_WAPE_split * w_).sum() / w_.sum()]
print("Weekly WAPE = sum |actual_week - forecast_week| / sum actual (the total is identical in both lines; only the shape differs)")
display(res.round(2))
