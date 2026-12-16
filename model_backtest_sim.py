"""Model validation: a credit (PD) model fails its backtest. What do we do?

A simulated case. A probability-of-default model is built on year 0 data. In year 1
the economy shifts (more borrowers with low income and a higher base default rate).
We backtest the model, separate ranking from calibration, and test a recalibration
on a later year 2 sample.

All data is synthetic. Run:  python model_backtest_sim.py
"""
import math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SEED = 42
N_DEV, N_MON, N_OOT = 50_000, 40_000, 40_000
BETA = np.array([-3.6, -0.9, 0.7, 0.5])       # intercept, income, debt ratio, utilisation
SHIFT_INTERCEPT = 0.45                         # year 1 and 2: higher base default risk
SHIFT_INCOME_MEAN = -0.30                      # year 1 and 2: more lower-income borrowers
N_GRADES = 10
ALPHA = 0.05

def expit(z): return 1.0 / (1.0 + np.exp(-z))
def logit(p): return np.log(p / (1 - p))

def make_year(n, rng, shifted):
    X = rng.normal(size=(n, 3))
    if shifted:
        X[:, 0] += SHIFT_INCOME_MEAN
    Xd = np.column_stack([np.ones(n), X])
    z = Xd @ BETA + (SHIFT_INTERCEPT if shifted else 0.0)
    y = (rng.random(n) < expit(z)).astype(float)
    return Xd, y

def fit_logistic(Xd, y, offset=None, iters=25):
    """Plain Newton-Raphson logistic regression (no penalty)."""
    off = np.zeros(len(y)) if offset is None else offset
    b = np.zeros(Xd.shape[1])
    for _ in range(iters):
        p = expit(Xd @ b + off)
        W = p * (1 - p)
        g = Xd.T @ (y - p)
        H = (Xd * W[:, None]).T @ Xd
        b = b + np.linalg.solve(H, g)
    return b

def auc(y, s):
    """Probability a random defaulter scores higher than a random non-defaulter."""
    order = np.argsort(s)
    ranks = np.empty(len(s)); ranks[order] = np.arange(1, len(s) + 1)
    n1 = y.sum(); n0 = len(y) - n1
    return (ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)

def binom_upper_tail(k, n, p):
    """Exact P(X >= k) for X ~ Binomial(n, p), via log-pmf (no scipy needed)."""
    ks = np.arange(k, n + 1)
    logpmf = (math.lgamma(n + 1) - np.array([math.lgamma(i + 1) for i in ks])
              - np.array([math.lgamma(n - i + 1) for i in ks])
              + ks * math.log(p) + (n - ks) * math.log(1 - p))
    return float(np.exp(logpmf).sum())

def psi(expected, actual, edges):
    """Population Stability Index between two score samples on fixed bins."""
    e = np.histogram(expected, edges)[0] / len(expected)
    a = np.histogram(actual, edges)[0] / len(actual)
    e, a = np.clip(e, 1e-6, None), np.clip(a, 1e-6, None)
    return float(((a - e) * np.log(a / e)).sum())

def grade_table(p_pred, y, edges):
    g = np.clip(np.digitize(p_pred, edges[1:-1]), 0, N_GRADES - 1)
    rows = []
    for k in range(N_GRADES):
        m = g == k
        n, d = int(m.sum()), int(y[m].sum())
        pp = float(p_pred[m].mean())
        rows.append((k + 1, n, pp, d / n, d, binom_upper_tail(d, n, pp)))
    return rows

def main():
    rng = np.random.default_rng(SEED)
    Xd, yd = make_year(N_DEV, rng, shifted=False)
    Xm, ym = make_year(N_MON, rng, shifted=True)
    Xo, yo = make_year(N_OOT, rng, shifted=True)

    b = fit_logistic(Xd, yd)
    pd_dev, pd_mon, pd_oot = expit(Xd @ b), expit(Xm @ b), expit(Xo @ b)
    edges = np.quantile(pd_dev, np.linspace(0, 1, N_GRADES + 1))
    edges[0], edges[-1] = 0.0, 1.0

    print("MODEL (fitted on year 0):", np.round(b, 2))
    print(f"Default rate: dev {yd.mean():.2%} | year 1 {ym.mean():.2%} | year 2 {yo.mean():.2%}")
    print(f"Average predicted PD in year 1: {pd_mon.mean():.2%}")
    print(f"AUC (ranking): dev {auc(yd, pd_dev):.3f} | year 1 {auc(ym, pd_mon):.3f}")
    print(f"PSI of predicted PD, dev vs year 1: {psi(pd_dev, pd_mon, edges):.3f}")

    print("\nYEAR 1 BACKTEST BY GRADE (one-sided exact binomial: observed higher than predicted)")
    print("grade    n  predicted  observed  defaults  p-value")
    t1 = grade_table(pd_mon, ym, edges)
    for r in t1:
        print(f"{r[0]:>5} {r[1]:>5}  {r[2]:>8.2%}  {r[3]:>8.2%}  {r[4]:>8}  {r[5]:.4f}")
    fails1 = sum(r[5] < ALPHA for r in t1)
    d_all = int(ym.sum()); p_all = float(pd_mon.mean())
    print(f"Grades failing at {ALPHA:.0%}: {fails1} of {N_GRADES}  (chance alone would fail about {N_GRADES*ALPHA:.1f})")
    print(f"Portfolio test: predicted {p_all:.2%}, observed {d_all/N_MON:.2%}, p-value {binom_upper_tail(d_all, N_MON, p_all):.2e}")

    # calibration-in-the-large and slope
    a_off = fit_logistic(np.ones((N_MON, 1)), ym, offset=logit(pd_mon))[0]
    cal = fit_logistic(np.column_stack([np.ones(N_MON), logit(pd_mon)]), ym)
    print(f"Calibration intercept shift (offset only): {a_off:+.2f}  (true shift {SHIFT_INTERCEPT:+.2f})")
    print(f"Calibration intercept / slope: {cal[0]:+.2f} / {cal[1]:.2f}  (ideal 0 / 1)")

    # recalibrate on year 1, test on year 2
    pd_oot_new = expit(logit(pd_oot) + a_off)
    print(f"\nYEAR 2 CHECK (out of time)")
    print(f"Observed default rate {yo.mean():.2%} | old model predicts {pd_oot.mean():.2%} | recalibrated predicts {pd_oot_new.mean():.2%}")
    print(f"AUC old {auc(yo, pd_oot):.3f} | recalibrated {auc(yo, pd_oot_new):.3f}  (ranking is unchanged by a shift)")
    ll = lambda p, y: float(-(y*np.log(p)+(1-y)*np.log(1-p)).mean())
    print(f"Log loss old {ll(pd_oot, yo):.4f} | recalibrated {ll(pd_oot_new, yo):.4f}")
    for lab, p in (("old", pd_oot), ("recalibrated", pd_oot_new)):
        t = grade_table(p, yo, edges)
        print(f"  {lab}: grades failing at {ALPHA:.0%}: {sum(r[5] < ALPHA for r in t)} of {N_GRADES}")
    d2 = int(yo.sum())
    print(f"  portfolio p-value old {binom_upper_tail(d2, N_OOT, float(pd_oot.mean())):.2e} | recalibrated {binom_upper_tail(d2, N_OOT, float(pd_oot_new.mean())):.3f}")

    plot(t1, pd_dev, pd_mon, pd_oot, pd_oot_new, yo, edges)

def plot(t1, pd_dev, pd_mon, pd_oot, pd_oot_new, yo, edges):
    BG, INK, MUTED = "#0B1220", "#F4F6FB", "#A9B6CF"
    BLUE, ORANGE, GREEN = "#3987e5", "#d95926", "#199e70"
    plt.rcParams.update({"figure.facecolor": BG, "axes.facecolor": BG, "axes.edgecolor": MUTED,
                         "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                         "text.color": INK, "font.size": 11})
    fig, ax = plt.subplots(1, 3, figsize=(16, 5.4))
    fig.suptitle("Model fails its backtest: ranking holds, levels do not (simulated, synthetic data)",
                 fontsize=15, fontweight="bold", y=1.0)

    # (a) predicted vs observed by grade
    x = np.arange(1, N_GRADES + 1)
    pred = np.array([r[2] for r in t1]) * 100; obs = np.array([r[3] for r in t1]) * 100
    w = 0.38
    ax[0].bar(x - w/2, pred, w, color=BLUE, label="Model predicted")
    ax[0].bar(x + w/2, obs, w, color=ORANGE, label="Observed in year 1")
    for xi, r in zip(x, t1):
        if r[5] < ALPHA:
            ax[0].text(xi + w/2, r[3]*100 + 0.25, "*", ha="center", color=INK, fontsize=16)
    ax[0].set_xticks(x); ax[0].set_xlabel("Risk grade (1 = safest)"); ax[0].set_ylabel("Default rate (%)")
    ax[0].set_title("Backtest by grade  (* = fails at 5%)", color=INK, loc="left")
    ax[0].legend(frameon=False, loc="upper left")

    # (b) predicted PD distribution dev vs year 1
    bins = np.linspace(0, 0.12, 49)
    ax[1].hist(pd_dev, bins=bins, density=True, alpha=.65, color=BLUE, label="Development (year 0)")
    ax[1].hist(pd_mon, bins=bins, density=True, alpha=.65, color=ORANGE, label="Year 1")
    ax[1].set_xlim(0, .12); ax[1].set_xlabel("Model predicted default probability (shown up to 12%)"); ax[1].set_ylabel("Density")
    ax[1].set_title(f"Inputs barely moved  (PSI {psi(pd_dev, pd_mon, edges):.2f}, alert at 0.10)", color=INK, loc="left")
    ax[1].legend(frameon=False, loc="upper right")

    # (c) year 2 predicted vs observed by decile of predicted risk, old vs recalibrated
    for p, col, lab in ((pd_oot, ORANGE, "Original model"), (pd_oot_new, GREEN, "Recalibrated on year 1")):
        q = np.quantile(p, np.linspace(0, 1, 11)); g = np.clip(np.digitize(p, q[1:-1]), 0, 9)
        xs = [p[g == k].mean()*100 for k in range(10)]; ys = [yo[g == k].mean()*100 for k in range(10)]
        ax[2].plot(xs, ys, "o-", color=col, lw=2, ms=6, label=lab)
    lim = 40
    ax[2].plot([0, lim], [0, lim], "--", color=MUTED, lw=1.5, label="Perfect calibration")
    ax[2].set_xlim(0, lim); ax[2].set_ylim(0, lim)
    ax[2].set_xlabel("Predicted default rate (%)"); ax[2].set_ylabel("Observed default rate (%)")
    ax[2].set_title("Year 2 check (out of time)", color=INK, loc="left")
    ax[2].legend(frameon=False, loc="upper left")

    for a in ax:
        for s in ("top", "right"): a.spines[s].set_visible(False)
        a.grid(color=MUTED, alpha=.15)
    fig.text(0.01, -0.02, "Synthetic borrowers: 50,000 (year 0), 40,000 (year 1), 40,000 (year 2), seed 42. "
             "Binomial tests assume independent defaults. Education only.", color=MUTED, fontsize=9)
    fig.tight_layout()
    fig.savefig("backtest.png", dpi=160, bbox_inches="tight", facecolor=BG)

if __name__ == "__main__":
    main()
