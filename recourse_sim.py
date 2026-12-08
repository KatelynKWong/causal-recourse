"""
Effect of feature dependency (positive / none / negative) on recourse.

Setup (2 features, linear classifier):
  Structural model:  x1 ~ N(0,1)
                     x2 = beta * x1 + sqrt(1 - beta^2) * eps     (corr(x1, x2) = beta)
  Classifier:        approve if  w . x + b >= 0,   ||w|| = 1, w = (cos(phi), sin(phi))
                     (w is the weight vector; we fix its length and sweep its DIRECTION phi)

Actions a = (a1, a2) are interventions on the features. Because x1 causes x2:
  x1' = x1 + a1
  x2' = x2 + beta * a1 + a2          <- acting on x1 also moves x2
So the score changes by  w_eff . a,  with  w_eff = (w1 + beta*w2, w2).

Two recourse methods (both minimum L2 cost in action space):
  NAIVE  : assumes features are independent -> uses w          (ignores propagation)
  AWARE  : accounts for the dependency      -> uses w_eff

Metrics:
  - naive validity : fraction of naive recommendations that actually flip the decision
  - cost ratio     : aware cost / naive cost  (= ||w|| / ||w_eff|| in this linear model)
  - cost of each method (mean over denied individuals)

Run:  python recourse_sim.py
Outputs: fig_lines.png, fig_heatmaps.png
"""
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

rng = np.random.default_rng(0)


def sample(n, beta):
    x1 = rng.normal(size=n)
    eps = rng.normal(size=n)
    x2 = beta * x1 + np.sqrt(1 - beta**2) * eps
    return np.column_stack([x1, x2])


def w_from_angle(phi):
    return np.array([np.cos(phi), np.sin(phi)])


def apply_action(X, a, beta):
    """Push actions through the structural model (x1 -> x2)."""
    X2 = X.copy()
    X2[:, 0] += a[:, 0]
    X2[:, 1] += beta * a[:, 0] + a[:, 1]
    return X2


def evaluate(beta, phi, b=0.0, n=5000, margin=0.1):
    w = w_from_angle(phi)
    w_eff = np.array([w[0] + beta * w[1], w[1]])

    X = sample(n, beta)
    s = X @ w + b
    denied = s < 0
    X, s = X[denied], s[denied]
    need = -s + margin  # score increase required to be approved with a small margin

    # Min-L2 action to raise score by `need`: a = need * v / ||v||^2
    a_naive = np.outer(need / (w @ w), w)
    a_aware = np.outer(need / (w_eff @ w_eff), w_eff)

    cost_naive = np.linalg.norm(a_naive, axis=1)
    cost_aware = np.linalg.norm(a_aware, axis=1)

    ok_naive = (apply_action(X, a_naive, beta) @ w + b) >= 0
    ok_aware = (apply_action(X, a_aware, beta) @ w + b) >= -1e-9
    assert ok_aware.all(), "aware recourse should always be valid"

    return dict(
        naive_validity=ok_naive.mean(),
        cost_naive=cost_naive.mean(),
        cost_aware=cost_aware.mean(),
        cost_ratio=cost_aware.mean() / cost_naive.mean(),
    )


# ---------- Figure 1: three named weight directions, sweep beta ----------
betas = np.linspace(-0.9, 0.9, 37)
cases = {
    "same-sign w (phi=45°)": np.pi / 4,
    "orthogonal-ish w (phi=90°, only x2 matters)": np.pi / 2,
    "opposite-sign w (phi=135°)": 3 * np.pi / 4,
}

fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for name, phi in cases.items():
    res = [evaluate(bt, phi) for bt in betas]
    axes[0].plot(betas, [r["naive_validity"] for r in res], label=name)
    axes[1].plot(betas, [r["cost_ratio"] for r in res], label=name)
    axes[2].plot(betas, [r["cost_aware"] for r in res], label=name)
axes[0].set_title("Naive recourse validity")
axes[0].set_ylabel("fraction that actually flips")
axes[1].set_title("Cost ratio: aware / naive")
axes[1].axhline(1, color="k", lw=0.5)
axes[2].set_title("Mean cost of aware (valid) recourse")
for ax in axes:
    ax.set_xlabel("dependency beta  (corr(x1, x2))")
axes[0].legend(fontsize=7)
plt.tight_layout()
plt.savefig("fig_lines.png", dpi=150)

# ---------- Figure 2: heatmaps over (beta, phi) ----------
phis = np.linspace(0, np.pi, 61)  # direction of w
betas2 = np.linspace(-0.9, 0.9, 41)
V = np.zeros((len(phis), len(betas2)))
R = np.zeros_like(V)
for i, p in enumerate(phis):
    for j, bt in enumerate(betas2):
        r = evaluate(bt, p, n=2000)
        V[i, j] = r["naive_validity"]
        R[i, j] = np.log2(r["cost_ratio"])

fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
ext = [betas2[0], betas2[-1], np.degrees(phis[0]), np.degrees(phis[-1])]
im0 = axes[0].imshow(V, origin="lower", aspect="auto", extent=ext, vmin=0, vmax=1)
axes[0].set_title("Naive recourse validity")
plt.colorbar(im0, ax=axes[0])
lim = np.abs(R).max()
im1 = axes[1].imshow(R, origin="lower", aspect="auto", extent=ext,
                     cmap="RdBu_r", vmin=-lim, vmax=lim)
axes[1].set_title("log2(aware cost / naive cost)\nred = dependency makes recourse costlier")
plt.colorbar(im1, ax=axes[1])
for ax in axes:
    ax.set_xlabel("dependency beta")
    ax.set_ylabel("angle of w (degrees)")
plt.tight_layout()
plt.savefig("fig_heatmaps.png", dpi=150)

# ---------- Small summary table ----------
print(f"{'beta':>6} {'phi':>5} | {'naive valid':>11} {'cost naive':>10} {'cost aware':>10} {'ratio':>6}")
for phi_deg in (45, 135):
    for bt in (-0.8, 0.0, 0.8):
        r = evaluate(bt, np.radians(phi_deg), n=20000)
        print(f"{bt:6.1f} {phi_deg:5d} | {r['naive_validity']:11.2f} "
              f"{r['cost_naive']:10.2f} {r['cost_aware']:10.2f} {r['cost_ratio']:6.2f}")
