"""
optim_viz.py - Animate classic optimizers on 2D test functions.

Produces:
  assets/beale.gif         SGD, Momentum, NAG, Adagrad, RMSprop, Adam on the Beale function
  assets/saddle.gif        the same optimizers on the saddle f(x, y) = x^2 - y^2
  assets/beale.png         final frame (static fallback)
  assets/saddle.png        final frame (static fallback)
  data/trajectories.csv    every step of every run (function, optimizer, step, x, y, loss)

Everything is computed here with NumPy; nothing is hand-drawn.
Run:  python optim_viz.py
"""
import csv
import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.colors import LogNorm

os.makedirs("assets", exist_ok=True)
os.makedirs("data", exist_ok=True)


# ---------------------------------------------------------------- test functions
def beale(p):
    x, y = p
    return (1.5 - x + x * y) ** 2 + (2.25 - x + x * y**2) ** 2 + (2.625 - x + x * y**3) ** 2


def beale_grad(p):
    x, y = p
    a = 1.5 - x + x * y
    b = 2.25 - x + x * y**2
    c = 2.625 - x + x * y**3
    dx = 2 * a * (y - 1) + 2 * b * (y**2 - 1) + 2 * c * (y**3 - 1)
    dy = 2 * a * x + 2 * b * 2 * x * y + 2 * c * 3 * x * y**2
    return np.array([dx, dy])


def saddle(p):
    x, y = p
    return x**2 - y**2


def saddle_grad(p):
    x, y = p
    return np.array([2 * x, -2 * y])


# ---------------------------------------------------------------- optimizers
# Each optimizer is a function (grad_fn, x0, lr, steps) -> array of points (steps+1, 2)
def sgd(grad, x0, lr, steps):
    x = np.array(x0, float)
    path = [x.copy()]
    for _ in range(steps):
        x = x - lr * grad(x)
        path.append(x.copy())
    return np.array(path)


def momentum(grad, x0, lr, steps, beta=0.9):
    x = np.array(x0, float)
    v = np.zeros(2)
    path = [x.copy()]
    for _ in range(steps):
        v = beta * v - lr * grad(x)
        x = x + v
        path.append(x.copy())
    return np.array(path)


def nag(grad, x0, lr, steps, beta=0.9):
    x = np.array(x0, float)
    v = np.zeros(2)
    path = [x.copy()]
    for _ in range(steps):
        v = beta * v - lr * grad(x + beta * v)  # look-ahead gradient
        x = x + v
        path.append(x.copy())
    return np.array(path)


def adagrad(grad, x0, lr, steps, eps=1e-8):
    x = np.array(x0, float)
    G = np.zeros(2)
    path = [x.copy()]
    for _ in range(steps):
        g = grad(x)
        G += g**2
        x = x - lr * g / (np.sqrt(G) + eps)
        path.append(x.copy())
    return np.array(path)


def rmsprop(grad, x0, lr, steps, rho=0.9, eps=1e-8):
    x = np.array(x0, float)
    E = np.zeros(2)
    path = [x.copy()]
    for _ in range(steps):
        g = grad(x)
        E = rho * E + (1 - rho) * g**2
        x = x - lr * g / (np.sqrt(E) + eps)
        path.append(x.copy())
    return np.array(path)


def adam(grad, x0, lr, steps, b1=0.9, b2=0.999, eps=1e-8):
    x = np.array(x0, float)
    m = np.zeros(2)
    v = np.zeros(2)
    path = [x.copy()]
    for t in range(1, steps + 1):
        g = grad(x)
        m = b1 * m + (1 - b1) * g
        v = b2 * v + (1 - b2) * g**2
        m_hat = m / (1 - b1**t)
        v_hat = v / (1 - b2**t)
        x = x - lr * m_hat / (np.sqrt(v_hat) + eps)
        path.append(x.copy())
    return np.array(path)


COLORS = {
    "SGD": "#e63946",
    "Momentum": "#2a9d8f",
    "NAG": "#264653",
    "Adagrad": "#f4a261",
    "RMSprop": "#8338ec",
    "Adam": "#ff006e",
}

# Learning rates are tuned per problem so every method moves visibly; they are NOT a fair benchmark.
EXPERIMENTS = {
    "beale": dict(
        f=beale, grad=beale_grad, x0=(1.0, 1.4), steps=300, minimum=(3.0, 0.5),
        xlim=(-0.5, 4.5), ylim=(-1.5, 2.0), log=True,
        title="Optimizers on the Beale function (minimum at (3, 0.5))",
        lrs={"SGD": 0.01, "Momentum": 0.001, "NAG": 0.001, "Adagrad": 0.3, "RMSprop": 0.01, "Adam": 0.05},
    ),
    "saddle": dict(
        f=saddle, grad=saddle_grad, x0=(1.0, 1e-3), steps=60, minimum=None,
        xlim=(-1.2, 1.2), ylim=(-1.2, 1.2), log=False,
        title="Optimizers at a saddle point  f(x, y) = x² − y²",
        lrs={"SGD": 0.05, "Momentum": 0.02, "NAG": 0.02, "Adagrad": 0.1, "RMSprop": 0.02, "Adam": 0.05},
    ),
}

METHODS = {"SGD": sgd, "Momentum": momentum, "NAG": nag, "Adagrad": adagrad, "RMSprop": rmsprop, "Adam": adam}


def run(name, cfg):
    paths = {}
    for opt, fn in METHODS.items():
        p = fn(cfg["grad"], cfg["x0"], cfg["lrs"][opt], cfg["steps"])
        # clip runaway points (saddle escapes to infinity) so plots stay readable
        p = np.clip(p, -50, 50)
        paths[opt] = p
    return paths


def animate(name, cfg, paths, frames=80):
    xs = np.linspace(*cfg["xlim"], 300)
    ys = np.linspace(*cfg["ylim"], 300)
    X, Y = np.meshgrid(xs, ys)
    Z = cfg["f"]((X, Y))

    fig, ax = plt.subplots(figsize=(8, 6), dpi=90)
    if cfg["log"]:
        ax.contourf(X, Y, Z, levels=np.logspace(-3, 5, 33), norm=LogNorm(), cmap="Greys_r", alpha=0.7, extend="both")
        ax.contour(X, Y, Z, levels=np.logspace(-3, 5, 17), norm=LogNorm(), colors="white", linewidths=0.4, alpha=0.5)
    else:
        ax.contourf(X, Y, Z, levels=30, cmap="coolwarm", alpha=0.85)
        ax.contour(X, Y, Z, levels=15, colors="white", linewidths=0.4, alpha=0.5)
    if cfg["minimum"]:
        ax.plot(*cfg["minimum"], "w*", markersize=16, markeredgecolor="black")
    ax.plot(*cfg["x0"], "ko", markersize=6)
    ax.set_xlim(cfg["xlim"])
    ax.set_ylim(cfg["ylim"])
    ax.set_title(cfg["title"], fontsize=12)
    ax.set_xlabel("x")
    ax.set_ylabel("y")

    lines, heads = {}, {}
    for opt, c in COLORS.items():
        (lines[opt],) = ax.plot([], [], color=c, lw=2, label=f"{opt} (lr={cfg['lrs'][opt]})")
        (heads[opt],) = ax.plot([], [], "o", color=c, markersize=7, markeredgecolor="white")
    ax.legend(loc="upper right", fontsize=8, framealpha=0.9)

    steps = cfg["steps"]
    idx = np.unique(np.linspace(0, steps, frames).astype(int))

    def update(k):
        i = idx[k]
        for opt, p in paths.items():
            lines[opt].set_data(p[: i + 1, 0], p[: i + 1, 1])
            heads[opt].set_data([p[i, 0]], [p[i, 1]])
        return list(lines.values()) + list(heads.values())

    anim = FuncAnimation(fig, update, frames=len(idx), blit=True)
    anim.save(f"assets/{name}.gif", writer=PillowWriter(fps=15))
    update(len(idx) - 1)
    fig.savefig(f"assets/{name}.png", bbox_inches="tight")
    plt.close(fig)


def main():
    rows = []
    for name, cfg in EXPERIMENTS.items():
        paths = run(name, cfg)
        animate(name, cfg, paths)
        for opt, p in paths.items():
            for step, (x, y) in enumerate(p):
                rows.append([name, opt, cfg["lrs"][opt], step, f"{x:.6g}", f"{y:.6g}", f"{cfg['f']((x, y)):.6g}"])
        print(f"{name}: final points")
        for opt, p in paths.items():
            print(f"  {opt:9s} -> ({p[-1, 0]: .4f}, {p[-1, 1]: .4f})  f = {cfg['f'](p[-1]):.5g}")
    with open("data/trajectories.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["function", "optimizer", "lr", "step", "x", "y", "loss"])
        w.writerows(rows)


if __name__ == "__main__":
    main()
