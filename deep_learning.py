"""
deep_learning.py - Optimizers for deep learning on Fashion-MNIST (Keras 3).

Cleaned-up version of the "Deep learning" notebook from fmin.xyz
(https://github.com/MerkulovDaniil/optim/blob/master/assets/Notebooks/Deep%20learning.ipynb).

Sections
  1. Data loading (once) + a validation split held out from the training set
  2. Baseline MLP
  3. Optimizer comparison: SGD, RMSprop, Adagrad, Adam, Nadam
  4. CNN, with and without dropout
  5. Plain gradient descent on f(x) = x^2
  6. Baseline SGD vs. Snapshot Ensemble with cosine annealing (Huang et al., 2017)
  7. Aggregated Momentum (AggMo) optimizer (Lucas et al., 2019)

Run the full experiments (best on a GPU / Colab):
    python deep_learning.py
Quick check that every section runs, on random data, in about a minute on CPU:
    SMOKE_TEST=1 python deep_learning.py
Figures are written to ./figures/.
"""
import os

import numpy as np
import matplotlib

if os.environ.get("MPLBACKEND") is None and not os.environ.get("DISPLAY"):
    matplotlib.use("Agg")  # headless: save figures instead of showing them
import matplotlib.pyplot as plt

import keras
from keras import layers

SMOKE = os.environ.get("SMOKE_TEST") == "1"
SEED = 42
os.makedirs("figures", exist_ok=True)
keras.utils.set_random_seed(SEED)


def epochs(n):
    """Use 1 epoch in smoke-test mode, otherwise n."""
    return 1 if SMOKE else n


def save(name):
    plt.tight_layout()
    plt.savefig(os.path.join("figures", name), dpi=110)
    plt.close()


# ============================================================ 1. Data
def load_data():
    if SMOKE:
        rng = np.random.default_rng(SEED)
        X_train = rng.random((2000, 28, 28)).astype("float32")
        y_train = rng.integers(0, 10, 2000)
        X_test = rng.random((500, 28, 28)).astype("float32")
        y_test = rng.integers(0, 10, 500)
    else:
        (X_train, y_train), (X_test, y_test) = keras.datasets.fashion_mnist.load_data()
        X_train, X_test = X_train.astype("float32") / 255.0, X_test.astype("float32") / 255.0

    # Hold out the last 10% of the training set for validation.
    # The test set is touched only for the final numbers, never for choosing an optimizer.
    n_val = len(X_train) // 10
    X_val, y_val = X_train[-n_val:], y_train[-n_val:]
    X_train, y_train = X_train[:-n_val], y_train[:-n_val]

    to_cat = lambda y: keras.utils.to_categorical(y, 10)
    data = {
        "X_train": X_train, "y_train": to_cat(y_train),
        "X_val": X_val, "y_val": to_cat(y_val),
        "X_test": X_test, "y_test": to_cat(y_test),
    }
    # (N, 28, 28) -> (N, 28, 28, 1) for Conv2D
    for k in ("X_train", "X_val", "X_test"):
        data[k + "_img"] = data[k][..., None]
    return data


D = load_data()
print("Train / val / test:", D["X_train"].shape, D["X_val"].shape, D["X_test"].shape)

plt.figure(figsize=(3, 3))
i = np.random.randint(len(D["X_train"]))
plt.imshow(D["X_train"][i], cmap="gray")
plt.title(f"Sample #{i}, class {D['y_train'][i].argmax()}")
plt.axis("off")
save("sample.png")


# ============================================================ 2. Baseline MLP
def mlp(hidden=(128,)):
    model = keras.Sequential([keras.Input((28, 28)), layers.Flatten()])
    for h in hidden:
        model.add(layers.Dense(h, activation="relu"))
    model.add(layers.Dense(10, activation="softmax"))
    return model


model = mlp()
model.compile(loss="categorical_crossentropy", optimizer="adam", metrics=["accuracy"])
model.fit(D["X_train"], D["y_train"], epochs=epochs(5), batch_size=256,
          validation_data=(D["X_val"], D["y_val"]), verbose=2)
model.summary()
loss, acc = model.evaluate(D["X_test"], D["y_test"], verbose=0)
print(f"Baseline MLP test accuracy: {acc:.4f}")


# ============================================================ 3. Optimizer comparison
optimizers = ["sgd", "rmsprop", "adagrad", "adam", "nadam"]
histories = {}
for opt in optimizers:
    print(f"--- {opt}")
    keras.utils.set_random_seed(SEED)  # same initial weights for every optimizer
    m = mlp(hidden=(128, 32))
    m.compile(loss="categorical_crossentropy", optimizer=opt, metrics=["accuracy"])
    h = m.fit(D["X_train"], D["y_train"], validation_data=(D["X_val"], D["y_val"]),
              epochs=epochs(15), batch_size=64, verbose=2)
    histories[opt] = h.history

fig = plt.figure(figsize=(16, 9))
fig.suptitle("MLP on Fashion-MNIST, batch size 64 (default learning rate for each optimizer)")
panels = [("loss", "Train loss", True), ("accuracy", "Train accuracy", False),
          ("val_loss", "Validation loss", True), ("val_accuracy", "Validation accuracy", False)]
for k, (key, label, log) in enumerate(panels, 1):
    plt.subplot(2, 2, k)
    for opt, hist in histories.items():
        (plt.semilogy if log else plt.plot)(hist[key], label=opt)  # Keras 3 keys: 'accuracy', not 'acc'
    plt.xlabel("epoch")
    plt.ylabel(label)
    plt.legend()
save("MLP_optims.svg")


# ============================================================ 4. CNN, with and without dropout
def cnn(dropout=False):
    model = keras.Sequential([
        keras.Input((28, 28, 1)),
        layers.Conv2D(32, (3, 3), activation="relu"),
        layers.MaxPooling2D((2, 2)),
    ])
    if dropout:
        model.add(layers.Dropout(0.25))
    model.add(layers.Flatten())
    model.add(layers.Dense(128, activation="relu"))
    if dropout:
        model.add(layers.Dropout(0.5))
    model.add(layers.Dense(10, activation="softmax"))
    return model


def plot_history(hist, title, fname):
    plt.figure(figsize=(14, 5))
    for k, (a, b, ylabel) in enumerate([("loss", "val_loss", "Loss"),
                                        ("accuracy", "val_accuracy", "Accuracy")], 1):
        plt.subplot(1, 2, k)
        plt.plot(hist[a], marker="o", label="Train")
        plt.plot(hist[b], marker="o", label="Validation")
        plt.title(f"{title}: {ylabel}")
        plt.xlabel("Epoch")
        plt.ylabel(ylabel)
        plt.grid(True)
        plt.legend()
    save(fname)


for use_dropout, n_ep in [(False, 5), (True, 10)]:
    name = "CNN + dropout" if use_dropout else "CNN"
    m = cnn(use_dropout)
    m.compile(optimizer="adam", loss="categorical_crossentropy", metrics=["accuracy"])
    h = m.fit(D["X_train_img"], D["y_train"], epochs=epochs(n_ep), batch_size=256,
              validation_data=(D["X_val_img"], D["y_val"]), verbose=2)
    plot_history(h.history, name, f"{name.replace(' + ', '_').lower()}.png")


# ============================================================ 5. Gradient descent on f(x) = x^2
lr, x = 0.1, 10.0
print(f"\nGradient descent on f(x)=x^2, start x={x}")
for t in range(20):
    x -= lr * 2 * x  # f'(x) = 2x
    print(f"step {t + 1:02d}: x = {x:.4f}, f(x) = {x * x:.6f}")
# Each step multiplies x by (1 - 2*lr) = 0.8, so convergence is linear (geometric).


# ============================================================ 6. SGD vs. Snapshot Ensemble
class SnapshotEnsemble(keras.callbacks.Callback):
    """Cyclic cosine annealing; save weights at the end of each cycle (Huang et al., 2017, arXiv:1704.00109)."""

    def __init__(self, total_epochs, num_cycles, max_lr):
        super().__init__()
        self.epochs_per_cycle = total_epochs // num_cycles
        self.max_lr = max_lr
        self.snapshots = []

    def lr_at(self, epoch):
        t = epoch % self.epochs_per_cycle
        return self.max_lr / 2 * (np.cos(np.pi * t / self.epochs_per_cycle) + 1)

    def on_epoch_begin(self, epoch, logs=None):
        self.model.optimizer.learning_rate.assign(self.lr_at(epoch))

    def on_epoch_end(self, epoch, logs=None):
        if (epoch + 1) % self.epochs_per_cycle == 0:
            self.snapshots.append(self.model.get_weights())
            print(f"  snapshot {len(self.snapshots)} saved at epoch {epoch + 1}")


TOTAL, CYCLES, MAX_LR = (3, 3, 0.1) if SMOKE else (15, 3, 0.1)

keras.utils.set_random_seed(SEED)
sgd_model = cnn(dropout=True)
sgd_model.compile(optimizer=keras.optimizers.SGD(MAX_LR), loss="categorical_crossentropy", metrics=["accuracy"])
h_sgd = sgd_model.fit(D["X_train_img"], D["y_train"], epochs=TOTAL, batch_size=256,
                      validation_data=(D["X_val_img"], D["y_val"]), verbose=2)

keras.utils.set_random_seed(SEED)
snap_model = cnn(dropout=True)
snap_model.compile(optimizer=keras.optimizers.SGD(MAX_LR), loss="categorical_crossentropy", metrics=["accuracy"])
snap_cb = SnapshotEnsemble(TOTAL, CYCLES, MAX_LR)
h_snap = snap_model.fit(D["X_train_img"], D["y_train"], epochs=TOTAL, batch_size=256,
                        validation_data=(D["X_val_img"], D["y_val"]), callbacks=[snap_cb], verbose=2)

tmp = cnn(dropout=True)
probs = []
for w in snap_cb.snapshots:
    tmp.set_weights(w)
    probs.append(tmp.predict(D["X_test_img"], batch_size=256, verbose=0))
y_true = D["y_test"].argmax(1)
ens_acc = np.mean(np.mean(probs, axis=0).argmax(1) == y_true)
_, sgd_acc = sgd_model.evaluate(D["X_test_img"], D["y_test"], verbose=0)
_, last_acc = snap_model.evaluate(D["X_test_img"], D["y_test"], verbose=0)
print("=== Test accuracy (one seed; repeat with several seeds before drawing conclusions) ===")
print(f"Constant-LR SGD:                {sgd_acc:.4%}")
print(f"Last snapshot alone:            {last_acc:.4%}")
print(f"Snapshot ensemble ({len(probs)} models):  {ens_acc:.4%}")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
ep = np.arange(1, TOTAL + 1)
ax1.plot(ep, [snap_cb.lr_at(e) for e in range(TOTAL)], lw=2.5)
for k in range(1, CYCLES + 1):
    ax1.axvline(k * snap_cb.epochs_per_cycle, color="red", ls="--", alpha=0.7)
ax1.set(title="Cyclic cosine annealing (red = snapshot)", xlabel="Epoch", ylabel="Learning rate")
ax2.plot(ep, h_sgd.history["val_accuracy"], marker="o", label="Constant-LR SGD")
ax2.plot(ep, h_snap.history["val_accuracy"], marker="s", label="Cosine-annealed run")
ax2.axhline(ens_acc, color="green", ls="-.", label=f"Snapshot ensemble, test ({ens_acc:.2%})")
ax2.set(title="Validation accuracy", xlabel="Epoch", ylabel="Accuracy")
ax2.legend()
for a in (ax1, ax2):
    a.grid(True, ls=":")
save("snapshot_ensemble.png")

# Schematic only: the paths below are hand-placed to illustrate the idea, not computed.
xs = np.linspace(-3, 3, 300)
X, Y = np.meshgrid(xs, xs)
Z = (3 * (1 - X) ** 2 * np.exp(-X**2 - (Y + 1) ** 2)
     - 10 * (X / 5 - X**3 - Y**5) * np.exp(-X**2 - Y**2)
     - 1 / 3 * np.exp(-(X + 1) ** 2 - Y**2))
sgd_path = ([-1.5, -1.2, -0.9, -0.7, -0.6, -0.58], [2.0, 1.6, 1.4, 1.3, 1.15, 1.1])
snap_path = ([-1.5, -0.5, 0.2, 0.4, 1.0, 1.5, 1.8, 1.9], [2.0, 0.9, 0.5, -0.5, -1.2, -1.4, -1.6, -1.62])
fig, ax = plt.subplots(figsize=(10, 8))
cs = ax.contourf(X, Y, Z, levels=25, cmap="Spectral_r", alpha=0.85)
fig.colorbar(cs, ax=ax, label="Loss")
ax.plot(*sgd_path, "k--o", lw=2, label="SGD: settles in one basin")
ax.plot(*snap_path, color="purple", marker="s", lw=2.5, label="Snapshot: visits several basins")
for n, k in enumerate([3, 5, 7], 1):
    ax.plot(snap_path[0][k], snap_path[1][k], "ro", ms=12, mec="black")
    ax.annotate(f"M{n}", (snap_path[0][k] + 0.12, snap_path[1][k] + 0.1), fontweight="bold",
                bbox=dict(fc="white", alpha=0.85, boxstyle="round,pad=0.2"))
ax.set(title="Schematic: SGD vs. Snapshot Ensemble (illustrative paths)",
       xlabel="parameter 1", ylabel="parameter 2")
ax.legend(loc="upper right")
save("snapshot_schematic.png")


# ============================================================ 7. AggMo
class AggMo(keras.optimizers.Optimizer):
    """Aggregated Momentum (Lucas, Sun, Zemel, Grosse 2019, arXiv:1804.00325).

    Keeps one velocity per damping factor beta and moves by their average:
        v_i <- beta_i * v_i - lr * g
        w   <- w + mean_i(v_i)
    """

    def __init__(self, learning_rate=0.1, betas=(0.0, 0.9, 0.99), name="AggMo", **kwargs):
        super().__init__(learning_rate=learning_rate, name=name, **kwargs)
        self.betas = tuple(float(b) for b in betas)

    def build(self, var_list):
        if self.built:
            return
        super().build(var_list)
        self.velocities = [
            [self.add_variable_from_reference(v, name=f"velocity_{i}") for v in var_list]
            for i in range(len(self.betas))
        ]

    def update_step(self, gradient, variable, learning_rate):
        lr = keras.ops.cast(learning_rate, variable.dtype)
        g = keras.ops.cast(gradient, variable.dtype)
        idx = self._get_variable_index(variable)
        total = keras.ops.zeros_like(variable)
        for beta, vel in zip(self.betas, self.velocities):
            v = vel[idx]
            self.assign(v, beta * v - lr * g)
            total = total + v
        self.assign_add(variable, total / len(self.betas))

    def get_config(self):
        config = super().get_config()
        config["betas"] = list(self.betas)
        return config


keras.utils.set_random_seed(SEED)
m = mlp(hidden=(128, 32))
# AggMo's effective step is roughly lr / (1 - max beta) on average, so it needs a small lr.
m.compile(optimizer=AggMo(learning_rate=0.01), loss="categorical_crossentropy", metrics=["accuracy"])
h_aggmo = m.fit(D["X_train"], D["y_train"], validation_data=(D["X_val"], D["y_val"]),
                epochs=epochs(10), batch_size=64, verbose=2)
_, aggmo_acc = m.evaluate(D["X_test"], D["y_test"], verbose=0)
print(f"AggMo MLP test accuracy: {aggmo_acc:.4f}")
print("Done. Figures are in ./figures/")
