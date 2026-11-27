# Optimizers for Deep Learning: from x² to snapshot ensembles

[![CI](https://github.com/arkeshbora1-hue/Optimizers-for-Deep-Learning/actions/workflows/ci.yml/badge.svg)](https://github.com/arkeshbora1-hue/Optimizers-for-Deep-Learning/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![Keras](https://img.shields.io/badge/Keras-3-red)
![License](https://img.shields.io/badge/license-MIT-green)

This repo explains gradient-based optimizers with runnable code. It covers plain gradient descent on `x²`, then SGD, Momentum, NAG, Adagrad, RMSprop and Adam on 2-D test surfaces, then real networks on Fashion-MNIST, cyclic cosine snapshot ensembles, and a custom **AggMo** optimizer written for Keras 3.

It began as the *Deep learning* notebook from [fmin.xyz](https://fmin.xyz/) ([original Colab](https://colab.research.google.com/github/MerkulovDaniil/optim/blob/master/assets/Notebooks/Deep%20learning.ipynb)). This version has been cleaned up, has its bugs fixed, and is tested.

---

## The animations

**Image 5: SGD optimization on loss surface contours**

![Optimizers on the Beale function](assets/beale.gif)

All six optimizers start at (1, 1.4) on the [Beale function](https://en.wikipedia.org/wiki/Test_functions_for_optimization), a curved, narrow valley whose minimum is at (3, 0.5) (the white star).
- **SGD with momentum** (teal) and **NAG** (dark) build up speed, swing wide to the south, and then come back along the valley floor.
- **Adagrad**, **RMSprop** and **Adam** rescale each coordinate, so they take a straighter route down the valley.

**Image 6: SGD optimization on saddle point**

![Optimizers at a saddle point](assets/saddle.gif)

The surface is `f(x, y) = x² − y²`, and every run starts at (1, 0.001), almost exactly on the ridge.
- The gradient along *y* starts out tiny, so **plain SGD** (red) slides to the saddle and only creeps away from it. After 60 steps it is still at y ≈ 0.3.
- **Momentum** and **NAG** gather speed along *y* and escape quickly.
- The adaptive methods (**Adagrad**, **RMSprop**, **Adam**) divide by the gradient's running magnitude. That boosts the tiny *y* direction, so they leave the ridge almost immediately.

> These are computed, not drawn. `optim_viz.py` runs every update rule in NumPy and writes each step to `data/trajectories.csv`. Learning rates are tuned **per method** so that each one moves visibly. Read the GIFs as a picture of *behaviour*, not as a benchmark.

Static versions: [`assets/beale.png`](assets/beale.png), [`assets/saddle.png`](assets/saddle.png).

---

## What's inside

```
.
├── deep_learning.py        # Fashion-MNIST: MLP, optimizer comparison, CNN ± dropout,
│                           # GD on x², SGD vs snapshot ensemble, AggMo optimizer
├── optim_viz.py            # NumPy optimizers + animations on Beale and saddle surfaces
├── assets/                 # beale.gif, saddle.gif and their PNG final frames
├── data/trajectories.csv   # every step of every run (function, optimizer, lr, step, x, y, loss)
├── art/
│   ├── gradient_rivers.html  # interactive p5.js piece: momentum walkers on a seeded landscape
│   └── PHILOSOPHY.md         # the idea behind it
├── tests/test_optimizers.py  # gradient checks, convergence checks, AggMo vs NumPy reference
├── .github/workflows/ci.yml  # runs tests, animations and a smoke test on every push
├── requirements.txt
└── LICENSE (MIT)
```

## Quick start

```bash
git clone https://github.com/arkeshbora1-hue/Optimizers-for-Deep-Learning.git && cd REPO
pip install -r requirements.txt

python optim_viz.py                     # regenerate GIFs + data/trajectories.csv (seconds)
pytest -q                               # 6 tests
SMOKE_TEST=1 python deep_learning.py    # every section on random data, ~1 min on CPU
python deep_learning.py                 # the real experiments (GPU / Colab recommended)
```

Figures from `deep_learning.py` are written to `figures/`. On a headless machine they are saved there instead of being shown.

To view the art piece, open `art/gradient_rivers.html` in any browser. Nothing needs installing.

---

## The theory, briefly

Training means minimising a loss $f(\theta)$. All of the methods below use only the gradient $g_t = \nabla f(\theta_t)$, which in practice is computed on a mini-batch. Here $\eta$ is the learning rate.

| Method | Update | Idea |
|---|---|---|
| **GD / SGD** | $\theta_{t+1} = \theta_t - \eta\, g_t$ | Step downhill. On $f(x)=x^2$ each step multiplies $x$ by $(1-2\eta)$, so convergence is geometric (linear). |
| **Momentum** (Polyak) | $v_{t+1} = \beta v_t - \eta g_t,\;\; \theta_{t+1} = \theta_t + v_{t+1}$ | A heavy ball: speed builds up in consistent directions and zig-zags cancel out. |
| **NAG** (Nesterov) | $v_{t+1} = \beta v_t - \eta \nabla f(\theta_t + \beta v_t)$ | Measure the gradient where momentum is about to take you, then correct early. |
| **Adagrad** | $G_t = G_{t-1} + g_t^2,\;\; \theta_{t+1} = \theta_t - \eta\, g_t / \sqrt{G_t}$ | Per-coordinate step sizes. Rare directions get big steps. The steps keep shrinking. |
| **RMSprop** | $E_t = \rho E_{t-1} + (1-\rho) g_t^2,\;\; \theta_{t+1} = \theta_t - \eta\, g_t/\sqrt{E_t}$ | Adagrad with a moving average, so the steps stop shrinking. |
| **Adam** | $m_t = \beta_1 m_{t-1} + (1-\beta_1) g_t,\; v_t = \beta_2 v_{t-1} + (1-\beta_2) g_t^2$, then $\theta_{t+1} = \theta_t - \eta\, \hat m_t / (\sqrt{\hat v_t}+\epsilon)$ | Momentum plus RMSprop scaling, with bias correction $\hat m_t = m_t/(1-\beta_1^t)$. |
| **AggMo** | $v^{(i)}_{t+1} = \beta_i v^{(i)}_t - \eta g_t,\;\; \theta_{t+1} = \theta_t + \tfrac1K\sum_i v^{(i)}_{t+1}$ | Several momenta (e.g. β = 0, 0.9, 0.99) averaged together. The fast ones damp the oscillation of the slow ones. |

**Why saddle points matter.** In high dimensions most critical points of a neural-network loss are saddles, not local minima ([Dauphin et al., 2014](https://arxiv.org/abs/1406.2572)). Near a saddle the gradient is small, so plain SGD stalls there, as Image 6 shows. Momentum and adaptive scaling are two different ways out.

**Snapshot ensembles** ([Huang et al., 2017](https://arxiv.org/abs/1704.00109)) restart a cosine learning-rate schedule $\eta(t) = \tfrac{\eta_0}{2}\left(\cos\frac{\pi\,(t \bmod T_c)}{T_c} + 1\right)$ several times. At the bottom of each cycle the weights are saved, and the saved models' predictions are averaged. This gives an ensemble for the cost of training one model.

---

## What was fixed in the original notebook

| # | Problem | Effect | Fix |
|---|---|---|---|
| 1 | `history.history['acc']` / `['val_acc']` | **KeyError** in Keras ≥ 2.3: the keys are `accuracy` / `val_accuracy` | Use the current keys |
| 2 | The test set used as `validation_data` while comparing optimizers | The model choice leaks test information, so final test numbers are optimistic | Hold out 10% of the training set for validation. The test set is used only for final scores |
| 3 | The AggMo optimizer used `add_variable_from_reference(model_variable=…)`, `get_coordinate_list_index`, `tf.identity(v).assign(…)` and a 2-argument `update_step` | **Crashes** in Keras 3 (verified: `TypeError` on the first step) | Rewrote it on `keras.optimizers.Optimizer`. A unit test checks it against a NumPy reference |
| 4 | Dataset loaded 3 times, the same plotting cell repeated 3 times | Clutter, plus a silent reset of the labels back to integers | Load once, with shared helpers |
| 5 | The "SGD vs snapshot path" landscape plots used hand-placed points but were titled as optimization paths | Could be read as real results | Kept one plot, labelled as a schematic. Real paths are in `optim_viz.py` |
| 6 | No random seed, single run | Optimizer rankings can flip between runs | `keras.utils.set_random_seed(42)`, with the same initial weights for every optimizer. The README warns that one seed is not proof |
| 7 | `Dense(input_shape=…)` after `Flatten` | Ignored argument, a warning in Keras 3 | `keras.Input(...)` first |

---

## Data validation

The trajectory data was checked before publishing.

- **Completeness:** 2,172 rows. 6 optimizers × 301 steps on Beale and 6 × 61 on the saddle. No missing values, no duplicate (function, optimizer, step) rows.
- **Recomputed loss:** every `loss` value was recomputed from its `x, y`. The largest relative difference is 1.3 × 10⁻⁴, which comes from storing 6 significant digits.
- **Sanity:** on Beale every run starts at loss 33.0 and ends between 0.0048 and 0.014. Plain SGD, NAG, Adagrad and Adam never increase the loss. Momentum increases it on 4 steps and RMSprop on 1, which is the expected overshoot.
- **Gradients:** the analytic Beale gradient matches finite differences at 4 points (`tests/`).

**Caveats.** There is one starting point per surface, the learning rates are hand-tuned per method, and the experiments are deterministic. The results show *how* each method moves, not which one is best in general. The Fashion-MNIST numbers come from one seed. Repeat with several seeds before comparing optimizers.

---

## Interactive extras

- **Dashboard:** an interactive version of the trajectory data, with paths and loss curves on both surfaces, hover values, and a table of final points. It was published as a Claude artifact alongside this repo.
- **Gradient Rivers** (`art/gradient_rivers.html`): about 1,400 heavy-ball walkers on a seeded landscape. Each walker has its own β. Warm colours mean little memory and cool colours mean a lot, and the colour pools show the basins of attraction. Sliders control the learning rate, mean β, the spread of β, the number of minima and the ruggedness. You can download a PNG. See [`art/PHILOSOPHY.md`](art/PHILOSOPHY.md).

---

## References

- Ruder, *An overview of gradient descent optimization algorithms* (2016): [arXiv:1609.04747](https://arxiv.org/abs/1609.04747)
- Kingma & Ba, *Adam* (2014): [arXiv:1412.6980](https://arxiv.org/abs/1412.6980)
- Loshchilov & Hutter, *SGDR: warm restarts* (2016): [arXiv:1608.03983](https://arxiv.org/abs/1608.03983)
- Huang et al., *Snapshot Ensembles: Train 1, get M for free* (2017): [arXiv:1704.00109](https://arxiv.org/abs/1704.00109)
- Lucas et al., *Aggregated Momentum* (2018): [arXiv:1804.00325](https://arxiv.org/abs/1804.00325)
- Dauphin et al., *Identifying and attacking the saddle point problem* (2014): [arXiv:1406.2572](https://arxiv.org/abs/1406.2572)
- Goh, *Why Momentum Really Works*, Distill (2017): [distill.pub/2017/momentum](https://distill.pub/2017/momentum/)
- Course material: [fmin.xyz](https://fmin.xyz/), the source of the original notebook

The animations here were written from scratch. They follow the classic Beale and saddle comparisons popularised by Alec Radford and Sebastian Ruder's survey.

## License

MIT. See [LICENSE](LICENSE).
