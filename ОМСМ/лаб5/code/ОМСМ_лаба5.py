# -*- coding: utf-8 -*-
"""ЛР5. Обмежена машина Больцмана (RBM). Варіант 10 - відновлення пропущених пікселів.
КА-33: Тодощенко Є., Сивенко К., Слюсар О.

Запуск: python ОМСМ_лаба5.py            (усе: обов'язкова частина + варіант 10)
        python ОМСМ_лаба5.py check      (лише перевірки коректності)
Базова реалізація RBM - rbm_base.py (без змін)."""

#1. Імпорт і параметри експерименту
from __future__ import annotations

import csv
import json
import platform
import sys
import time
from itertools import product
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import matplotlib
import numpy as np
import scipy
import sklearn
import threadpoolctl
from matplotlib.patches import Rectangle
from scipy.special import logsumexp
from threadpoolctl import threadpool_limits

from rbm_base import BernoulliRBM, check_implementation, image_grid, prepare_data

import matplotlib.pyplot as plt

OUT = HERE / "outputs"
SEEDS = (0, 1, 2)
FINAL_SEED = 0
RATES = (0.25, 0.50)
N_STEPS, BURN_IN, THIN = 500, 100, 10
SAVE_AT = tuple(range(BURN_IN + THIN, N_STEPS + 1, THIN))
MASK_SEED = 1010
CHAIN_SEED = 2026
BOOT_SEED = 77
N_BOOT = 10000
SPLIT_ID = {"validation": 1, "test": 2}
METHODS = {
    "gibbs": "Гіббс: середнє 40 станів",
    "gibbs_rb": "Гіббс: середнє p(v|h) (дод.)",
    "freq": "Частотний train-прогноз",
}
assert len(SAVE_AT) == 40 and SAVE_AT[0] == 110 and SAVE_AT[-1] == 500


class Tee:
    def __init__(self, path):
        self.file = open(path, "w", encoding="utf-8")
        self.stdout = sys.stdout

    def write(self, text):
        self.stdout.write(text)
        self.file.write(text)

    def flush(self):
        self.stdout.flush()
        self.file.flush()


def mean_sd(values):
    values = np.asarray(values, dtype=float)
    return float(values.mean()), float(values.std(ddof=1)) if len(values) > 1 else 0.0


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


#2. Маски пропусків: випадковий порядок 64 позицій для кожного зображення
def make_orders(n_images, generator):
    return np.stack([generator.permutation(64) for _ in range(n_images)])


def missing_mask(order, rate):
    n_missing = int(round(rate * order.shape[1]))
    mask = np.zeros(order.shape, dtype=bool)
    np.put_along_axis(mask, order[:, :n_missing], True, axis=1)
    return mask


def observed_values(X, mask):
    """Спостережені значення окремо від маски: на пропущених позиціях NaN."""
    return np.where(mask, np.nan, X)


#3. Умовне семплювання Гіббса з фіксацією відомих пікселів
def conditional_gibbs(model, observed, mask, init_freq, rng,
                      n_steps=N_STEPS, burn_in=BURN_IN, thin=THIN):
    """Ланцюг v -> h -> v; після кожного переходу відомі пікселі повертаються
    до спостережених значень. Зберігаються стани після переходів
    burn_in+thin, ..., n_steps. Повертає збережені стани та p(v|h)."""
    known = ~mask
    clamp = np.where(mask, 0.0, observed)
    init = (rng.random(mask.shape) < init_freq).astype(float)
    v = np.where(mask, init, clamp)
    saved_states, saved_probs, violations = [], [], 0
    for step in range(1, n_steps + 1):
        ph = model.hidden_prob(v)
        h = (rng.random(ph.shape) < ph).astype(float)
        pv = model.visible_prob(h)
        v_new = (rng.random(pv.shape) < pv).astype(float)
        v = np.where(mask, v_new, clamp)
        violations += int(np.count_nonzero(v[known] != observed[known]))
        if step > burn_in and (step - burn_in) % thin == 0:
            saved_states.append(v.astype(np.uint8))
            saved_probs.append(np.where(mask, pv, clamp))
    return {
        "states": np.stack(saved_states),
        "probs": np.stack(saved_probs),
        "clamp_violations": violations,
        "clamp_checks": int(known.sum()) * n_steps,
    }


#4. Метрики лише на пропущених позиціях
def missing_metrics(pred, truth, mask):
    error = (pred - truth) ** 2
    wrong = ((pred >= 0.5).astype(float) != truth)
    per_image = (error * mask).sum(axis=1) / mask.sum(axis=1)
    return {
        "brier": float(error[mask].mean()),
        "bit_error": float(wrong[mask].mean()),
        "per_image_brier": per_image,
    }


def share_better(per_image, per_image_ref):
    return float(np.mean(per_image < per_image_ref))


def running_brier(saved, truth, mask):
    """Brier поточного середнього перших k збережених станів, k = 1..40."""
    cumulative = np.cumsum(saved.astype(float), axis=0)
    counts = np.arange(1, len(saved) + 1)[:, None, None]
    return [float((((cumulative[k] / counts[k]) - truth) ** 2)[mask].mean())
            for k in range(len(saved))]


def chain_diagnostics(model, X, order, freq):
    """Чутливість до ланцюга (seed 0, validation): незалежний повторний ланцюг
    і ланцюг з нульовою ініціалізацією пропусків. Це не доказ перемішування."""
    report = {}
    for r_id, rate in enumerate(RATES):
        mask = missing_mask(order, rate)
        observed = observed_values(X, mask)
        preds = {}
        for name, init, key in (("main", freq, 0), ("repeat", freq, 1),
                                ("zero_init", np.zeros(64), 2)):
            rng = np.random.default_rng([CHAIN_SEED, 0, SPLIT_ID["validation"], r_id]
                                        if key == 0 else [CHAIN_SEED + key, 0, r_id])
            res = conditional_gibbs(model, observed, mask, init, rng)
            preds[name] = res["states"].mean(axis=0)
        report[f"r={rate:.2f}"] = {
            name: missing_metrics(p, X, mask)["brier"] for name, p in preds.items()}
        for name in ("repeat", "zero_init"):
            report[f"r={rate:.2f}"][f"mean_abs_diff_{name}"] = float(
                np.abs(preds[name] - preds["main"])[mask].mean())
    return report


#5. Перевірки коректності
def exact_conditional_check():
    """Мала RBM (D=6, H=3): порівняння розподілу ланцюга з точним
    p(v_miss | v_obs), обчисленим перебором через вільну енергію."""
    rng = np.random.default_rng(5)
    model = BernoulliRBM(n_hidden=3)
    model.W = rng.normal(0.0, 1.0, (6, 3))
    model.a = rng.normal(0.0, 0.5, 6)
    model.b = rng.normal(0.0, 0.5, 3)
    v_obs = np.array([1.0, 0.0, 1.0, 1.0, 0.0, 0.0])
    mask_row = np.array([False, True, False, True, False, True])
    free = np.flatnonzero(mask_row)
    configs = np.array(list(product((0.0, 1.0), repeat=len(free))))
    full = np.repeat(v_obs[None, :], len(configs), axis=0)
    full[:, free] = configs
    log_p = -model.free_energy(full)
    exact_joint = np.exp(log_p - logsumexp(log_p))
    exact_marg = exact_joint @ configs

    n_chains = 4000
    mask = np.repeat(mask_row[None, :], n_chains, axis=0)
    observed = observed_values(np.repeat(v_obs[None, :], n_chains, axis=0), mask)
    result = conditional_gibbs(model, observed, mask, np.full(6, 0.5),
                               np.random.default_rng(11))
    samples = result["states"][:, :, free].reshape(-1, len(free))
    codes = samples @ (2 ** np.arange(len(free))[::-1])
    emp_joint = np.bincount(codes, minlength=len(configs)) / len(codes)
    emp_marg = samples.mean(axis=0)
    report = {
        "exact_marginals": exact_marg.round(4).tolist(),
        "chain_marginals": emp_marg.round(4).tolist(),
        "max_abs_marginal_error": float(np.max(np.abs(emp_marg - exact_marg))),
        "total_variation_joint": float(0.5 * np.abs(emp_joint - exact_joint).sum()),
        "n_samples": int(len(codes)),
        "clamp_violations": result["clamp_violations"],
        "finite_with_nan_observed": bool(np.isfinite(result["probs"]).all()),
    }
    assert report["max_abs_marginal_error"] < 0.02, report
    assert report["total_variation_joint"] < 0.03, report
    assert report["clamp_violations"] == 0 and report["finite_with_nan_observed"]
    return report


def run_checks():
    base = check_implementation()
    print("Перевірка формул rbm_base (точний перебір 2x2):",
          {k: f"{v:.1e}" for k, v in base.items()})
    cond = exact_conditional_check()
    print(f"Умовний Гіббс на малій RBM: макс. похибка маргіналів "
          f"{cond['max_abs_marginal_error']:.4f}, TV {cond['total_variation_joint']:.4f} "
          f"за {cond['n_samples']} станів, порушень фіксації {cond['clamp_violations']}")
    return {"rbm_base_formulas": base, "conditional_sampler": cond}


#6. Обов'язкова частина: базова RBM на трьох seeds
def train_base(data):
    X_train = data["X"][data["train"]]
    X_val = data["X"][data["validation"]]
    models, rows = {}, []
    for seed in SEEDS:
        model = BernoulliRBM(seed=seed).fit(X_train, X_val, verbose=False)
        final = model.history[-1]
        rows.append({
            "seed": seed,
            "train_mse": final["train_mse"],
            "train_log_pl_per_bit": final["train_log_pl_per_bit"],
            "validation_mse": final["validation_mse"],
            "validation_log_pl_per_bit": final["validation_log_pl_per_bit"],
            "weight_norm": final["weight_norm"],
            "mean_hidden_activation": final["mean_hidden_activation"],
            "training_seconds": model.training_seconds,
        })
        write_csv(OUT / f"history_seed{seed}.csv", model.history)
        np.savez_compressed(OUT / f"model_seed{seed}.npz", W=model.W, a=model.a, b=model.b)
        models[seed] = model
        print(f"seed={seed}: val log PL/bit={final['validation_log_pl_per_bit']:.5f}, "
              f"val MSE={final['validation_mse']:.5f}, час {model.training_seconds:.2f} c")
    write_csv(OUT / "base_runs.csv", rows)
    summary = {}
    for key in rows[0]:
        if key != "seed":
            m, s = mean_sd([r[key] for r in rows])
            summary[key] = {"mean": m, "sd": s}
    return models, rows, summary


def frequency_reference(X_train, X_eval):
    """Незалежна бернуллієва модель з train-частот (кліп 0.01-0.99 для log)."""
    f = X_train.mean(axis=0)
    p = np.clip(f, 0.01, 0.99)
    log_lik = X_eval * np.log(p) + (1 - X_eval) * np.log(1 - p)
    return {"mse": float(np.mean((X_eval - f) ** 2)),
            "log_pl_per_bit": float(log_lik.mean())}


#7. Варіант 10: відновлення пропусків на validation (усі seeds) і test (seed 0)
def impute_split(models, seeds, split, X, orders, freq):
    rows, curves, outputs = [], {}, {}
    for r_id, rate in enumerate(RATES):
        mask = missing_mask(orders, rate)
        observed = observed_values(X, mask)
        freq_pred = np.where(mask, freq[None, :], X)
        freq_m = missing_metrics(freq_pred, X, mask)
        for seed in seeds:
            rng = np.random.default_rng([CHAIN_SEED, seed, SPLIT_ID[split], r_id])
            started = time.perf_counter()
            res = conditional_gibbs(models[seed], observed, mask, freq, rng)
            seconds = time.perf_counter() - started
            assert res["clamp_violations"] == 0
            pred = res["states"].mean(axis=0)
            pred_rb = res["probs"].mean(axis=0)
            assert np.array_equal(pred[~mask], X[~mask])
            gibbs_m = missing_metrics(pred, X, mask)
            rb_m = missing_metrics(pred_rb, X, mask)
            curves[(seed, rate)] = running_brier(res["states"], X, mask)
            curves[(seed, rate, "rb")] = running_brier(res["probs"], X, mask)
            outputs[(seed, rate)] = {"mask": mask, "pred": pred, "pred_rb": pred_rb,
                                     "freq": freq_pred, "gibbs_m": gibbs_m,
                                     "freq_m": freq_m, "rb_m": rb_m}
            for method, m in (("gibbs", gibbs_m), ("gibbs_rb", rb_m), ("freq", freq_m)):
                rows.append({
                    "split": split, "seed": seed, "rate": rate,
                    "n_missing_per_image": int(mask[0].sum()),
                    "method": method, "brier_mse": m["brier"],
                    "bit_error_rate": m["bit_error"],
                    "share_images_better_than_freq": share_better(
                        m["per_image_brier"], freq_m["per_image_brier"])
                    if method != "freq" else None,
                    "ones_share_missing": float(X[mask].mean()),
                    "seconds": seconds if method != "freq" else 0.0,
                    "clamp_violations": res["clamp_violations"],
                    "clamp_checks": res["clamp_checks"],
                })
            print(f"{split} seed={seed} r={rate:.2f}: Brier Гіббс={gibbs_m['brier']:.4f} "
                  f"(p(v|h) {rb_m['brier']:.4f}), частотний={freq_m['brier']:.4f}; "
                  f"помилки бітів {gibbs_m['bit_error']:.4f} / {freq_m['bit_error']:.4f}; "
                  f"{seconds:.1f} c; порушень фіксації 0 з {res['clamp_checks']}")
    return rows, curves, outputs


def summarize(rows):
    summary = []
    for rate in RATES:
        for method in METHODS:
            sel = [r for r in rows if r["rate"] == rate and r["method"] == method]
            b_m, b_s = mean_sd([r["brier_mse"] for r in sel])
            e_m, e_s = mean_sd([r["bit_error_rate"] for r in sel])
            t_m, t_s = mean_sd([r["seconds"] for r in sel])
            summary.append({"rate": rate, "method": method, "n_seeds": len(sel),
                            "brier_mean": b_m, "brier_sd": b_s,
                            "bit_error_mean": e_m, "bit_error_sd": e_s,
                            "seconds_mean": t_m, "seconds_sd": t_s})
    return summary


def paired_bootstrap(diff, generator, n_boot=N_BOOT):
    idx = generator.integers(0, len(diff), (n_boot, len(diff)))
    boot = diff[idx].mean(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    p = 2 * min((boot >= 0).mean(), (boot <= 0).mean())
    return {"mean_diff": float(diff.mean()), "ci_low": float(lo), "ci_high": float(hi),
            "p_two_sided": float(min(1.0, p))}


#8. Рисунки
def plot_learning_curves(models, freq_val):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, metric, title in zip(axes, ("log_pl_per_bit", "mse"),
                                 ("log PL/bit", "MSE реконструкції")):
        for seed, model in models.items():
            ep = [r["epoch"] for r in model.history]
            ax.plot(ep, [r[f"train_{metric}"] for r in model.history], "--",
                    color=f"C{seed}", alpha=0.6, label=f"train, seed {seed}")
            ax.plot(ep, [r[f"validation_{metric}"] for r in model.history], "-o",
                    ms=3, color=f"C{seed}", label=f"validation, seed {seed}")
        ax.axhline(freq_val[metric], color="gray", ls=":", label="частотна модель (val)")
        ax.set(xlabel="Епоха", ylabel=title)
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "learning_curves.png", dpi=150)
    plt.close(fig)


def plot_reconstructions(model, X_val):
    n = 12
    rec = model.reconstruction(X_val[:n])
    fig, axes = plt.subplots(2, n, figsize=(12, 2.4))
    for i in range(n):
        for row, img in enumerate((X_val[i], rec[i])):
            axes[row, i].imshow(img.reshape(8, 8), cmap="gray_r", vmin=0, vmax=1)
            axes[row, i].axis("off")
    axes[0, 0].set_title("вхід", fontsize=8, loc="left")
    axes[1, 0].set_title("реконструкція", fontsize=8, loc="left")
    fig.tight_layout()
    fig.savefig(OUT / "reconstructions.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def draw_mask(ax, mask_row):
    for pos in np.flatnonzero(mask_row):
        r, c = divmod(int(pos), 8)
        ax.add_patch(Rectangle((c - 0.5, r - 0.5), 1, 1, fill=False,
                               edgecolor="red", linewidth=0.7))


def plot_examples(out, X, labels, rate, path):
    cols = [int(np.flatnonzero(labels == d)[0]) for d in range(10)]
    mask, pred, freq = out["mask"], out["pred"], out["freq"]
    names = ("Оригінал", "Вхід (пропуски)", "Гіббс: ймовірність",
             "Гіббс: поріг 0.5", "Частотний прогноз")
    fig, axes = plt.subplots(len(names), len(cols), figsize=(11, 6.2))
    for j, i in enumerate(cols):
        masked = np.stack([1 - X[i]] * 3, axis=1)
        masked[mask[i]] = (1.0, 0.75, 0.75)
        images = (1 - X[i], masked, 1 - pred[i], 1 - (pred[i] >= 0.5), 1 - freq[i])
        for k, img in enumerate(images):
            ax = axes[k, j]
            if img.ndim == 2:
                ax.imshow(img.reshape(8, 8, 3), interpolation="nearest")
            else:
                ax.imshow(img.reshape(8, 8), cmap="gray", vmin=0, vmax=1,
                          interpolation="nearest")
            if k >= 1:
                draw_mask(ax, mask[i])
            ax.set_xticks([])
            ax.set_yticks([])
            if j == 0:
                ax.set_ylabel(names[k], fontsize=8)
        axes[0, j].set_title(f"цифра {labels[i]}", fontsize=8)
    fig.suptitle(f"Частка пропусків r = {rate:.2f} (червоні рамки - пропущені пікселі)",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_metric_bars(summary):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    width = 0.26
    for ax, key, title in zip(axes, ("brier", "bit_error"),
                              ("MSE (Brier) на пропусках", "Частка бітових помилок")):
        for k, method in enumerate(METHODS):
            sel = [s for s in summary if s["method"] == method]
            x = np.arange(len(RATES)) + (k - 1) * width
            ax.bar(x, [s[f"{key}_mean"] for s in sel], width,
                   yerr=[s[f"{key}_sd"] for s in sel], capsize=3,
                   label=METHODS[method], color=f"C{k}")
        ax.set_xticks(np.arange(len(RATES)), [f"r = {r:.2f}" for r in RATES])
        ax.set_ylabel(title)
        ax.grid(axis="y", alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "missing_metrics.png", dpi=150)
    plt.close(fig)


def plot_running(curves, freq_brier):
    fig, ax = plt.subplots(figsize=(7, 4))
    for k, rate in enumerate(RATES):
        arr = np.array([curves[(s, rate)] for s in SEEDS])
        m, s = arr.mean(axis=0), arr.std(axis=0, ddof=1)
        ax.plot(SAVE_AT, m, color=f"C{k}", label=f"Гіббс (стани), r = {rate:.2f}")
        ax.fill_between(SAVE_AT, m - s, m + s, color=f"C{k}", alpha=0.2)
        rb = np.array([curves[(s, rate, "rb")] for s in SEEDS]).mean(axis=0)
        ax.plot(SAVE_AT, rb, "--", color=f"C{k}", label=f"Гіббс (p(v|h)), r = {rate:.2f}")
        ax.axhline(freq_brier[rate], color=f"C{k}", ls=":",
                   label=f"частотний, r = {rate:.2f}")
    ax.set(xlabel="Перехід, після якого збережено останній усереднений стан",
           ylabel="Brier на пропусках (validation)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "running_brier.png", dpi=150)
    plt.close(fig)


#9. Головний сценарій
def main():
    OUT.mkdir(exist_ok=True)
    sys.stdout = Tee(OUT / "log.txt")
    started = time.perf_counter()
    print("ЛР5, варіант 10: відновлення пропущених пікселів RBM\n")
    with threadpool_limits(limits=1):
        print("#1. Перевірки коректності")
        checks = run_checks()

        data = prepare_data(8)
        X, y = data["X"], data["y"]
        X_train, X_val, X_test = (X[data[k]] for k in ("train", "validation", "test"))
        y_val = y[data["validation"]]
        freq = X_train.mean(axis=0)
        print(f"\nРозбиття: {len(X_train)} train / {len(X_val)} validation / {len(X_test)} test")
        with open(OUT / "split_indices.json", "w", encoding="utf-8") as f:
            json.dump({k: data[k].tolist() for k in ("train", "validation", "test")}, f)

        print("\n#2. Базова RBM (H=64, CD-1, eta=0.05, batch 64, 60 епох)")
        models, base_rows, base_summary = train_base(data)
        freq_val = frequency_reference(X_train, X_val)
        freq_test = frequency_reference(X_train, X_test)
        final = models[FINAL_SEED]
        base_test = {"mse": final.reconstruction_mse(X_test),
                     "log_pl_per_bit": final.log_pseudolikelihood_per_bit(X_test)}
        print(f"Середнє +- SD: val log PL/bit = {base_summary['validation_log_pl_per_bit']['mean']:.5f}"
              f" +- {base_summary['validation_log_pl_per_bit']['sd']:.5f}; "
              f"val MSE = {base_summary['validation_mse']['mean']:.5f}"
              f" +- {base_summary['validation_mse']['sd']:.5f}")
        print(f"Частотна модель на val: log PL/bit = {freq_val['log_pl_per_bit']:.5f}, "
              f"MSE = {freq_val['mse']:.5f}")
        print(f"Test (seed 0): log PL/bit = {base_test['log_pl_per_bit']:.5f}, "
              f"MSE = {base_test['mse']:.5f}")

        print("\n#3. Маски: вкладені 16 / 32 пропуски, спільні для всіх seeds")
        val_gen, test_gen = (np.random.default_rng(s)
                             for s in np.random.SeedSequence(MASK_SEED).spawn(2))
        orders = {"validation": make_orders(len(X_val), val_gen),
                  "test": make_orders(len(X_test), test_gen)}
        for split, order in orders.items():
            m25, m50 = missing_mask(order, 0.25), missing_mask(order, 0.50)
            assert (m25.sum(1) == 16).all() and (m50.sum(1) == 32).all()
            assert not (m25 & ~m50).any()
            idx = data[split]
            with open(OUT / f"masks_{split}.csv", "w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(["row", "dataset_index", "label", "order_64",
                            "missing_r025", "missing_r050"])
                for row in range(len(order)):
                    w.writerow([row, int(idx[row]), int(y[idx[row]]),
                                " ".join(map(str, order[row])),
                                " ".join(map(str, np.sort(order[row, :16]))),
                                " ".join(map(str, np.sort(order[row, :32])))])
            np.savez_compressed(OUT / f"masks_{split}.npz", order=order,
                                dataset_index=idx, missing_r025=m25, missing_r050=m50)
        print("Перевірено: 16 і 32 пропуски на зображення, маска 25% вкладена у 50%")

        print("\n#4. Умовне семплювання: 500 переходів, перші 100 відкинуто, "
              "збережено 110, 120, ..., 500 (40 станів)")
        val_rows, curves, val_out = impute_split(models, SEEDS, "validation",
                                                 X_val, orders["validation"], freq)
        val_summary = summarize(val_rows)
        print("\nValidation, середнє +- SD за seeds 0, 1, 2:")
        for s in val_summary:
            print(f"  r={s['rate']:.2f} {METHODS[s['method']]:32s} "
                  f"Brier {s['brier_mean']:.4f} +- {s['brier_sd']:.4f}; "
                  f"помилки бітів {s['bit_error_mean']:.4f} +- {s['bit_error_sd']:.4f}")

        print("\nДіагностика ланцюга (seed 0, validation):")
        diagnostics = chain_diagnostics(models[FINAL_SEED], X_val,
                                        orders["validation"], freq)
        for key, d in diagnostics.items():
            print(f"  {key}: Brier основний {d['main']:.4f}, повторний {d['repeat']:.4f}, "
                  f"нульова ініціалізація {d['zero_init']:.4f}; "
                  f"середня |різниця| прогнозів {d['mean_abs_diff_repeat']:.4f} / "
                  f"{d['mean_abs_diff_zero_init']:.4f}")

        print("\n#5. Test: заздалегідь визначене порівняння, лише seed 0")
        test_rows, _, test_out = impute_split(models, (FINAL_SEED,), "test",
                                              X_test, orders["test"], freq)
        boot_gen = np.random.default_rng(BOOT_SEED)
        significance = {}
        for rate in RATES:
            o = test_out[(FINAL_SEED, rate)]
            diff = o["gibbs_m"]["per_image_brier"] - o["freq_m"]["per_image_brier"]
            significance[f"r={rate:.2f}"] = paired_bootstrap(diff, boot_gen)
            b = significance[f"r={rate:.2f}"]
            print(f"  r={rate:.2f}: Brier Гіббс - частотний = {b['mean_diff']:.4f} "
                  f"[95% CI {b['ci_low']:.4f}; {b['ci_high']:.4f}], p = {b['p_two_sided']:.4f}")

        print("\n#6. Рисунки і таблиці")
        plot_learning_curves(models, freq_val)
        plot_reconstructions(final, X_val)
        image_grid(final.W[:, :16].T, OUT / "weights.png",
                   "Ваги перших 16 прихованих вузлів (seed 0)", weights=True)
        image_grid(final.generate(), OUT / "generated.png",
                   "Зразки після 1000 переходів Гіббса (seed 0)", ncols=8)
        for rate in RATES:
            plot_examples(val_out[(FINAL_SEED, rate)], X_val, y_val, rate,
                          OUT / f"examples_r{int(rate * 100):02d}.png")
        plot_metric_bars(val_summary)
        freq_brier = {s["rate"]: s["brier_mean"] for s in val_summary
                      if s["method"] == "freq"}
        plot_running(curves, freq_brier)

        write_csv(OUT / "imputation_validation.csv", val_rows)
        write_csv(OUT / "imputation_validation_summary.csv", val_summary)
        write_csv(OUT / "imputation_test.csv", test_rows)
        running = [{"step": step, "n_states": k + 1,
                    **{f"seed{s}_r{int(r * 100):02d}": curves[(s, r)][k]
                       for s in SEEDS for r in RATES},
                    **{f"rb_seed{s}_r{int(r * 100):02d}": curves[(s, r, "rb")][k]
                       for s in SEEDS for r in RATES}}
                   for k, step in enumerate(SAVE_AT)]
        write_csv(OUT / "running_brier_validation.csv", running)

        results = {
            "variant": 10,
            "parameters": {
                "n_visible": 64, "n_hidden": 64, "k": 1, "learning_rate": 0.05,
                "batch_size": 64, "epochs": 60, "init_std": 0.01,
                "bias_init": "frequency", "threshold": 8, "seeds": list(SEEDS),
                "final_seed": FINAL_SEED, "rates": list(RATES),
                "gibbs_steps": N_STEPS, "burn_in": BURN_IN, "thin": THIN,
                "saved_steps": list(SAVE_AT), "mask_seed": MASK_SEED,
                "chain_seed": CHAIN_SEED, "bit_threshold": "p >= 0.5 -> 1",
            },
            "split": {k: len(data[k]) for k in ("train", "validation", "test")},
            "checks": checks,
            "base": {"runs": base_rows, "summary": base_summary,
                     "frequency_validation": freq_val, "frequency_test": freq_test,
                     "test_seed0": base_test},
            "imputation_validation_summary": val_summary,
            "imputation_test": test_rows,
            "chain_diagnostics_validation_seed0": diagnostics,
            "test_bootstrap_gibbs_minus_freq": significance,
            "total_seconds": time.perf_counter() - started,
            "versions": {
                "python": platform.python_version(), "numpy": np.__version__,
                "scipy": scipy.__version__, "scikit-learn": sklearn.__version__,
                "matplotlib": matplotlib.__version__,
                "threadpoolctl": threadpoolctl.__version__,
                "platform": platform.platform(),
            },
        }
        with open(OUT / "results.json", "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\nГотово за {time.perf_counter() - started:.1f} c. Результати: {OUT}")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "check":
        with threadpool_limits(limits=1):
            run_checks()
    else:
        main()
