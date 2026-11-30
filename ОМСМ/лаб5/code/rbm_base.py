# -*- coding: utf-8 -*-
"""Базова реалізація бінарної RBM для лабораторної роботи.

Потрібен Python 3.10 або новіший. Встановлення залежностей:
    python -m pip install numpy scipy scikit-learn matplotlib threadpoolctl

Запуск базової конфігурації (H=64, CD-1, 60 епох, seed=0):
    python rbm_base.py

Приклади для індивідуальних варіантів:
    python rbm_base.py --hidden 32 --seed 0 --out results_h32_s0
    python rbm_base.py --k 5 --seed 1 --out results_k5_s1
    python rbm_base.py --lr 0.01 --out results_lr001
    python rbm_base.py --batch-size 16 --out results_b16
    python rbm_base.py --init-std 0.05 --out results_init005
    python rbm_base.py --bias-init zeros --out results_bias_zero
    python rbm_base.py --epochs 120 --checkpoints 20 60 120 --out results_long

Перевірка формул на маленькій точно обчислюваній моделі:
    python rbm_base.py --check

Після остаточного вибору параметрів на validation повторіть команду обраної
конфігурації з УСІМА її параметрами, seed=0, новою --out та --evaluate-test.
Наприклад, якщо обрано саме базову конфігурацію:
    python rbm_base.py --seed 0 --evaluate-test --out results_final
Це повторне навчання; попередні ваги та параметри автоматично не завантажуються.

За замовчуванням test не оцінюється. Для різних конфігурацій та seeds
задавайте різні --out: повторний запуск у ту саму теку перезапише результати.
Скрипт виконує ОДИН запуск; кожен дослід потрібно повторити для seeds 0, 1, 2.
--generate додатково зберігає зразки зі скінченних ланцюгів Гіббса.
Усі опції: python rbm_base.py --help

Збережені результати:
    metrics.json           параметри, розбиття, версії та підсумкові метрики
    history.csv            криві навчання, включно з епохою 0
    model.npz              W, a, b, поріг і початкові індекси розбиття
    checkpoint_*.npz       копії параметрів у зазначених контрольних епохах
    learning_curves.png    MSE і log PL/bit на train та validation
    reconstructions.png    validation-входи та реконструкції
    weights.png            16 перших векторів ваг як зображення 8 x 8
    generated.png          лише за наявності --generate

Основні методи класу сумісні з поясненнями лабораторної:
initialize, hidden_prob, visible_prob, fit, free_energy, reconstruction,
reconstruction_mse, log_pseudolikelihood_per_bit, generate.
fit() кожного разу починає нове навчання; це не продовження попереднього.

Джерела:
Fischer, Igel (2012): https://christian-igel.github.io/paper/AItRBM-proof.pdf
Hinton (2010): https://www.cs.toronto.edu/~hinton/absps/guideTR.pdf
"""

from __future__ import annotations

import argparse
import csv
import json
import platform
import time
from dataclasses import dataclass
from itertools import product
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # Зберігаємо рисунки у файли без графічного вікна.
import matplotlib.pyplot as plt
import numpy as np
import scipy
import sklearn
import threadpoolctl
from scipy.special import expit, logsumexp
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits


def binary_matrix(values: np.ndarray, name: str = "X") -> np.ndarray:
    """Перевіряє двовимірний непорожній масив із нулів та одиниць."""
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 2 or 0 in values.shape:
        raise ValueError(f"{name} має бути непорожньою матрицею N x D.")
    if not np.all((values == 0.0) | (values == 1.0)):
        raise ValueError(f"{name} має містити тільки 0 та 1.")
    return values


@dataclass
class BernoulliRBM:
    """E(v,h) = -a^T v - b^T h - v^T W h; W має розмір D x H."""

    n_hidden: int = 64
    k: int = 1
    learning_rate: float = 0.05
    batch_size: int = 64
    epochs: int = 60
    seed: int = 0
    init_std: float = 0.01
    bias_init: str = "frequency"
    log_every: int = 5

    def __post_init__(self) -> None:
        for name in ("n_hidden", "k", "batch_size", "epochs", "log_every"):
            value = getattr(self, name)
            if not isinstance(value, (int, np.integer)) or value < 1:
                raise ValueError(f"{name} має бути цілим додатним числом.")
        if not np.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("learning_rate має бути скінченним і додатним.")
        if not np.isfinite(self.init_std) or self.init_std < 0:
            raise ValueError("init_std має бути скінченним та невід'ємним.")
        if self.bias_init not in ("frequency", "zeros"):
            raise ValueError("bias_init: оберіть frequency або zeros.")
        if not isinstance(self.seed, (int, np.integer)) or self.seed < 0:
            raise ValueError("seed має бути цілим невід'ємним числом.")

    def initialize(self, X: np.ndarray) -> None:
        X = binary_matrix(X)
        self.rng = np.random.default_rng(self.seed)
        self.W = self.rng.normal(0.0, self.init_std,
                                 (X.shape[1], self.n_hidden))
        self.b = np.zeros(self.n_hidden)
        if self.bias_init == "frequency":
            frequency = np.clip(X.mean(axis=0), 0.01, 0.99)
            self.a = np.log(frequency / (1.0 - frequency))
        else:
            self.a = np.zeros(X.shape[1])

    def hidden_prob(self, V: np.ndarray) -> np.ndarray:
        """p(h=1 | v). V має розмір N x D; результат — N x H."""
        return expit(V @ self.W + self.b)

    def visible_prob(self, H: np.ndarray) -> np.ndarray:
        """p(v=1 | h). H має розмір N x H; результат — N x D."""
        return expit(H @ self.W.T + self.a)

    def free_energy(self, V: np.ndarray) -> np.ndarray:
        """F(v), по одному значенню на об'єкт; logaddexp стабільний чисельно."""
        return -V @ self.a - np.logaddexp(
            0.0, V @ self.W + self.b
        ).sum(axis=1)

    def reconstruction(self, V: np.ndarray) -> np.ndarray:
        """Детермінована двопрохідна реконструкція у вигляді ймовірностей.

        Підставляємо приховані ймовірності замість випадкових станів.
        Загалом це не точне E[v_new | v]; MSE не є правдоподібністю.
        """
        return self.visible_prob(self.hidden_prob(V))

    def reconstruction_mse(self, V: np.ndarray) -> float:
        """Порівнює реконструкцію саме з V, переданим цьому методу."""
        return float(np.mean((V - self.reconstruction(V)) ** 2))

    def log_pseudolikelihood_per_bit(self, V: np.ndarray) -> float:
        """Середнє log p(v_i | v_-i) за УСІМА об'єктами та бітами.

        log p(v_i | v_-i) = log sigmoid(F(flip_i(v)) - F(v)).
        Більше значення, ближче до 0, краще. Це НЕ точна log p(v).
        Обчислюємо блоками для обмеження використання пам'яті.
        """
        V = binary_matrix(V, "V")
        total = 0.0
        for start in range(0, len(V), 128):
            x = V[start:start + 128]
            activation = x @ self.W + self.b
            delta = 1.0 - 2.0 * x  # Зміна біта при інверсії: 0 -> 1 або 1 -> 0.
            original = np.logaddexp(0.0, activation).sum(axis=1)
            flipped = np.logaddexp(
                0.0,
                activation[:, None, :] +
                delta[:, :, None] * self.W[None, :, :],
            ).sum(axis=2)
            difference = -delta * self.a + original[:, None] - flipped
            total += float((-np.logaddexp(0.0, -difference)).sum())
        return total / V.size

    def _record(self, epoch: int, X: np.ndarray,
                X_val: np.ndarray | None, verbose: bool) -> None:
        hidden = self.hidden_prob(X)
        row = {
            "epoch": epoch,
            "train_mse": self.reconstruction_mse(X),
            "train_log_pl_per_bit": self.log_pseudolikelihood_per_bit(X),
            "validation_mse": (
                self.reconstruction_mse(X_val) if X_val is not None else None
            ),
            "validation_log_pl_per_bit": (
                self.log_pseudolikelihood_per_bit(X_val)
                if X_val is not None else None
            ),
            "weight_norm": float(np.linalg.norm(self.W)),
            "mean_hidden_activation": float(hidden.mean()),
            "saturated_hidden_fraction": float(
                ((hidden < 0.05) | (hidden > 0.95)).mean()
            ),
            "training_seconds_without_metrics": self.training_seconds,
        }
        self.history.append(row)
        if verbose:
            message = f"Епоха {epoch:3d}: train MSE={row['train_mse']:.5f}"
            if X_val is not None:
                message += (
                    f"; val MSE={row['validation_mse']:.5f}"
                    f"; val log PL/bit={row['validation_log_pl_per_bit']:.5f}"
                )
            print(message, flush=True)

    def _cd_step(self, v0: np.ndarray) -> None:
        """Одне оновлення CD-k за мінібатчем v0."""
        # Позитивна фаза: статистики за навчальним мінібатчем.
        ph0 = self.hidden_prob(v0)

        # Негативна фаза CD-k: ланцюг починається з цього мінібатча.
        vk, phk = v0, ph0
        for _ in range(self.k):
            hk = (self.rng.random(phk.shape) < phk).astype(float)
            pvk = self.visible_prob(hk)
            vk = (self.rng.random(pvk.shape) < pvk).astype(float)
            phk = self.hidden_prob(vk)

        # Статистики ph0 і phk обчислено ДО оновлення параметрів.
        # Нормуємо на фактичний розмір батча, включно з останнім.
        scale = self.learning_rate / len(v0)
        self.W += scale * (v0.T @ ph0 - vk.T @ phk)
        self.a += self.learning_rate * (v0 - vk).mean(axis=0)
        self.b += self.learning_rate * (ph0 - phk).mean(axis=0)

    def fit(self, X: np.ndarray, X_val: np.ndarray | None = None,
            checkpoint_epochs: tuple[int, ...] = (),
            verbose: bool = True) -> BernoulliRBM:
        """Навчання CD-k. Кожен виклик заново ініціалізує параметри."""
        X = binary_matrix(X)
        if X_val is not None:
            X_val = binary_matrix(X_val, "X_val")
            if X_val.shape[1] != X.shape[1]:
                raise ValueError("X та X_val повинні мати однакову кількість ознак.")
        wanted = set(checkpoint_epochs)
        if any(not isinstance(e, (int, np.integer)) or
               e < 0 or e > self.epochs for e in wanted):
            raise ValueError("Контрольні епохи мають бути цілими від 0 до epochs.")
        self.initialize(X)
        self.history = []
        self.checkpoints = {}
        self.training_seconds = 0.0
        self._record(0, X, X_val, verbose)

        def save_checkpoint(epoch: int) -> None:
            if epoch in wanted:
                self.checkpoints[epoch] = {
                    "W": self.W.copy(),
                    "a": self.a.copy(),
                    "b": self.b.copy(),
                }

        save_checkpoint(0)
        for epoch in range(1, self.epochs + 1):
            started = time.perf_counter()
            indices = self.rng.permutation(len(X))
            for start in range(0, len(X), self.batch_size):
                v0 = X[indices[start:start + self.batch_size]]
                self._cd_step(v0)

            self.training_seconds += time.perf_counter() - started
            save_checkpoint(epoch)
            if epoch == 1 or epoch % self.log_every == 0 or epoch == self.epochs:
                if not all(np.isfinite(p).all() for p in (self.W, self.a, self.b)):
                    raise FloatingPointError("Параметри стали нескінченними або NaN.")
                self._record(epoch, X, X_val, verbose)
        return self

    def generate(self, n: int = 24, steps: int = 1000,
                 seed: int = 2026) -> np.ndarray:
        """Скінченні ланцюги Гіббса; збіжність цим методом не перевіряється."""
        if n < 1 or steps < 1:
            raise ValueError("n та steps мають бути додатними.")
        rng = np.random.default_rng(seed)  # Не змінює RNG навчання.
        V = rng.integers(0, 2, (n, len(self.a))).astype(float)
        for _ in range(steps):
            ph = self.hidden_prob(V)
            H = (rng.random(ph.shape) < ph).astype(float)
            pv = self.visible_prob(H)
            V = (rng.random(pv.shape) < pv).astype(float)
        return V


def prepare_data(threshold: int = 8) -> dict:
    """Розбиття за індексами: 1078 train / 359 validation / 360 test."""
    if threshold not in range(1, 17):
        raise ValueError("Поріг бінаризації має бути цілим від 1 до 16.")
    dataset = load_digits()
    X = (dataset.data >= threshold).astype(np.float64)
    y = dataset.target
    train, holdout = train_test_split(
        np.arange(len(X)), test_size=0.4,
        stratify=y, random_state=42,
    )
    validation, test = train_test_split(
        holdout, test_size=0.5, stratify=y[holdout], random_state=42,
    )
    return {
        "X": X, "y": y, "train": train,
        "validation": validation, "test": test,
    }


def check_implementation() -> dict:
    """Перевіряє умовні розподіли, F(v) і log PL повним перебором 16 пар."""
    states = np.array(list(product((0.0, 1.0), repeat=2)))
    model = BernoulliRBM(n_hidden=2)
    model.W = np.array([[0.8, -0.4], [0.3, 0.9]])
    model.a = np.array([-0.2, 0.1])
    model.b = np.array([0.1, -0.3])
    log_weight = (
        (states @ model.a)[:, None]
        + (states @ model.b)[None, :]
        + states @ model.W @ states.T
    )
    joint = np.exp(log_weight - logsumexp(log_weight))
    pv = joint.sum(axis=1)
    ph = joint.sum(axis=0)
    from_free_energy = np.exp(
        -model.free_energy(states) - logsumexp(-model.free_energy(states))
    )
    bit_logs = [
        np.log(pv[row] / (pv[row] + pv[row ^ (1 << (1 - bit))]))
        for row in range(4) for bit in range(2)
    ]
    errors = {
        "normalization": abs(float(joint.sum()) - 1.0),
        "free_energy": float(np.max(np.abs(pv - from_free_energy))),
        "hidden_conditionals": float(np.max(np.abs(
            (joint / pv[:, None]) @ states - model.hidden_prob(states)
        ))),
        "visible_conditionals": float(np.max(np.abs(
            (joint / ph[None, :]).T @ states - model.visible_prob(states)
        ))),
        "log_pseudolikelihood": abs(
            float(np.mean(bit_logs))
            - model.log_pseudolikelihood_per_bit(states)
        ),
    }
    if not all(error < 1e-10 for error in errors.values()):
        raise AssertionError(errors)
    return errors


def image_grid(images: np.ndarray, path: Path, title: str,
               ncols: int = 4, weights: bool = False) -> None:
    nrows = (len(images) + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols,
                             figsize=(ncols * 1.25, nrows * 1.25))
    limit = max(float(np.abs(images).max()), 1e-12) if weights else 1.0
    for index, ax in enumerate(np.asarray(axes).ravel()):
        if index < len(images):
            ax.imshow(images[index].reshape(8, 8),
                      cmap="coolwarm" if weights else "gray_r",
                      vmin=-limit if weights else 0.0, vmax=limit)
        ax.axis("off")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_plots(model: BernoulliRBM, X_val: np.ndarray, output: Path) -> None:
    epochs = [row["epoch"] for row in model.history]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, metric, title in zip(axes, ("mse", "log_pl_per_bit"),
                                 ("MSE реконструкції", "log PL/bit")):
        for split, label in (("train", "Train"), ("validation", "Validation")):
            ax.plot(epochs, [r[f"{split}_{metric}"] for r in model.history],
                    marker=".", label=label)
        ax.set(xlabel="Епоха", ylabel=title)
        ax.grid(alpha=0.25)
        ax.legend()
    fig.tight_layout()
    fig.savefig(output / "learning_curves.png", dpi=150)
    plt.close(fig)

    n = min(12, len(X_val))
    reconstruction = model.reconstruction(X_val[:n])
    fig, axes = plt.subplots(2, n, figsize=(12, 2.7), squeeze=False)
    for index in range(n):
        for row, values in enumerate((X_val[index], reconstruction[index])):
            axes[row, index].imshow(values.reshape(8, 8), cmap="gray_r",
                                    vmin=0.0, vmax=1.0)
            axes[row, index].axis("off")
    fig.suptitle("Зверху — validation-вхід; знизу — реконструкція")
    fig.tight_layout()
    fig.savefig(output / "reconstructions.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    image_grid(model.W[:, :min(16, model.n_hidden)].T,
               output / "weights.png", "Ваги прихованих вузлів", weights=True)


def parser_for_cli() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Базова бінарна RBM на digits. Один запуск CD-k.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--hidden", type=int, default=64, help="Приховані вузли")
    parser.add_argument("--k", type=int, default=1, help="Переходи CD-k")
    parser.add_argument("--lr", type=float, default=0.05, help="Швидкість навчання")
    parser.add_argument("--batch-size", type=int, default=64, help="Мінібатч")
    parser.add_argument("--epochs", type=int, default=60, help="Кількість епох")
    parser.add_argument("--seed", type=int, default=0, help="Seed навчання")
    parser.add_argument("--threshold", type=int, default=8, help="Поріг 1..16")
    parser.add_argument("--init-std", type=float, default=0.01,
                        help="Стандартне відхилення початкових ваг")
    parser.add_argument("--bias-init", choices=("frequency", "zeros"),
                        default="frequency", help="Видимі зміщення")
    parser.add_argument("--checkpoints", type=int, nargs="*", default=[],
                        help="Епохи для збереження копій параметрів")
    parser.add_argument("--out", type=Path, default=Path("rbm_results"),
                        help="Тека результатів")
    parser.add_argument("--evaluate-test", action="store_true",
                        help="Додати фінальну оцінку на test")
    parser.add_argument("--generate", action="store_true",
                        help="Зберегти 24 зразки після 1000 переходів Гіббса")
    parser.add_argument("--no-plots", action="store_true",
                        help="Пропустити звичайні три рисунки")
    parser.add_argument("--check", action="store_true",
                        help="Виконати тільки перевірку маленької моделі")
    return parser


def main() -> None:
    parser = parser_for_cli()
    args = parser.parse_args()
    # Один потік BLAS достатній для цих малих матриць та стабільніший за часом.
    with threadpool_limits(limits=1):
        if args.check:
            print(json.dumps(check_implementation(), ensure_ascii=False, indent=2))
            print("Перевірку пройдено.")
            return
        try:
            model = BernoulliRBM(
                n_hidden=args.hidden, k=args.k, learning_rate=args.lr,
                batch_size=args.batch_size, epochs=args.epochs, seed=args.seed,
                init_std=args.init_std, bias_init=args.bias_init,
            )
            data = prepare_data(args.threshold)
            X_train = data["X"][data["train"]]
            X_val = data["X"][data["validation"]]
            model.fit(X_train, X_val, checkpoint_epochs=tuple(args.checkpoints))
        except ValueError as error:
            parser.error(str(error))

        output = args.out
        output.mkdir(parents=True, exist_ok=True)
        final = model.history[-1]
        report = {
            "parameters": {
                "n_visible": X_train.shape[1], "n_hidden": model.n_hidden,
                "k": model.k, "learning_rate": model.learning_rate,
                "batch_size": model.batch_size, "epochs": model.epochs,
                "seed": model.seed, "threshold": args.threshold,
                "init_std": model.init_std, "bias_init": model.bias_init,
                "checkpoint_epochs": args.checkpoints,
            },
            "split": {"random_state": 42, **{
                name: len(data[name]) for name in ("train", "validation", "test")
            }},
            "train": {"mse": final["train_mse"],
                      "log_pl_per_bit": final["train_log_pl_per_bit"]},
            "validation": {"mse": final["validation_mse"],
                           "log_pl_per_bit": final["validation_log_pl_per_bit"]},
            "test": None,
            "training_seconds_without_metrics": model.training_seconds,
            "versions": {
                "python": platform.python_version(), "numpy": np.__version__,
                "scipy": scipy.__version__, "scikit-learn": sklearn.__version__,
                "matplotlib": matplotlib.__version__,
                "threadpoolctl": threadpoolctl.__version__,
            },
        }
        if args.evaluate_test:
            X_test = data["X"][data["test"]]
            report["test"] = {
                "mse": model.reconstruction_mse(X_test),
                "log_pl_per_bit": model.log_pseudolikelihood_per_bit(X_test),
            }
        with (output / "history.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(model.history[0]))
            writer.writeheader()
            writer.writerows(model.history)
        np.savez_compressed(
            output / "model.npz", W=model.W, a=model.a, b=model.b,
            threshold=args.threshold, train_indices=data["train"],
            validation_indices=data["validation"], test_indices=data["test"],
        )
        for epoch, parameters in model.checkpoints.items():
            np.savez_compressed(output / f"checkpoint_{epoch:03d}.npz",
                                **parameters)
        if not args.no_plots:
            save_plots(model, X_val, output)
        if args.generate:
            image_grid(model.generate(), output / "generated.png",
                       "Зразки після 1000 переходів Гіббса", ncols=8)
        (output / "metrics.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False),
            encoding="utf-8",
        )
        print("\nПідсумкові validation-метрики:")
        print(json.dumps(report["validation"], ensure_ascii=False, indent=2))
        if args.evaluate_test:
            print("Підсумкові test-метрики:")
            print(json.dumps(report["test"], ensure_ascii=False, indent=2))
        else:
            print("Test не оцінювався. Використайте --evaluate-test після вибору моделі.")
        print(f"Результати: {output.resolve()}")


if __name__ == "__main__":
    main()
