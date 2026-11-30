"""Train and export all four Person 4 predictor variants for one model."""

import argparse
from importlib import import_module
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .data import load_split
from .model import BUDGETS, HIDDEN_DIM, MAX_DRAFT, VARIANTS, sigmoid

WIDTH = 32
BINS = 10


def batches(size, batch_size, rng=None):
    rows = np.arange(size) if rng is None else rng.permutation(size)
    for start in range(0, size, batch_size):
        yield rows[start:start + batch_size]


class MLP:
    def __init__(self, variant, rng):
        inputs = HIDDEN_DIM + (2 if variant == "no_coverage" else 3)
        outputs = 1 if variant == "single_alpha" else MAX_DRAFT
        self.weights = [
            rng.standard_normal((inputs, WIDTH), dtype=np.float32) * np.float32(np.sqrt(2 / inputs)),
            np.zeros(WIDTH, dtype=np.float32),
            rng.standard_normal((WIDTH, outputs), dtype=np.float32) * np.float32(np.sqrt(1 / WIDTH)),
            np.zeros(outputs, dtype=np.float32),
        ]
        self.first = [np.zeros_like(w) for w in self.weights]
        self.second = [np.zeros_like(w) for w in self.weights]
        self.step = 0

    def forward(self, x):
        w1, b1, w2, b2 = self.weights
        hidden = np.maximum(x @ w1 + b1, 0)
        return hidden, hidden @ w2 + b2

    def update(self, x, targets, rate):
        hidden, logits = self.forward(x)
        mask = targets >= 0
        gradient = np.where(mask, sigmoid(logits) - targets, 0) / np.float32(mask.sum())
        if logits.shape[1] == 1:
            gradient = gradient.sum(axis=1, keepdims=True)
        back = (gradient @ self.weights[2].T) * (hidden > 0)
        gradients = (x.T @ back, back.sum(axis=0), hidden.T @ gradient, gradient.sum(axis=0))
        self.step += 1
        for weight, first, second, grad in zip(self.weights, self.first, self.second, gradients):
            first *= 0.9
            first += 0.1 * grad
            second *= 0.999
            second += 0.001 * grad**2
            weight -= rate * (first / (1 - 0.9**self.step)) / (
                np.sqrt(second / (1 - 0.999**self.step)) + 1e-8
            )

    def save(self, path, variant):
        np.savez_compressed(path, version=1, variant=variant,
                            **dict(zip(("w1", "b1", "w2", "b2"), self.weights)))


def evaluate(model, examples, variant, batch_size):
    loss = 0.0
    stats = np.zeros((len(BUDGETS), BINS, 3), dtype=np.float64)
    for rows in batches(len(examples.targets), batch_size):
        x, targets = examples.batch(rows, variant)
        _, logits = model.forward(x)
        mask = targets >= 0
        checked_logits = np.broadcast_to(logits, targets.shape)[mask]
        observed = targets[mask]
        loss += np.logaddexp(0, np.where(observed, -checked_logits, checked_logits)).sum(dtype=np.float64)
        probability = sigmoid(checked_logits)
        budget_index = np.abs(examples.budget[rows, None] - BUDGETS).argmin(axis=1)
        budget_index = np.broadcast_to(budget_index[:, None], targets.shape)[mask]
        bucket = np.minimum((probability * BINS).astype(int), BINS - 1)
        np.add.at(stats, (budget_index, bucket), np.stack(
            (np.ones_like(probability), probability, observed), axis=1
        ))
    return float(loss / stats[:, :, 0].sum()), stats


def calibration_plot(metrics, path):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(BUDGETS), figsize=(11, 4), sharex=True, sharey=True)
    for i, (ax, budget) in enumerate(zip(axes, BUDGETS)):
        for variant, (_, stats) in metrics.items():
            observed = stats[i, stats[i, :, 0] > 0]
            count, predicted_sum, accepted_sum = observed.T
            ax.plot(predicted_sum / count, accepted_sum / count, "o-", label=variant)
        ax.plot([0, 1], [0, 1], "--", color="0.5")
        ax.set(title=f"KV budget {budget:.0%}", xlabel="Mean predicted acceptance", xlim=(0, 1), ylim=(0, 1))
    axes[0].set_ylabel("Observed acceptance")
    axes[-1].legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def train_variant(args, train, dev, variant, scorer, staging):
    rng = np.random.default_rng(args.seed)
    model = MLP(variant, rng)
    best = None
    candidate = staging / f"{variant}.npz"
    for epoch in range(1, args.epochs + 1):
        for rows in batches(len(train.targets), args.batch_size, rng):
            model.update(*train.batch(rows, variant), args.rate)
        bce, stats = evaluate(model, dev, variant, args.batch_size)
        if scorer:
            model.save(candidate, variant)
        throughput = float(scorer(candidate)) if scorer else None
        score = throughput if scorer else -bce
        if not np.isfinite(score) or not np.isfinite(bce):
            raise ValueError(f"Invalid checkpoint metrics for {variant}, epoch {epoch}")
        if best is None or score > best[0]:
            best = score, epoch, bce, throughput, stats
            model.save(staging / f"best_{variant}.npz", variant)
        print(f"{variant} epoch {epoch}: dev BCE {bce:.5f}, throughput {throughput}", flush=True)
    _, epoch, bce, throughput, stats = best
    candidate.unlink(missing_ok=True)
    (staging / f"best_{variant}.npz").rename(candidate)
    return dict(epoch=epoch, dev_bce=bce, simulated_dev_tokens_per_second=throughput), stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--processed", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--rate", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=5940)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--dev-scorer", metavar="MODULE:FUNCTION")
    selection.add_argument("--smoke", action="store_true", help="Select by dev BCE for integration testing")
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.rate) <= 0:
        parser.error("epochs, batch size and learning rate must be positive")
    scorer = None
    if args.dev_scorer:
        module, function = args.dev_scorer.split(":", 1)
        scorer = getattr(import_module(module), function)
    train = load_split(args.results, args.processed, args.model, "train", require_grid=not args.smoke)
    dev = load_split(args.results, args.processed, args.model, "dev", require_grid=not args.smoke)
    args.out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out) as directory:
        staging = Path(directory)
        metrics = {variant: train_variant(args, train, dev, variant, scorer, staging)
                   for variant in VARIANTS}
        calibration_plot(metrics, staging / "calibration.png")
        summary = dict(model=args.model, selection="dev_bce" if args.smoke else "simulated_dev_throughput",
                       train_cycles=len(train.targets), dev_cycles=len(dev.targets),
                       variants={variant: report for variant, (report, _) in metrics.items()})
        (staging / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n")
        for artifact in staging.iterdir():
            artifact.replace(args.out / artifact.name)


if __name__ == "__main__":
    main()
