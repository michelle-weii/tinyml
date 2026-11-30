"""Person 5's figures. Each writes a PDF and a CSV of the plotted numbers.

  fig_heatmap_<model>.pdf             measured speedup over vanilla for all 9 fixed (k, b), per workload
  fig_main_<model>.pdf                speedup per policy and workload (simulated, measured fixed configs overlaid)
  fig_fraction_of_oracle_<model>.pdf  share of the oracle's gain over the default each policy captures
  fig_ablations_<model>.pdf           CoverSpec vs each ablation (simulated)
  fig_predicted_vs_measured.pdf       simulated vs measured tok/s for the fixed configs (simulator check)
"""

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analysis.common import B_GRID, K_GRID, cfg_policy

plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 150})

MAIN_POLICIES = [  # (policy, source, label)
    ("fixed_k8_b5", "simulated", "SparseSpec default"),
    ("best_fixed", "simulated", "Best fixed"),
    ("online_alpha", "simulated", "Online α"),
    ("coverspec", "simulated", "CoverSpec"),
    ("oracle", "simulated", "Oracle"),
]
ABLATIONS = [
    ("coverspec", "CoverSpec (full)"), ("ablate_draft_only", "Draft-only"),
    ("ablate_sparsity_only", "Sparsity-only"), ("ablate_no_k0", "No k = 0"),
    ("ablate_no_coverage", "No coverage"), ("ablate_single_alpha", "Single α"),
    ("ablate_prompt_only", "Prompt-only"), ("online_alpha", "Online α"),
]
COLORS = ["#4C78A8", "#F58518", "#54A24B", "#E45756", "#72B7B2", "#B279A2", "#FF9DA6", "#9D755D"]


class FigureMaker:
    def __init__(self, summary: pd.DataFrame, out_dir: str):
        self.summary = summary
        self.out = out_dir
        os.makedirs(out_dir, exist_ok=True)
        self.notes = []

    def all(self):
        for model in sorted(self.summary["model"].unique()):
            rows = self.summary[self.summary["model"] == model]
            self.heatmap(model, rows)
            self.grouped_bars(model, rows, MAIN_POLICIES, "main", "Speedup over vanilla", "speedup")
            self.grouped_bars(model, rows, MAIN_POLICIES[1:],
                              "fraction_of_oracle", "Fraction of oracle gain", "fraction_of_oracle")
            self.grouped_bars(model, rows, [(p, "simulated", l) for p, l in ABLATIONS],
                              "ablations", "Speedup over vanilla (simulated)", "speedup")
        self.predicted_vs_measured()
        return self.notes

    def _save(self, fig, name, table: pd.DataFrame):
        fig.tight_layout()
        fig.savefig(os.path.join(self.out, f"{name}.pdf"))
        fig.savefig(os.path.join(self.out, f"{name}.png"), dpi=130)  # shown in the README
        plt.close(fig)
        table.to_csv(os.path.join(self.out, f"{name}.csv"), index=False)
        self.notes.append(f"wrote {name}")

    def heatmap(self, model, rows):
        measured = rows[(rows["source"] == "measured") & rows["speedup"].notna()] if "speedup" in rows else rows.iloc[:0]
        source = "measured"
        if measured.empty:  # no measured vanilla in this split: fall back to the simulator
            measured, source = rows[(rows["source"] == "simulated")], "simulated"
        workloads = sorted(measured["workload"].unique())
        if not workloads:
            return
        fig, axes = plt.subplots(1, len(workloads), figsize=(3.0 * len(workloads), 2.8), squeeze=False)
        table = []
        for ax, workload in zip(axes[0], workloads):
            grid = np.full((len(K_GRID), len(B_GRID)), np.nan)
            for i, k in enumerate(K_GRID):
                for j, b in enumerate(B_GRID):
                    hit = measured[(measured["workload"] == workload) & (measured["policy"] == cfg_policy(k, b))]
                    if len(hit):
                        grid[i, j] = hit["speedup"].iloc[0]
                        table.append(dict(workload=workload, k=k, b=b, speedup=grid[i, j], source=source))
            image = ax.imshow(grid, cmap="viridis", origin="lower")
            for i in range(len(K_GRID)):
                for j in range(len(B_GRID)):
                    if not np.isnan(grid[i, j]):
                        marker = "*" if (K_GRID[i], B_GRID[j]) == (8, 0.05) else ""
                        bright = grid[i, j] > np.nanmin(grid) + 0.6 * (np.nanmax(grid) - np.nanmin(grid))
                        ax.text(j, i, f"{grid[i, j]:.2f}{marker}", ha="center", va="center", fontsize=8,
                                color="black" if bright else "white")
            ax.set_xticks(range(len(B_GRID)), [f"{int(b * 100)}%" for b in B_GRID])
            ax.set_yticks(range(len(K_GRID)), K_GRID)
            ax.set_xlabel("budget b")
            ax.set_ylabel("draft length k")
            ax.set_title(workload)
            fig.colorbar(image, ax=ax, shrink=0.8)
        fig.suptitle(f"{model}: speedup over vanilla ({source}; * = SparseSpec default)", fontsize=9)
        self._save(fig, f"fig_heatmap_{model}", pd.DataFrame(table))

    def grouped_bars(self, model, rows, policies, name, ylabel, column):
        if column not in rows:
            return
        workloads = sorted(rows["workload"].unique())
        present = [(p, s, l) for p, s, l in policies
                   if ((rows["policy"] == p) & (rows["source"] == s) & rows[column].notna()).any()]
        if not present:
            return
        width = 0.8 / len(present)
        fig, ax = plt.subplots(figsize=(2.6 + 1.3 * len(workloads) + 0.2 * len(present), 3.0))
        table = []
        for i, (policy, source, label) in enumerate(present):
            values, low, high = [], [], []
            for workload in workloads:
                hit = rows[(rows["workload"] == workload) & (rows["policy"] == policy) & (rows["source"] == source)]
                value = hit[column].iloc[0] if len(hit) else np.nan
                values.append(value)
                has_ci = column == "speedup" and len(hit) and "speedup_lo" in hit
                low.append(value - hit["speedup_lo"].iloc[0] if has_ci else 0)
                high.append(hit["speedup_hi"].iloc[0] - value if has_ci else 0)
                table.append(dict(workload=workload, policy=policy, source=source, value=value))
            positions = np.arange(len(workloads)) + i * width
            ax.bar(positions, values, width, yerr=[low, high], capsize=2, color=COLORS[i % len(COLORS)],
                   edgecolor="white", label=label)
            if name == "main":
                # Fixed configs were also run for real: overlay the measured value to show agreement.
                measured = [rows[(rows["workload"] == w) & (rows["policy"] == policy) & (rows["source"] == "measured")]
                            for w in workloads]
                points = [(x, m[column].iloc[0]) for x, m in zip(positions, measured) if len(m) and column in m]
                if points:
                    ax.scatter(*zip(*points), marker="D", s=14, color="black", zorder=3,
                               label="measured" if policy == "fixed_k8_b5" else None)
                    table += [dict(workload=w, policy=policy, source="measured", value=m[column].iloc[0])
                              for w, m in zip(workloads, measured) if len(m)]
        ax.axhline(1.0 if column == "speedup" else 0.0, color="grey", lw=0.8, ls="--")
        ax.set_xticks(np.arange(len(workloads)) + width * (len(present) - 1) / 2, workloads)
        ax.set_ylabel(ylabel)
        ax.legend(frameon=False, fontsize=7, loc="upper left", bbox_to_anchor=(1.0, 1.0))
        ax.set_title(f"{model}" + ("  (bars simulated, ◆ measured)" if name == "main" else ""), fontsize=9)
        self._save(fig, f"fig_{name}_{model}", pd.DataFrame(table))

    def predicted_vs_measured(self):
        sim = self.summary[self.summary["source"] == "replayed"]
        meas = self.summary[self.summary["source"] == "measured"]
        both = sim.merge(meas, on=["model", "workload", "policy"], suffixes=("_sim", "_meas"))
        both = both[both["policy"] != "best_fixed"]
        if both.empty:
            return
        both["error_pct"] = 100 * (both["tokens_per_s_sim"] / both["tokens_per_s_meas"] - 1)
        fig, ax = plt.subplots(figsize=(3.4, 3.2))
        for i, (model, group) in enumerate(both.groupby("model")):
            ax.scatter(group["tokens_per_s_meas"], group["tokens_per_s_sim"], s=14, color=COLORS[i], label=model)
        limits = [both[["tokens_per_s_sim", "tokens_per_s_meas"]].min().min() * 0.9,
                  both[["tokens_per_s_sim", "tokens_per_s_meas"]].max().max() * 1.1]
        ax.plot(limits, limits, "--", color="grey", lw=0.8)
        ax.set(xlim=limits, ylim=limits, xlabel="measured tok/s", ylabel="simulated tok/s")
        ax.set_title(f"Simulator check: mean |error| {both['error_pct'].abs().mean():.1f}%", fontsize=9)
        ax.legend(frameon=False, fontsize=7)
        self._save(fig, "fig_predicted_vs_measured",
                   both[["model", "workload", "policy", "tokens_per_s_meas", "tokens_per_s_sim", "error_pct"]])
