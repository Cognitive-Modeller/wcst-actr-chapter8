"""
Visualization utilities for the Cognitive Digital Twin.

Provides publication-ready plots for:
  1. Parameter recovery scatter plots
  2. Posterior distribution plots (violin / ridge)
  3. Simulation-based calibration (SBC) rank histograms
  4. Windowed parameter trajectories (cognitive dynamics)
  5. Training loss curves
  6. Clinical phenotype radar charts

Usage
-----
    from visualize import plot_parameter_recovery, plot_posteriors
    plot_parameter_recovery(thetas_true, posterior_means, save="recovery.png")
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyBboxPatch
from typing import Dict, List, Optional, Tuple, Any

from simulator import PARAM_NAMES, PRIOR_BOUNDS


# ── Styling ──────────────────────────────────────────────────────────────

COLORS = {
    "blue": "#2c5aa0",
    "red": "#e74c3c",
    "green": "#27ae60",
    "orange": "#f39c12",
    "purple": "#8e44ad",
    "grey": "#6b7280",
}

PARAM_COLORS = {
    "utility_alpha": COLORS["red"],
    "utility_noise": COLORS["blue"],
    "rt_variability_sd": COLORS["orange"],
    "lapse_rate": COLORS["green"],
    "initial_utility": COLORS["purple"],
}

PARAM_LABELS = {
    "utility_alpha": r"$\alpha$ (learning rate)",
    "utility_noise": r"$\sigma$ (utility noise)",
    "rt_variability_sd": r"$\sigma_\theta$ (RT variability)",
    "lapse_rate": r"$\lambda$ (lapse rate)",
    "initial_utility": r"$U_0$ (initial utility)",
}


def _setup_style():
    """Set publication-quality matplotlib defaults."""
    plt.rcParams.update({
        "figure.dpi": 150,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.labelsize": 11,
        "axes.titlesize": 12,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "legend.fontsize": 10,
        "font.family": "sans-serif",
    })


# ── 1. Parameter Recovery ────────────────────────────────────────────────

def plot_parameter_recovery(
    thetas_true: np.ndarray,
    posterior_means: np.ndarray,
    posterior_stds: Optional[np.ndarray] = None,
    save: Optional[str] = None,
    show: bool = True,
):
    """
    Scatter plot of true vs. recovered parameters.

    Parameters
    ----------
    thetas_true : (N, param_dim) array
    posterior_means : (N, param_dim) array
    posterior_stds : optional (N, param_dim) array for error bars
    """
    _setup_style()
    n_params = thetas_true.shape[1]
    fig, axes = plt.subplots(1, n_params, figsize=(3.2 * n_params, 3.5))
    if n_params == 1:
        axes = [axes]

    fig.suptitle("Parameter Recovery", fontsize=14, fontweight="bold", y=1.02)

    for i, (name, ax) in enumerate(zip(PARAM_NAMES, axes)):
        true = thetas_true[:, i]
        est = posterior_means[:, i]
        color = PARAM_COLORS.get(name, COLORS["blue"])

        if posterior_stds is not None:
            ax.errorbar(true, est, yerr=posterior_stds[:, i],
                        fmt="o", ms=3, alpha=0.4, color=color, ecolor="#ccc",
                        elinewidth=0.5, capsize=0)
        else:
            ax.scatter(true, est, s=12, alpha=0.5, color=color, edgecolors="white",
                       linewidth=0.3)

        # Identity line
        lo, hi = PRIOR_BOUNDS[name]
        ax.plot([lo, hi], [lo, hi], "k--", linewidth=1, alpha=0.5)

        # R-squared
        ss_res = np.sum((true - est) ** 2)
        ss_tot = np.sum((true - true.mean()) ** 2)
        r2 = 1 - ss_res / (ss_tot + 1e-8)

        ax.set_title(f"{PARAM_LABELS.get(name, name)}\n$R^2$ = {r2:.3f}",
                      fontsize=10)
        ax.set_xlabel("True")
        ax.set_ylabel("Recovered")
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_aspect("equal")

    plt.tight_layout()
    if save:
        plt.savefig(save, dpi=200, bbox_inches="tight")
    if show:
        plt.show()
    plt.close()


# ── 2. Posterior Distributions ───────────────────────────────────────────

def plot_posteriors(
    posteriors: Dict[str, Any],
    theta_true: Optional[np.ndarray] = None,
    title: str = "Posterior Distributions",
    save: Optional[str] = None,
    show: bool = True,
):
    """
    Plot posterior distributions for each parameter.

    Parameters
    ----------
    posteriors : dict from CognitiveDigitalTwin.get_posteriors(return_raw=True)
    theta_true : optional true parameter vector for comparison
    """
    _setup_style()
    params = posteriors["parameters"]
    n = len(PARAM_NAMES)

    fig, axes = plt.subplots(1, n, figsize=(3.2 * n, 3.5))
    if n == 1:
        axes = [axes]

    fig.suptitle(title, fontsize=13, fontweight="bold", y=1.02)

    for i, (name, ax) in enumerate(zip(PARAM_NAMES, axes)):
        pdata = params[name]
        color = PARAM_COLORS.get(name, COLORS["blue"])

        if "samples" in pdata:
            samples = np.array(pdata["samples"])
            ax.hist(samples, bins=40, density=True, alpha=0.7,
                    color=color, edgecolor="white", linewidth=0.5)
        else:
            # Draw approximate Gaussian
            x = np.linspace(pdata["ci_5"], pdata["ci_95"], 200)
            from scipy.stats import norm
            pdf = norm.pdf(x, pdata["mean"], pdata["std"])
            ax.fill_between(x, pdf, alpha=0.4, color=color)
            ax.plot(x, pdf, color=color, linewidth=1.5)

        # Prior range
        lo, hi = PRIOR_BOUNDS[name]
        ax.axvspan(lo, hi, alpha=0.05, color="grey")

        # Posterior mean
        ax.axvline(pdata["mean"], color=color, linewidth=2, linestyle="-",
                    label=f"mean={pdata['mean']:.3f}")

        # 90% CI
        ax.axvline(pdata["ci_5"], color=color, linewidth=1, linestyle=":")
        ax.axvline(pdata["ci_95"], color=color, linewidth=1, linestyle=":")

        # True value
        if theta_true is not None:
            ax.axvline(theta_true[i], color="black", linewidth=2, linestyle="--",
                        label=f"true={theta_true[i]:.3f}")

        ax.set_title(PARAM_LABELS.get(name, name), fontsize=10)
        ax.set_xlabel(name)
        ax.set_ylabel("Density")
        ax.legend(fontsize=7, loc="upper right")

    plt.tight_layout()
    if save:
        plt.savefig(save, dpi=200, bbox_inches="tight")
    if show:
        plt.show()
    plt.close()


# ── 3. SBC Rank Histograms ──────────────────────────────────────────────

def plot_sbc_histograms(
    ranks: Dict[str, List[int]],
    n_posterior_samples: int = 500,
    save: Optional[str] = None,
    show: bool = True,
):
    """
    Plot SBC rank histograms — should be approximately uniform.

    Parameters
    ----------
    ranks : dict mapping param names to lists of rank values
    n_posterior_samples : int used to normalise x-axis
    """
    _setup_style()
    n = len(PARAM_NAMES)
    fig, axes = plt.subplots(1, n, figsize=(3 * n, 3))

    fig.suptitle("Simulation-Based Calibration (SBC)",
                 fontsize=13, fontweight="bold", y=1.04)

    n_bins = 20
    expected = len(ranks[PARAM_NAMES[0]]) / n_bins  # Expected count per bin

    for i, (name, ax) in enumerate(zip(PARAM_NAMES, axes)):
        color = PARAM_COLORS.get(name, COLORS["blue"])
        ax.hist(ranks[name], bins=n_bins, alpha=0.7, color=color,
                edgecolor="white", linewidth=0.5)

        # Expected uniform band (95% CI)
        from scipy.stats import binom
        lo_band = binom.ppf(0.025, len(ranks[name]), 1 / n_bins)
        hi_band = binom.ppf(0.975, len(ranks[name]), 1 / n_bins)
        ax.axhspan(lo_band, hi_band, alpha=0.15, color="grey")
        ax.axhline(expected, color="grey", linewidth=1, linestyle="--", alpha=0.7)

        ax.set_title(PARAM_LABELS.get(name, name), fontsize=9)
        ax.set_xlabel("Rank")
        ax.set_ylabel("Count")

    plt.tight_layout()
    if save:
        plt.savefig(save, dpi=200, bbox_inches="tight")
    if show:
        plt.show()
    plt.close()


# ── 4. Windowed Parameter Trajectories ──────────────────────────────────

def plot_parameter_trajectories(
    windows: List[Dict],
    theta_true: Optional[np.ndarray] = None,
    title: str = "Within-Session Cognitive Dynamics",
    save: Optional[str] = None,
    show: bool = True,
):
    """
    Plot parameter trajectories from windowed posterior analysis.

    Parameters
    ----------
    windows : list of dicts from CognitiveDigitalTwin.get_windowed_posteriors()
    theta_true : optional true static parameters for reference
    """
    _setup_style()
    n = len(PARAM_NAMES)
    fig, axes = plt.subplots(n, 1, figsize=(10, 2.5 * n), sharex=True)

    fig.suptitle(title, fontsize=14, fontweight="bold", y=1.01)

    trial_centers = [w["trial_center"] for w in windows]

    for i, (name, ax) in enumerate(zip(PARAM_NAMES, axes)):
        color = PARAM_COLORS.get(name, COLORS["blue"])

        means = [w["parameters"][name]["mean"] for w in windows]
        ci_lo = [w["parameters"][name]["ci_5"] for w in windows]
        ci_hi = [w["parameters"][name]["ci_95"] for w in windows]

        ax.plot(trial_centers, means, "o-", color=color, linewidth=2, markersize=4)
        ax.fill_between(trial_centers, ci_lo, ci_hi, alpha=0.2, color=color)

        if theta_true is not None:
            ax.axhline(theta_true[i], color="black", linewidth=1.5,
                        linestyle="--", alpha=0.6, label="True value")

        # Block boundaries
        for b in range(1, 4):
            ax.axvline(b * 48, color="#ccc", linewidth=0.8, linestyle=":")
            if b % 2 == 1:
                ax.axvspan(b * 48, (b + 1) * 48, alpha=0.04, color="red")

        ax.set_ylabel(PARAM_LABELS.get(name, name), fontsize=9)
        lo, hi = PRIOR_BOUNDS[name]
        margin = (hi - lo) * 0.1
        ax.set_ylim(lo - margin, hi + margin)

        if i == 0 and theta_true is not None:
            ax.legend(loc="upper right", fontsize=8)

    axes[-1].set_xlabel("Trial")
    axes[-1].set_xlim(0, 192)

    plt.tight_layout()
    if save:
        plt.savefig(save, dpi=200, bbox_inches="tight")
    if show:
        plt.show()
    plt.close()


# ── 5. Training Curves ──────────────────────────────────────────────────

def plot_training_curves(
    history: Dict[str, List[float]],
    save: Optional[str] = None,
    show: bool = True,
):
    """Plot training and validation loss curves."""
    _setup_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    fig.suptitle("Training Progress", fontsize=13, fontweight="bold")

    epochs = range(1, len(history["train_loss"]) + 1)

    # Loss curves
    ax1.plot(epochs, history["train_loss"], color=COLORS["blue"],
             linewidth=2, label="Train")
    ax1.plot(epochs, history["val_loss"], color=COLORS["red"],
             linewidth=2, label="Validation")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss (neg. log-prob)")
    ax1.set_title("Loss Curves")
    ax1.legend()
    ax1.grid(alpha=0.2)

    # Learning rate
    ax2.plot(epochs, history["lr"], color=COLORS["green"], linewidth=2)
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Learning Rate")
    ax2.set_title("Learning Rate Schedule")
    ax2.set_yscale("log")
    ax2.grid(alpha=0.2)

    plt.tight_layout()
    if save:
        plt.savefig(save, dpi=200, bbox_inches="tight")
    if show:
        plt.show()
    plt.close()


# ── 6. Clinical Phenotype Chart ──────────────────────────────────────────

def plot_clinical_profile(
    profile: Dict[str, Any],
    save: Optional[str] = None,
    show: bool = True,
):
    """
    Radar/bar chart of the clinical phenotype profile.

    Parameters
    ----------
    profile : dict from CognitiveDigitalTwin.get_clinical_profile()
    """
    _setup_style()
    dims = profile["dimensions"]
    names = list(dims.keys())
    n = len(names)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    fig.suptitle(f"Clinical Phenotype Profile ({profile['n_trials']} trials observed)",
                 fontsize=13, fontweight="bold")

    # ── Left: normalised position bar chart ──────────────────────────
    positions = [dims[name]["normalised_position"] for name in names]
    colors = [PARAM_COLORS.get(name, COLORS["blue"]) for name in names]
    labels = [PARAM_LABELS.get(name, name) for name in names]

    bars = ax1.barh(range(n), positions, color=colors, alpha=0.7,
                     edgecolor="white", height=0.6)

    # Add reference lines
    ax1.axvline(0.35, color="#ccc", linewidth=1, linestyle="--")
    ax1.axvline(0.65, color="#ccc", linewidth=1, linestyle="--")

    ax1.set_yticks(range(n))
    ax1.set_yticklabels(labels, fontsize=9)
    ax1.set_xlabel("Normalised position within prior range")
    ax1.set_xlim(0, 1)
    ax1.set_title("Parameter Positions")

    # Level annotations
    for i, name in enumerate(names):
        level = dims[name]["level"]
        certainty = dims[name]["certainty"]
        ax1.annotate(f"{level} ({certainty})", (positions[i], i),
                      textcoords="offset points", xytext=(5, 0),
                      fontsize=8, fontweight="bold",
                      color=colors[i])

    # ── Right: clinical interpretation table ─────────────────────────
    ax2.axis("off")
    table_data = []
    for name in names:
        d = dims[name]
        table_data.append([
            d["construct"],
            d["level"],
            f"{d['posterior_mean']:.3f}",
            d["certainty"],
        ])

    table = ax2.table(
        cellText=table_data,
        colLabels=["Construct", "Level", "Estimate", "Certainty"],
        loc="center",
        cellLoc="left",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1.0, 1.5)

    # Style header
    for j in range(4):
        table[0, j].set_facecolor(COLORS["blue"])
        table[0, j].set_text_props(color="white", fontweight="bold")

    ax2.set_title("Clinical Interpretation", pad=20)

    plt.tight_layout()
    if save:
        plt.savefig(save, dpi=200, bbox_inches="tight")
    if show:
        plt.show()
    plt.close()


# ── 7. Posterior Evolution Over Trials ───────────────────────────────────

def plot_posterior_evolution(
    posteriors_at_trials: List[Tuple[int, Dict]],
    theta_true: Optional[np.ndarray] = None,
    param_name: str = "utility_alpha",
    save: Optional[str] = None,
    show: bool = True,
):
    """
    Show how the posterior for one parameter sharpens as more data arrives.

    Parameters
    ----------
    posteriors_at_trials : list of (n_trials, posterior_dict) tuples
    param_name : which parameter to display
    """
    _setup_style()
    fig, ax = plt.subplots(figsize=(10, 5))
    color = PARAM_COLORS.get(param_name, COLORS["blue"])

    n_posteriors = len(posteriors_at_trials)
    alphas = np.linspace(0.15, 0.8, n_posteriors)

    for idx, (n_trials, post) in enumerate(posteriors_at_trials):
        pdata = post["parameters"][param_name]
        if "samples" in pdata:
            samples = np.array(pdata["samples"])
            lo, hi = PRIOR_BOUNDS[param_name]
            bins = np.linspace(lo, hi, 50)
            counts, edges = np.histogram(samples, bins=bins, density=True)
            centers = (edges[:-1] + edges[1:]) / 2
            ax.fill_between(centers, counts, alpha=alphas[idx] * 0.5,
                           color=color)
            ax.plot(centers, counts, color=color, alpha=alphas[idx],
                    linewidth=1.5, label=f"{n_trials} trials")
        else:
            from scipy.stats import norm
            lo, hi = PRIOR_BOUNDS[param_name]
            x = np.linspace(lo, hi, 200)
            pdf = norm.pdf(x, pdata["mean"], pdata["std"])
            ax.fill_between(x, pdf, alpha=alphas[idx] * 0.5, color=color)
            ax.plot(x, pdf, color=color, alpha=alphas[idx],
                    linewidth=1.5, label=f"{n_trials} trials")

    if theta_true is not None:
        param_idx = PARAM_NAMES.index(param_name)
        ax.axvline(theta_true[param_idx], color="black", linewidth=2,
                    linestyle="--", label="True value")

    ax.set_xlabel(PARAM_LABELS.get(param_name, param_name))
    ax.set_ylabel("Posterior density")
    ax.set_title(f"Posterior Evolution: {PARAM_LABELS.get(param_name, param_name)}")
    ax.legend(loc="upper right")

    plt.tight_layout()
    if save:
        plt.savefig(save, dpi=200, bbox_inches="tight")
    if show:
        plt.show()
    plt.close()


if __name__ == "__main__":
    print("Visualization module loaded. Use from other scripts:")
    print("  from visualize import plot_parameter_recovery, plot_posteriors")
    print("  from visualize import plot_sbc_histograms, plot_parameter_trajectories")
    print("  from visualize import plot_training_curves, plot_clinical_profile")
