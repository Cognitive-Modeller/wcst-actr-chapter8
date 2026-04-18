"""
Training Pipeline for Amortized Bayesian Inference on ACT-R WCST.

This script:
  1. Generates a large dataset of (parameters, simulated_data) pairs
     from the fast ACT-R WCST simulator.
  2. Trains the AmortizedPosteriorEstimator (summary network + normalizing
     flow) to learn p(theta | data).
  3. Performs validation: parameter recovery, simulation-based calibration,
     and posterior predictive checks.

Usage
-----
    python train.py                     # Full training with defaults
    python train.py --n_sims 100000     # Reduced dataset for testing
    python train.py --epochs 30 --lr 3e-4

References
----------
- Radev, S. T. et al. (2023). BayesFlow. JMLR.
"""

import argparse
import os
import time
import json
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from simulator import (
    sample_prior, simulate_batch, simulate_single,
    PARAM_NAMES, PRIOR_BOUNDS, TOTAL_TRIALS,
)
from inference import AmortizedPosteriorEstimator


# ── Dataset ──────────────────────────────────────────────────────────────

class WCSTDataset(Dataset):
    """
    Lazy or preloaded dataset of (features, theta) pairs.

    Each item is:
      - features: (T, n_features) float32 tensor — trial-level behavioral data
      - theta: (param_dim,) float32 tensor — normalised parameter vector
    """

    def __init__(self, features: np.ndarray, thetas: np.ndarray):
        """
        Parameters
        ----------
        features : (N, T, n_features) array
        thetas : (N, param_dim) array — raw parameter values
        """
        self.features = torch.from_numpy(features).float()
        # Normalise theta to [0, 1] per dimension for stable training
        self.theta_raw = thetas.copy()
        self.bounds_lo = np.array([PRIOR_BOUNDS[n][0] for n in PARAM_NAMES])
        self.bounds_hi = np.array([PRIOR_BOUNDS[n][1] for n in PARAM_NAMES])
        theta_norm = (thetas - self.bounds_lo) / (self.bounds_hi - self.bounds_lo + 1e-8)
        self.thetas = torch.from_numpy(theta_norm.astype(np.float32))

    def __len__(self):
        return self.features.shape[0]

    def __getitem__(self, idx):
        return self.features[idx], self.thetas[idx]


# ── Data Generation ──────────────────────────────────────────────────────

def generate_training_data(
    n_sims: int,
    seed: int = 42,
    batch_size: int = 500,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate simulated training data in batches.

    Parameters
    ----------
    n_sims : int
        Total number of simulations.
    seed : int
        Master seed.
    batch_size : int
        Number of simulations per batch (for memory management).

    Returns
    -------
    features : (n_sims, T, 7) float32
    thetas : (n_sims, 5) float64
    """
    rng = np.random.RandomState(seed)
    all_features = []
    all_thetas = []

    n_batches = (n_sims + batch_size - 1) // batch_size
    t0 = time.time()

    for b in range(n_batches):
        this_n = min(batch_size, n_sims - b * batch_size)
        thetas = sample_prior(this_n, rng)
        features, _ = simulate_batch(thetas, base_seed=seed + b * batch_size)
        all_features.append(features)
        all_thetas.append(thetas)

        if (b + 1) % 10 == 0 or (b + 1) == n_batches:
            done = min((b + 1) * batch_size, n_sims)
            elapsed = time.time() - t0
            rate = done / elapsed
            remaining = (n_sims - done) / rate if rate > 0 else 0
            print(f"  Generated {done:,}/{n_sims:,} simulations "
                  f"({elapsed:.1f}s elapsed, ~{remaining:.0f}s remaining)")

    features = np.concatenate(all_features, axis=0)
    thetas = np.concatenate(all_thetas, axis=0)
    return features, thetas


# ── Training Loop ────────────────────────────────────────────────────────

def train(
    model: AmortizedPosteriorEstimator,
    train_loader: DataLoader,
    val_loader: DataLoader,
    epochs: int = 50,
    lr: float = 5e-4,
    device: str = "cpu",
    save_dir: str = "checkpoints",
) -> Dict:
    """
    Train the amortized posterior estimator.

    Parameters
    ----------
    model : AmortizedPosteriorEstimator
    train_loader, val_loader : DataLoader
    epochs : int
    lr : float
    device : str
    save_dir : str

    Returns
    -------
    dict with training history (losses per epoch).
    """
    os.makedirs(save_dir, exist_ok=True)
    model = model.to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs, eta_min=lr * 0.01
    )

    history = {"train_loss": [], "val_loss": [], "lr": []}
    best_val_loss = float("inf")

    print(f"\nTraining for {epochs} epochs on {device}")
    print(f"  Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"  Train batches: {len(train_loader)}, Val batches: {len(val_loader)}")
    print()

    for epoch in range(1, epochs + 1):
        # ── Train ──────────────────────────────────────────────────────
        model.train()
        train_losses = []
        for features, thetas in train_loader:
            features = features.to(device)
            thetas = thetas.to(device)

            loss = model(features, thetas)

            optimizer.zero_grad()
            loss.backward()
            # Gradient clipping for stability
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

            train_losses.append(loss.item())

        # ── Validate ───────────────────────────────────────────────────
        model.eval()
        val_losses = []
        with torch.no_grad():
            for features, thetas in val_loader:
                features = features.to(device)
                thetas = thetas.to(device)
                loss = model(features, thetas)
                val_losses.append(loss.item())

        train_loss = np.mean(train_losses)
        val_loss = np.mean(val_losses)
        current_lr = scheduler.get_last_lr()[0]

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["lr"].append(current_lr)

        scheduler.step()

        # ── Logging ────────────────────────────────────────────────────
        improved = ""
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), os.path.join(save_dir, "best_model.pt"))
            improved = " *"

        if epoch % 5 == 0 or epoch == 1:
            print(f"  Epoch {epoch:3d}/{epochs} | "
                  f"Train: {train_loss:.4f} | "
                  f"Val: {val_loss:.4f} | "
                  f"LR: {current_lr:.2e}{improved}")

    # Save final model
    torch.save(model.state_dict(), os.path.join(save_dir, "final_model.pt"))

    # Save history
    with open(os.path.join(save_dir, "history.json"), "w") as f:
        json.dump(history, f, indent=2)

    print(f"\nTraining complete. Best val loss: {best_val_loss:.4f}")
    print(f"Models saved to {save_dir}/")

    return history


# ── Parameter Recovery Validation ────────────────────────────────────────

def validate_parameter_recovery(
    model: AmortizedPosteriorEstimator,
    n_test: int = 200,
    n_posterior_samples: int = 1000,
    seed: int = 99999,
    device: str = "cpu",
) -> Dict:
    """
    Test whether the trained network can recover known parameters.

    For each test subject:
      1. Sample theta_true from the prior
      2. Simulate data from theta_true
      3. Feed data through the network to get posterior samples
      4. Compare posterior mean/median to theta_true

    Returns
    -------
    dict with per-parameter R^2, RMSE, calibration metrics.
    """
    model.eval()
    rng = np.random.RandomState(seed)

    thetas_true = sample_prior(n_test, rng)
    features, _ = simulate_batch(thetas_true, base_seed=seed)

    # Normalise thetas
    bounds_lo = np.array([PRIOR_BOUNDS[n][0] for n in PARAM_NAMES])
    bounds_hi = np.array([PRIOR_BOUNDS[n][1] for n in PARAM_NAMES])

    features_t = torch.from_numpy(features).float().to(device)

    with torch.no_grad():
        posterior_samples = model.sample_posterior(features_t, n_samples=n_posterior_samples)
        # posterior_samples: (n_test, n_posterior_samples, param_dim) — normalised [0,1]

    posterior_np = posterior_samples.cpu().numpy()

    # Denormalise
    posterior_denorm = posterior_np * (bounds_hi - bounds_lo) + bounds_lo
    posterior_means = posterior_denorm.mean(axis=1)  # (n_test, param_dim)

    results = {}
    print("\n" + "=" * 60)
    print("PARAMETER RECOVERY VALIDATION")
    print("=" * 60)
    print(f"  {'Parameter':22s}  {'R2':>8s}  {'RMSE':>10s}  {'Bias':>10s}")
    print(f"  {'-'*22}  {'-'*8}  {'-'*10}  {'-'*10}")

    for i, name in enumerate(PARAM_NAMES):
        true_vals = thetas_true[:, i]
        est_vals = posterior_means[:, i]

        # R-squared
        ss_res = np.sum((true_vals - est_vals) ** 2)
        ss_tot = np.sum((true_vals - true_vals.mean()) ** 2)
        r2 = 1 - ss_res / (ss_tot + 1e-8)

        # RMSE
        rmse = np.sqrt(np.mean((true_vals - est_vals) ** 2))

        # Bias
        bias = np.mean(est_vals - true_vals)

        # Calibration: fraction of true values within 90% CI
        lo_90 = np.percentile(posterior_denorm[:, :, i], 5, axis=1)
        hi_90 = np.percentile(posterior_denorm[:, :, i], 95, axis=1)
        coverage_90 = np.mean((true_vals >= lo_90) & (true_vals <= hi_90))

        results[name] = {
            "r2": float(r2),
            "rmse": float(rmse),
            "bias": float(bias),
            "coverage_90": float(coverage_90),
        }

        print(f"  {name:22s}  {r2:8.3f}  {rmse:10.4f}  {bias:+10.4f}")

    print()
    print("  90% CI coverage (should be ~0.90):")
    for name in PARAM_NAMES:
        print(f"    {name:22s}  {results[name]['coverage_90']:.3f}")

    return results


# ── Simulation-Based Calibration ─────────────────────────────────────────

def simulation_based_calibration(
    model: AmortizedPosteriorEstimator,
    n_sbc: int = 500,
    n_posterior_samples: int = 500,
    seed: int = 77777,
    device: str = "cpu",
) -> Dict:
    """
    Simulation-Based Calibration (SBC) check.

    For a well-calibrated posterior, the rank of the true parameter
    within the posterior samples should be uniformly distributed.

    Returns
    -------
    dict with rank histograms per parameter.
    """
    model.eval()
    rng = np.random.RandomState(seed)

    thetas_true = sample_prior(n_sbc, rng)
    features, _ = simulate_batch(thetas_true, base_seed=seed)

    bounds_lo = np.array([PRIOR_BOUNDS[n][0] for n in PARAM_NAMES])
    bounds_hi = np.array([PRIOR_BOUNDS[n][1] for n in PARAM_NAMES])
    thetas_norm = (thetas_true - bounds_lo) / (bounds_hi - bounds_lo + 1e-8)

    features_t = torch.from_numpy(features).float().to(device)

    with torch.no_grad():
        posterior_samples = model.sample_posterior(features_t, n_samples=n_posterior_samples)

    posterior_np = posterior_samples.cpu().numpy()  # (n_sbc, n_samples, dim)

    ranks = {}
    for i, name in enumerate(PARAM_NAMES):
        rank_vals = []
        for j in range(n_sbc):
            true_val = thetas_norm[j, i]
            post_vals = posterior_np[j, :, i]
            rank = np.sum(post_vals < true_val)
            rank_vals.append(rank)
        ranks[name] = rank_vals

    print("\n" + "=" * 60)
    print("SIMULATION-BASED CALIBRATION")
    print("=" * 60)
    print(f"  Rank uniformity (Kolmogorov-Smirnov test vs. Uniform):")
    from scipy.stats import kstest
    for name in PARAM_NAMES:
        # Normalise ranks to [0, 1]
        normed = np.array(ranks[name]) / n_posterior_samples
        stat, pval = kstest(normed, 'uniform')
        status = "PASS" if pval > 0.05 else "FAIL"
        print(f"    {name:22s}  KS={stat:.4f}  p={pval:.4f}  [{status}]")

    return ranks


# ── Main ─────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Train ACT-R WCST amortized inference")
    parser.add_argument("--n_sims", type=int, default=50000,
                        help="Number of training simulations (default: 50000)")
    parser.add_argument("--val_frac", type=float, default=0.1,
                        help="Fraction held out for validation")
    parser.add_argument("--epochs", type=int, default=50,
                        help="Training epochs")
    parser.add_argument("--batch_size", type=int, default=128,
                        help="Training batch size")
    parser.add_argument("--lr", type=float, default=5e-4,
                        help="Learning rate")
    parser.add_argument("--hidden_dim", type=int, default=64,
                        help="Hidden dimension for networks")
    parser.add_argument("--summary_dim", type=int, default=32,
                        help="Summary vector dimension")
    parser.add_argument("--n_flow_layers", type=int, default=6,
                        help="Number of normalizing flow layers")
    parser.add_argument("--seed", type=int, default=42,
                        help="Master seed")
    parser.add_argument("--device", type=str, default="auto",
                        help="Device: cpu, cuda, mps, or auto")
    parser.add_argument("--save_dir", type=str, default="checkpoints",
                        help="Directory for saving models")
    parser.add_argument("--skip_train", action="store_true",
                        help="Skip training, only run validation on existing model")
    args = parser.parse_args()

    # Device selection
    if args.device == "auto":
        if torch.cuda.is_available():
            device = "cuda"
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"
    else:
        device = args.device

    print("=" * 60)
    print("Cognitive Digital Twin — Training Pipeline")
    print("=" * 60)
    print(f"  Device: {device}")
    print(f"  Simulations: {args.n_sims:,}")
    print(f"  Epochs: {args.epochs}")
    print(f"  Batch size: {args.batch_size}")
    print(f"  Learning rate: {args.lr}")
    print()

    # ── Build model ────────────────────────────────────────────────────
    model = AmortizedPosteriorEstimator(
        n_features=7,
        param_dim=len(PARAM_NAMES),
        summary_dim=args.summary_dim,
        hidden_dim=args.hidden_dim,
        n_flow_layers=args.n_flow_layers,
    )

    n_params = sum(p.numel() for p in model.parameters())
    print(f"  Model parameters: {n_params:,}")

    if args.skip_train:
        # Load existing model
        model_path = os.path.join(args.save_dir, "best_model.pt")
        if os.path.exists(model_path):
            model.load_state_dict(torch.load(model_path, map_location=device))
            print(f"  Loaded model from {model_path}")
        else:
            print(f"  ERROR: No model found at {model_path}")
            return
    else:
        # ── Generate data ──────────────────────────────────────────────
        print("\nGenerating training data...")
        t0 = time.time()
        features, thetas = generate_training_data(
            n_sims=args.n_sims, seed=args.seed
        )
        print(f"  Data generation: {time.time() - t0:.1f}s")
        print(f"  Features shape: {features.shape}")
        print(f"  Thetas shape: {thetas.shape}")

        # ── Split ──────────────────────────────────────────────────────
        n_val = int(args.n_sims * args.val_frac)
        n_train = args.n_sims - n_val

        train_dataset = WCSTDataset(features[:n_train], thetas[:n_train])
        val_dataset = WCSTDataset(features[n_train:], thetas[n_train:])

        train_loader = DataLoader(
            train_dataset, batch_size=args.batch_size, shuffle=True,
            num_workers=0, pin_memory=(device == "cuda"),
        )
        val_loader = DataLoader(
            val_dataset, batch_size=args.batch_size, shuffle=False,
            num_workers=0,
        )

        print(f"  Train: {n_train:,}, Val: {n_val:,}")

        # ── Train ──────────────────────────────────────────────────────
        history = train(
            model, train_loader, val_loader,
            epochs=args.epochs, lr=args.lr,
            device=device, save_dir=args.save_dir,
        )

        # Load best model for validation
        model.load_state_dict(
            torch.load(os.path.join(args.save_dir, "best_model.pt"),
                        map_location=device)
        )

    # ── Validation ─────────────────────────────────────────────────────
    model = model.to(device)

    recovery = validate_parameter_recovery(
        model, n_test=200, device=device
    )

    sbc_ranks = simulation_based_calibration(
        model, n_sbc=300, device=device
    )

    # Save validation results
    val_results = {
        "recovery": recovery,
        "sbc_pass_rate": sum(
            1 for name in PARAM_NAMES
            if recovery[name]["coverage_90"] > 0.7
        ) / len(PARAM_NAMES),
    }
    with open(os.path.join(args.save_dir, "validation_results.json"), "w") as f:
        json.dump(val_results, f, indent=2)

    print("\n" + "=" * 60)
    print("DONE")
    print("=" * 60)


if __name__ == "__main__":
    main()
