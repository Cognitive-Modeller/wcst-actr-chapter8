"""
Cognitive Digital Twin — Real-Time Inference Engine.

This module provides the CognitiveDigitalTwin class that:
  1. Accepts trial-by-trial WCST data (choice, RT, correct/incorrect).
  2. Feeds accumulated evidence to the trained amortized posterior estimator.
  3. Outputs continuously updated posterior distributions over ACT-R
     cognitive parameters.
  4. Generates predictive simulations of future behavior.
  5. Maps posterior estimates to clinical phenotype dimensions.

The digital twin operates in two modes:
  - **Batch mode:** Given a complete trial sequence, produce full posteriors.
  - **Streaming mode:** As each new trial arrives, update the posterior
    incrementally (by re-running the summary network on the growing sequence).

Usage
-----
    from digital_twin import CognitiveDigitalTwin

    twin = CognitiveDigitalTwin("checkpoints/best_model.pt")
    twin.observe_trial(choice=0, correct=True, rt=0.55, is_timed=False, block=0)
    twin.observe_trial(choice=1, correct=False, rt=0.72, is_timed=False, block=0)
    posteriors = twin.get_posteriors(n_samples=2000)
    predictions = twin.predict_next_trials(n_trials=10)

References
----------
- Doraiswamy, M. et al. (2025). Digital cognitive twins. Nature Mental Health.
- Schumacher, L. et al. (2023). Neural superstatistics. Scientific Reports.
"""

import os
import numpy as np
import torch
from typing import Dict, List, Optional, Tuple, Any

from simulator import (
    PARAM_NAMES, PRIOR_BOUNDS, RULES, N_BLOCKS,
    CARDS_PER_BLOCK, TOTAL_TRIALS, simulate_single,
)
from inference import AmortizedPosteriorEstimator


# ── Clinical Phenotype Mapping ───────────────────────────────────────────

PHENOTYPE_MAP = {
    "utility_alpha": {
        "construct": "Cognitive flexibility / Learning rate",
        "high_means": "Fast adaptation, potentially unstable",
        "low_means": "Slow learning, rigid but stable",
        "clinical_link": "Higher alpha linked to impulsivity traits",
    },
    "utility_noise": {
        "construct": "Decision consistency",
        "high_means": "Stochastic, exploratory decisions",
        "low_means": "Deterministic, exploitation-focused",
        "clinical_link": "Higher noise linked to inattention (variable responding)",
    },
    "rt_variability_sd": {
        "construct": "Motor timing precision",
        "high_means": "Variable RTs, heavy-tailed distribution",
        "low_means": "Consistent, precise motor responses",
        "clinical_link": "Higher RT variability strongly linked to impulsivity (BF=19.5)",
    },
    "lapse_rate": {
        "construct": "Sustained attention",
        "high_means": "Frequent attentional lapses",
        "low_means": "Consistent engagement",
        "clinical_link": "Higher lapse rate linked to inattention traits",
    },
    "initial_utility": {
        "construct": "Prior expectation strength",
        "high_means": "Strong prior beliefs about rule values",
        "low_means": "Weak priors, open to evidence",
        "clinical_link": "Modulatory — interacts with learning rate",
    },
}


class CognitiveDigitalTwin:
    """
    Real-time cognitive digital twin for WCST performance.

    Maintains a growing sequence of trial observations and produces
    continuously updated Bayesian posteriors over ACT-R parameters.
    """

    def __init__(
        self,
        model_path: str,
        n_features: int = 7,
        param_dim: int = 5,
        summary_dim: int = 32,
        hidden_dim: int = 64,
        n_flow_layers: int = 6,
        device: str = "auto",
    ):
        """
        Parameters
        ----------
        model_path : str
            Path to trained model weights (.pt file).
        """
        # Device
        if device == "auto":
            if torch.cuda.is_available():
                self.device = "cuda"
            elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                self.device = "mps"
            else:
                self.device = "cpu"
        else:
            self.device = device

        # Load model
        self.model = AmortizedPosteriorEstimator(
            n_features=n_features,
            param_dim=param_dim,
            summary_dim=summary_dim,
            hidden_dim=hidden_dim,
            n_flow_layers=n_flow_layers,
        )

        if os.path.exists(model_path):
            state_dict = torch.load(model_path, map_location=self.device)
            self.model.load_state_dict(state_dict)
            print(f"Loaded model from {model_path}")
        else:
            print(f"WARNING: Model file not found at {model_path}. "
                  f"Using random weights (for testing only).")

        self.model.to(self.device)
        self.model.eval()

        # Prior bounds for denormalisation
        self.bounds_lo = np.array([PRIOR_BOUNDS[n][0] for n in PARAM_NAMES])
        self.bounds_hi = np.array([PRIOR_BOUNDS[n][1] for n in PARAM_NAMES])

        # Trial history
        self.trials: List[Dict[str, Any]] = []
        self.features_buffer: List[np.ndarray] = []

        # Cached posteriors (invalidated on new observation)
        self._cached_posteriors: Optional[np.ndarray] = None
        self._cached_summary: Optional[np.ndarray] = None

    def reset(self):
        """Clear all observations and cached state."""
        self.trials = []
        self.features_buffer = []
        self._cached_posteriors = None
        self._cached_summary = None

    # ── Observation Interface ────────────────────────────────────────────

    def observe_trial(
        self,
        choice: int,
        correct: bool,
        rt: float,
        is_timed: bool,
        block: int,
    ):
        """
        Record a single trial observation.

        Parameters
        ----------
        choice : int
            Rule index chosen (0=color, 1=shape, 2=number).
        correct : bool
            Whether the choice was correct.
        rt : float
            Response time in seconds.
        is_timed : bool
            Whether this trial was in a timed block.
        block : int
            Block number (0-indexed).
        """
        self.trials.append({
            "choice": choice,
            "correct": correct,
            "rt": rt,
            "is_timed": is_timed,
            "block": block,
        })

        # Build feature vector: [choice_onehot(3), correct, rt, is_timed, block_pos]
        feat = np.zeros(7, dtype=np.float32)
        feat[choice] = 1.0
        feat[3] = float(correct)
        feat[4] = float(rt)
        feat[5] = float(is_timed)
        feat[6] = float(block) / max(N_BLOCKS - 1, 1)
        self.features_buffer.append(feat)

        # Invalidate cache
        self._cached_posteriors = None
        self._cached_summary = None

    def observe_batch(self, trial_dicts: List[Dict]):
        """Record multiple trials at once."""
        for t in trial_dicts:
            self.observe_trial(
                choice=t["choice"],
                correct=t["correct"],
                rt=t["rt"],
                is_timed=t["is_timed"],
                block=t["block"],
            )

    # ── Posterior Inference ───────────────────────────────────────────────

    def get_posteriors(
        self,
        n_samples: int = 2000,
        return_raw: bool = False,
    ) -> Dict[str, Any]:
        """
        Get posterior distributions over ACT-R parameters.

        Parameters
        ----------
        n_samples : int
            Number of posterior samples.
        return_raw : bool
            If True, include raw normalised samples.

        Returns
        -------
        dict with per-parameter posterior statistics.
        """
        if len(self.features_buffer) == 0:
            return {"error": "No observations yet."}

        # Build feature tensor: (1, T, 7)
        features = np.stack(self.features_buffer, axis=0)  # (T, 7)
        features_t = torch.from_numpy(features).float().unsqueeze(0).to(self.device)

        with torch.no_grad():
            # Get posterior samples: (1, n_samples, param_dim) — normalised [0,1]
            samples_norm = self.model.sample_posterior(features_t, n_samples=n_samples)
            summary = self.model.get_summary(features_t)

        samples_norm_np = samples_norm.cpu().numpy()[0]  # (n_samples, param_dim)
        self._cached_summary = summary.cpu().numpy()[0]

        # Denormalise to original parameter space
        samples = samples_norm_np * (self.bounds_hi - self.bounds_lo) + self.bounds_lo
        self._cached_posteriors = samples

        # Compute statistics
        result = {
            "n_trials_observed": len(self.trials),
            "n_samples": n_samples,
            "parameters": {},
        }

        for i, name in enumerate(PARAM_NAMES):
            param_samples = samples[:, i]
            result["parameters"][name] = {
                "mean": float(np.mean(param_samples)),
                "median": float(np.median(param_samples)),
                "std": float(np.std(param_samples)),
                "ci_5": float(np.percentile(param_samples, 5)),
                "ci_95": float(np.percentile(param_samples, 95)),
                "ci_25": float(np.percentile(param_samples, 25)),
                "ci_75": float(np.percentile(param_samples, 75)),
                "prior_lo": float(self.bounds_lo[i]),
                "prior_hi": float(self.bounds_hi[i]),
            }

            if return_raw:
                result["parameters"][name]["samples"] = param_samples.tolist()

        return result

    def get_clinical_profile(self, n_samples: int = 2000) -> Dict[str, Any]:
        """
        Map posterior parameter estimates to clinical phenotype dimensions.

        Returns a structured profile linking each ACT-R parameter to
        its cognitive/clinical interpretation.
        """
        posteriors = self.get_posteriors(n_samples=n_samples)
        if "error" in posteriors:
            return posteriors

        profile = {
            "n_trials": posteriors["n_trials_observed"],
            "dimensions": {},
        }

        for name in PARAM_NAMES:
            pdata = posteriors["parameters"][name]
            pheno = PHENOTYPE_MAP[name]

            # Compute normalised position within prior range
            prior_range = pdata["prior_hi"] - pdata["prior_lo"]
            normalised_mean = (pdata["mean"] - pdata["prior_lo"]) / prior_range

            if normalised_mean > 0.65:
                level = "High"
                interpretation = pheno["high_means"]
            elif normalised_mean < 0.35:
                level = "Low"
                interpretation = pheno["low_means"]
            else:
                level = "Average"
                interpretation = "Within typical range"

            profile["dimensions"][name] = {
                "construct": pheno["construct"],
                "level": level,
                "interpretation": interpretation,
                "clinical_link": pheno["clinical_link"],
                "posterior_mean": pdata["mean"],
                "posterior_std": pdata["std"],
                "90_ci": [pdata["ci_5"], pdata["ci_95"]],
                "normalised_position": float(normalised_mean),
                "certainty": "High" if pdata["std"] < prior_range * 0.1
                             else "Moderate" if pdata["std"] < prior_range * 0.2
                             else "Low",
            }

        return profile

    # ── Predictive Simulation ────────────────────────────────────────────

    def predict_next_trials(
        self,
        n_trials: int = 10,
        n_simulations: int = 100,
        n_posterior_samples: int = 50,
    ) -> Dict[str, Any]:
        """
        Simulate likely future behavior using posterior parameter samples.

        For each posterior sample, runs the fast simulator forward from
        the current trial position to generate predictions.

        Parameters
        ----------
        n_trials : int
            How many trials ahead to predict.
        n_simulations : int
            Number of forward simulations per posterior sample.
        n_posterior_samples : int
            Number of posterior samples to use.

        Returns
        -------
        dict with predicted accuracy distribution, RT distribution, etc.
        """
        if self._cached_posteriors is None:
            self.get_posteriors()

        if self._cached_posteriors is None:
            return {"error": "No posteriors available."}

        # Sample parameter vectors from posterior
        n_available = self._cached_posteriors.shape[0]
        idx = np.random.choice(n_available, size=n_posterior_samples, replace=True)
        theta_samples = self._cached_posteriors[idx]  # (n_posterior_samples, 5)

        current_trial = len(self.trials)
        predicted_correct = []
        predicted_rts = []

        for i, theta in enumerate(theta_samples):
            # Run full simulation with these parameters
            result = simulate_single(theta, seed=i * 1000 + current_trial)

            # Extract the next n_trials starting from current position
            start = min(current_trial, TOTAL_TRIALS - 1)
            end = min(start + n_trials, TOTAL_TRIALS)

            if start < end:
                predicted_correct.append(
                    result["correct"][start:end].astype(float).tolist()
                )
                predicted_rts.append(
                    result["rts"][start:end].tolist()
                )

        if not predicted_correct:
            return {"error": "No predictions available (session may be complete)."}

        # Aggregate predictions
        correct_array = np.array(predicted_correct)  # (n_samples, n_trials)
        rt_array = np.array(predicted_rts)

        predictions = {
            "current_trial": current_trial,
            "predicted_trials": min(n_trials, TOTAL_TRIALS - current_trial),
            "n_simulations": len(predicted_correct),
            "per_trial": [],
        }

        for t in range(correct_array.shape[1]):
            predictions["per_trial"].append({
                "trial_offset": t + 1,
                "predicted_accuracy": float(np.mean(correct_array[:, t])),
                "accuracy_ci": [
                    float(np.percentile(correct_array[:, t], 10)),
                    float(np.percentile(correct_array[:, t], 90)),
                ],
                "predicted_rt_mean": float(np.mean(rt_array[:, t])),
                "predicted_rt_ci": [
                    float(np.percentile(rt_array[:, t], 10)),
                    float(np.percentile(rt_array[:, t], 90)),
                ],
            })

        # Overall summary
        overall_acc = np.mean(correct_array)
        predictions["overall_predicted_accuracy"] = float(overall_acc)
        predictions["overall_predicted_accuracy_ci"] = [
            float(np.percentile(np.mean(correct_array, axis=1), 10)),
            float(np.percentile(np.mean(correct_array, axis=1), 90)),
        ]

        return predictions

    # ── Windowed / Dynamic Analysis ──────────────────────────────────────

    def get_windowed_posteriors(
        self,
        window_size: int = 24,
        step: int = 12,
        n_samples: int = 500,
    ) -> List[Dict]:
        """
        Compute posteriors over sliding windows to detect parameter drift.

        This provides a simple (non-superstatistical) approach to
        detecting within-session cognitive dynamics.

        Parameters
        ----------
        window_size : int
            Number of trials per window.
        step : int
            Stride between windows.
        n_samples : int
            Posterior samples per window.

        Returns
        -------
        List of dicts, one per window, with posterior statistics.
        """
        if len(self.features_buffer) < window_size:
            return [{"error": f"Need at least {window_size} trials."}]

        all_features = np.stack(self.features_buffer, axis=0)  # (T, 7)
        windows = []

        for start in range(0, len(all_features) - window_size + 1, step):
            end = start + window_size
            window_features = all_features[start:end]
            features_t = torch.from_numpy(window_features).float().unsqueeze(0).to(self.device)

            with torch.no_grad():
                samples_norm = self.model.sample_posterior(features_t, n_samples=n_samples)

            samples_np = samples_norm.cpu().numpy()[0]
            samples = samples_np * (self.bounds_hi - self.bounds_lo) + self.bounds_lo

            window_result = {
                "trial_start": start,
                "trial_end": end,
                "trial_center": (start + end) / 2,
                "parameters": {},
            }

            for i, name in enumerate(PARAM_NAMES):
                window_result["parameters"][name] = {
                    "mean": float(np.mean(samples[:, i])),
                    "std": float(np.std(samples[:, i])),
                    "ci_5": float(np.percentile(samples[:, i], 5)),
                    "ci_95": float(np.percentile(samples[:, i], 95)),
                }

            windows.append(window_result)

        return windows

    # ── Utility Methods ──────────────────────────────────────────────────

    def get_summary_vector(self) -> Optional[np.ndarray]:
        """Return the learned summary statistic vector for the current data."""
        if self._cached_summary is not None:
            return self._cached_summary

        if len(self.features_buffer) == 0:
            return None

        features = np.stack(self.features_buffer, axis=0)
        features_t = torch.from_numpy(features).float().unsqueeze(0).to(self.device)

        with torch.no_grad():
            summary = self.model.get_summary(features_t)

        self._cached_summary = summary.cpu().numpy()[0]
        return self._cached_summary

    def __repr__(self):
        return (f"CognitiveDigitalTwin("
                f"trials={len(self.trials)}, "
                f"device={self.device})")


# ── Demo / CLI ───────────────────────────────────────────────────────────

def demo():
    """Run a quick demo with simulated data."""
    print("=" * 60)
    print("Cognitive Digital Twin — Demo")
    print("=" * 60)

    # Create twin (with random weights if no trained model)
    twin = CognitiveDigitalTwin(
        model_path="checkpoints/best_model.pt",
        device="cpu",
    )

    # Simulate a subject
    theta_true = np.array([0.3, 1.5, 0.15, 0.04, 5.0])
    result = simulate_single(theta_true, seed=42)

    print(f"\nTrue parameters: {dict(zip(PARAM_NAMES, theta_true))}")
    print(f"Simulated accuracy: {result['correct'].mean():.3f}")

    # Feed first 48 trials (1 block)
    print(f"\nFeeding first 48 trials...")
    for t in range(48):
        twin.observe_trial(
            choice=int(result["choices"][t]),
            correct=bool(result["correct"][t]),
            rt=float(result["rts"][t]),
            is_timed=bool(result["is_timed"][t]),
            block=int(result["blocks"][t] if "blocks" in result else t // 48),
        )

    # Get posteriors
    posteriors = twin.get_posteriors(n_samples=1000)
    print(f"\nPosterior estimates after 48 trials:")
    print(f"  {'Parameter':22s}  {'True':>8s}  {'Mean':>8s}  {'Std':>8s}  {'90% CI':>20s}")
    print(f"  {'-'*22}  {'-'*8}  {'-'*8}  {'-'*8}  {'-'*20}")
    for i, name in enumerate(PARAM_NAMES):
        p = posteriors["parameters"][name]
        print(f"  {name:22s}  {theta_true[i]:8.3f}  {p['mean']:8.3f}  "
              f"{p['std']:8.3f}  [{p['ci_5']:.3f}, {p['ci_95']:.3f}]")

    # Feed all 192 trials
    print(f"\nFeeding remaining trials (49-192)...")
    for t in range(48, TOTAL_TRIALS):
        twin.observe_trial(
            choice=int(result["choices"][t]),
            correct=bool(result["correct"][t]),
            rt=float(result["rts"][t]),
            is_timed=bool(result["is_timed"][t]),
            block=int(result["blocks"][t] if "blocks" in result else t // 48),
        )

    posteriors_full = twin.get_posteriors(n_samples=1000)
    print(f"\nPosterior estimates after all 192 trials:")
    print(f"  {'Parameter':22s}  {'True':>8s}  {'Mean':>8s}  {'Std':>8s}  {'90% CI':>20s}")
    print(f"  {'-'*22}  {'-'*8}  {'-'*8}  {'-'*8}  {'-'*20}")
    for i, name in enumerate(PARAM_NAMES):
        p = posteriors_full["parameters"][name]
        print(f"  {name:22s}  {theta_true[i]:8.3f}  {p['mean']:8.3f}  "
              f"{p['std']:8.3f}  [{p['ci_5']:.3f}, {p['ci_95']:.3f}]")

    # Clinical profile
    profile = twin.get_clinical_profile()
    print(f"\nClinical Profile:")
    for name, dim in profile["dimensions"].items():
        print(f"  {dim['construct']:35s}  [{dim['level']:7s}]  "
              f"certainty={dim['certainty']}")

    # Windowed analysis
    windows = twin.get_windowed_posteriors(window_size=24, step=12)
    print(f"\nWindowed analysis: {len(windows)} windows")
    print(f"  Checking for parameter drift in utility_alpha...")
    alpha_means = [w["parameters"]["utility_alpha"]["mean"] for w in windows]
    alpha_drift = max(alpha_means) - min(alpha_means)
    print(f"  Range of alpha means: {min(alpha_means):.3f} - {max(alpha_means):.3f} "
          f"(drift = {alpha_drift:.3f})")


if __name__ == "__main__":
    demo()
