"""
Wisconsin Card Sorting Test (Timed) - ACT-R Model

Computational model of the timed Wisconsin Card Sorting Test (WCSTt)
based on Andrea Caso's PhD thesis Chapter 8.

Uses pyactr for production system modeling with utility learning.
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pyactr as actr
from scipy import stats
from scipy.optimize import minimize
from typing import Dict, List, Tuple, Optional, Any


# ============================================================================
# Constants and Empirical Data
# ============================================================================

RULES = ["color", "shape", "number"]

CHAPTER8_EMPIRICAL = {
    "caars_inattention_miss": {"tau_b": 0.178, "bf": 1.2, "ci": [0.024, 0.359]},
    "caars_impulsivity_miss": {"tau_b": 0.274, "bf": 12.2, "ci": [0.082, 0.449]},
    "caars_inattention_rtd": {"tau_b": 0.112, "bf": 0.4, "ci": [0.010, 0.303]},
    "caars_impulsivity_rtd": {"tau_b": 0.117, "bf": 0.4, "ci": [0.010, 0.305]},
    "caars_inattention_rtdr": {"tau_b": 0.205, "bf": 2.1, "ci": [0.036, 0.383]},
    "caars_impulsivity_rtdr": {"tau_b": 0.237, "bf": 4.5, "ci": [0.054, 0.413]},
    "exgaussian_inattention_tau": {"tau_b": 0.235, "bf": 2.1, "ci": [0.038, 0.403]},
    "exgaussian_impulsivity_tau": {"tau_b": 0.312, "bf": 19.5, "ci": [0.12, 0.49]},
}

DEFAULT_PARAMS = {
    "utility_noise": 1.5,
    "utility_alpha": 0.3,
    "initial_utility": 5.0,
    "correct_reward": 10.0,
    "incorrect_reward": -15.0,
    "lapse_rate": 0.04,
    "set_loss_rate": 0.02,
    "set_loss_strength": 0.5,
    "hypothesis_boost": 4.0,
    "rt_variability_sd": 0.15,
    "time_limit": 1.2,
}


# ============================================================================
# ACT-R Chunk Type Definition (Guard)
# ============================================================================

_CHUNK_TYPES_DEFINED = False


def _ensure_chunk_types():
    """Define ACT-R chunk types once."""
    global _CHUNK_TYPES_DEFINED
    if not _CHUNK_TYPES_DEFINED:
        actr.chunktype("wcst_goal", "state, chosen, correct_rule")
        _CHUNK_TYPES_DEFINED = True


# ============================================================================
# Core Trial Runner
# ============================================================================

def _create_trial_model(utilities: Dict[str, float], correct_rule: str, params: Dict[str, Any]) -> actr.ACTRModel:
    """Create ACT-R model for a single WCST trial."""
    _ensure_chunk_types()

    model = actr.ACTRModel(
        subsymbolic=True,
        utility_noise=params["utility_noise"],
        utility_learning=True,
        utility_alpha=params["utility_alpha"],
        rule_firing=0.05,
    )

    # Set goal buffer
    model.goal.add(actr.chunkstring(string=f"""
        isa     wcst_goal
        state   select
        chosen  None
        correct_rule {correct_rule}
    """))

    # Rule selection productions
    for rule in RULES:
        model.productionstring(
            name=f"select_{rule}",
            string=f"""
            =g>
            isa     wcst_goal
            state   select
            ==>
            =g>
            isa     wcst_goal
            state   check
            chosen  {rule}
            """,
            utility=utilities.get(f"select_{rule}", params["initial_utility"]),
        )

    # Feedback productions
    model.productionstring(
        name="fb_correct",
        string="""
        =g>
        isa     wcst_goal
        state   check
        chosen  =x
        correct_rule =x
        ==>
        =g>
        isa     wcst_goal
        state   done
        """,
        utility=utilities.get("fb_correct", params["initial_utility"]),
        reward=params["correct_reward"],
    )

    model.productionstring(
        name="fb_incorrect",
        string="""
        =g>
        isa     wcst_goal
        state   check
        chosen  =x
        correct_rule ~=x
        ==>
        =g>
        isa     wcst_goal
        state   done
        """,
        utility=utilities.get("fb_incorrect", params["initial_utility"]),
        reward=params["incorrect_reward"],
    )

    return model


def _run_single_trial(utilities: Dict[str, float], correct_rule: str, params: Dict[str, Any]) -> Tuple[str, bool, Dict[str, float]]:
    """
    Execute one WCST trial using ACT-R.

    Returns:
        (chosen_rule, is_correct, new_utilities)
    """
    model = _create_trial_model(utilities, correct_rule, params)
    sim = model.simulation(trace=False)
    sim.run(max_time=2.0)

    # Extract new utilities
    new_utilities = {}
    for name in ["select_color", "select_shape", "select_number", "fb_correct", "fb_incorrect"]:
        new_utilities[name] = model.productions[name]["utility"]

    # Detect chosen rule by utility change
    chosen_rule = None
    for rule in RULES:
        key = f"select_{rule}"
        old_u = utilities.get(key, params["initial_utility"])
        new_u = new_utilities[key]
        if abs(new_u - old_u) > 1e-6:
            chosen_rule = rule
            break

    # Fallback: pick highest utility rule
    if chosen_rule is None:
        best = max(RULES, key=lambda r: new_utilities[f"select_{r}"])
        chosen_rule = best

    is_correct = (chosen_rule == correct_rule)
    return chosen_rule, is_correct, new_utilities


# ============================================================================
# Simulation Runner
# ============================================================================

def run_wcstt_simulation(params: Dict[str, Any], seed: int, n_blocks: int = 4, cards_per_block: int = 48) -> Dict[str, Any]:
    """
    Run a complete WCSTt simulation.

    Args:
        params: Model parameters
        seed: Random seed
        n_blocks: Number of blocks (default 4)
        cards_per_block: Cards per block (default 48)

    Returns:
        Dict with trial_data, summary statistics, RT data, etc.
    """
    rng = np.random.RandomState(seed)

    # Initialize
    utilities = {f"select_{r}": params["initial_utility"] for r in RULES}
    utilities["fb_correct"] = params["initial_utility"]
    utilities["fb_incorrect"] = params["initial_utility"]

    current_rule = "color"
    rule_sequence = ["color", "shape", "number"]
    consecutive_correct = 0
    previous_rule = None  # Track previous rule for perseveration

    trial_data = []
    rt_untimed = []
    rt_timed = []

    # Hypothesis tracking (untried rules after error)
    hypothesis_rules = set()

    # Ex-Gaussian RT parameters (mu, sigma for Gaussian; tau for exponential tail)
    # These produce realistic RT distributions with occasional slow responses
    rt_mu = 0.50      # Gaussian mean (base processing time in seconds)
    rt_sigma = 0.08   # Gaussian SD
    # tau controlled by rt_variability_sd parameter (maps to exponential tail)

    for block_idx in range(n_blocks):
        is_timed = (block_idx % 2 == 1)  # Blocks 1 and 3 are timed

        for card_idx in range(cards_per_block):
            trial_num = block_idx * cards_per_block + card_idx

            # Lapse (random choice)
            if rng.rand() < params["lapse_rate"]:
                chosen = rng.choice(RULES)
                base_rt = rt_mu + rng.exponential(0.3)  # Slow, variable RT for lapse
            else:
                # Apply hypothesis boost
                if hypothesis_rules:
                    temp_utilities = utilities.copy()
                    for rule in hypothesis_rules:
                        temp_utilities[f"select_{rule}"] += params["hypothesis_boost"]
                else:
                    temp_utilities = utilities

                # Run ACT-R trial
                chosen, is_correct_actr, new_utilities = _run_single_trial(temp_utilities, current_rule, params)
                utilities = new_utilities

                # Generate ex-Gaussian RT:
                # RT = Normal(mu, sigma) + Exponential(tau)
                # tau is scaled by rt_variability_sd to control tail heaviness
                gaussian_part = rng.normal(rt_mu, rt_sigma)
                exponential_part = rng.exponential(params["rt_variability_sd"])
                base_rt = max(0.2, gaussian_part + exponential_part)

            # Check correctness
            is_correct = (chosen == current_rule)

            # Timed block: check for miss (RT exceeds time limit)
            is_miss = False
            if is_timed and base_rt > params["time_limit"]:
                is_miss = True
                is_correct = False  # Treat miss as error

            # Perseverative error: choosing the previous rule after a switch
            is_perseverative = False
            if not is_correct and previous_rule is not None and chosen == previous_rule:
                is_perseverative = True

            # Record RT (exclude misses)
            if not is_miss:
                if is_timed:
                    rt_timed.append(base_rt)
                else:
                    rt_untimed.append(base_rt)

            # Error tracking for hypothesis
            if not is_correct:
                # Add untried rules to hypothesis set
                tried_rules = {chosen}
                untried = set(RULES) - tried_rules
                hypothesis_rules = untried
                consecutive_correct = 0
            else:
                # Clear hypothesis on correct
                hypothesis_rules = set()
                consecutive_correct += 1

                # Rule switch after 10 consecutive correct
                if consecutive_correct >= 10:
                    previous_rule = current_rule  # Track what the old rule was
                    # Cycle to next rule
                    current_idx = rule_sequence.index(current_rule)
                    next_idx = (current_idx + 1) % len(rule_sequence)
                    current_rule = rule_sequence[next_idx]
                    consecutive_correct = 0

                    # Set loss decay on the old rule
                    if rng.rand() < params["set_loss_rate"]:
                        utilities[f"select_{previous_rule}"] *= (1 - params["set_loss_strength"])

            # Record trial
            trial_data.append({
                "trial": trial_num,
                "block": block_idx,
                "is_timed": is_timed,
                "correct_rule": current_rule,
                "chosen": chosen,
                "is_correct": is_correct,
                "is_miss": is_miss,
                "is_perseverative": is_perseverative,
                "rt": base_rt if not is_miss else None,
            })

    # Compute summary statistics
    summary = _compute_summary(trial_data)

    return {
        "trial_data": trial_data,
        "summary": summary,
        "rt_untimed": rt_untimed,
        "rt_timed": rt_timed,
        "n_miss": summary["n_miss_timed"],
    }


def _compute_summary(trial_data: List[Dict]) -> Dict[str, Any]:
    """Compute summary statistics from trial data."""
    untimed_trials = [t for t in trial_data if not t["is_timed"]]
    timed_trials = [t for t in trial_data if t["is_timed"]]

    def count_errors(trials):
        """Count TE (total), PE (perseverative), SL (set loss)."""
        total_errors = sum(1 for t in trials if not t["is_correct"])
        pe_count = sum(1 for t in trials if t.get("is_perseverative", False))

        # Set loss: errors where model had been on a correct streak (>= 5 correct)
        sl_count = 0
        streak = 0
        for t in trials:
            if t["is_correct"]:
                streak += 1
            else:
                if streak >= 5:
                    sl_count += 1
                streak = 0

        return total_errors, pe_count, sl_count

    te_untimed, pe_untimed, sl_untimed = count_errors(untimed_trials)
    te_timed, pe_timed, sl_timed = count_errors(timed_trials)

    n_miss_timed = sum(1 for t in timed_trials if t["is_miss"])

    return {
        "te_untimed": te_untimed,
        "pe_untimed": pe_untimed,
        "sl_untimed": sl_untimed,
        "te_timed": te_timed,
        "pe_timed": pe_timed,
        "sl_timed": sl_timed,
        "n_miss_timed": n_miss_timed,
    }


# ============================================================================
# RT Analysis
# ============================================================================

def fit_exgaussian(rt_array: np.ndarray) -> Optional[Dict[str, float]]:
    """
    Fit ex-Gaussian distribution to RT data.

    Returns:
        Dict with mu, sigma, tau or None if fitting fails.
    """
    if len(rt_array) < 10:
        return None

    try:
        # exponnorm parameterization: K = tau/sigma
        K, loc, scale = stats.exponnorm.fit(rt_array)

        mu = loc
        sigma = scale
        tau = K * sigma

        return {"mu": mu, "sigma": sigma, "tau": tau}
    except:
        return None


def compute_rtd(rt_untimed: List[float], rt_timed: List[float]) -> float:
    """
    Compute RTD (reaction time difference).

    RTD = median(untimed) - median(timed)
    """
    if not rt_untimed or not rt_timed:
        return 0.0

    return float(np.median(rt_untimed) - np.median(rt_timed))


def compute_rtdr(rt_untimed: List[float], rt_timed: List[float], n_bootstrap: int = 1000, seed: int = 42) -> float:
    """
    Compute RTDR (RT difference range).

    RTDR = 95th percentile - 5th percentile of bootstrapped median differences.
    """
    if not rt_untimed or not rt_timed:
        return 0.0

    rng = np.random.RandomState(seed)

    rt_untimed_arr = np.array(rt_untimed)
    rt_timed_arr = np.array(rt_timed)

    boot_diffs = []
    for _ in range(n_bootstrap):
        u_sample = rng.choice(rt_untimed_arr, size=len(rt_untimed_arr), replace=True)
        t_sample = rng.choice(rt_timed_arr, size=len(rt_timed_arr), replace=True)
        diff = np.median(u_sample) - np.median(t_sample)
        boot_diffs.append(diff)

    rtdr = float(np.percentile(boot_diffs, 95) - np.percentile(boot_diffs, 5))
    return rtdr


# ============================================================================
# Parameter Sweeps
# ============================================================================

def run_parameter_sweep(
    param_name: str,
    param_values: List[float],
    other_params: Dict[str, Any],
    n_sims: int = 5,
    base_seed: int = 42
) -> Dict[str, List[float]]:
    """
    Run parameter sweep for a single parameter.

    Args:
        param_name: Name of parameter to sweep
        param_values: Values to test
        other_params: Fixed parameters
        n_sims: Number of simulations per value
        base_seed: Base random seed

    Returns:
        Dict with lists of averages for each metric
    """
    results = {
        "param_values": [],
        "te_untimed": [],
        "pe_untimed": [],
        "sl_untimed": [],
        "te_timed": [],
        "pe_timed": [],
        "sl_timed": [],
        "n_miss": [],
        "rtd": [],
        "rtdr": [],
        "exg_mu": [],
        "exg_sigma": [],
        "exg_tau": [],
    }

    for val in param_values:
        params = other_params.copy()
        params[param_name] = val

        # Run multiple simulations
        sims_te_untimed = []
        sims_pe_untimed = []
        sims_sl_untimed = []
        sims_te_timed = []
        sims_pe_timed = []
        sims_sl_timed = []
        sims_n_miss = []
        sims_rtd = []
        sims_rtdr = []
        sims_exg_mu = []
        sims_exg_sigma = []
        sims_exg_tau = []

        for sim_idx in range(n_sims):
            seed = base_seed + sim_idx * 1000 + int(val * 100)
            result = run_wcstt_simulation(params, seed)

            sims_te_untimed.append(result["summary"]["te_untimed"])
            sims_pe_untimed.append(result["summary"]["pe_untimed"])
            sims_sl_untimed.append(result["summary"]["sl_untimed"])
            sims_te_timed.append(result["summary"]["te_timed"])
            sims_pe_timed.append(result["summary"]["pe_timed"])
            sims_sl_timed.append(result["summary"]["sl_timed"])
            sims_n_miss.append(result["summary"]["n_miss_timed"])

            # RT metrics
            rtd = compute_rtd(result["rt_untimed"], result["rt_timed"])
            rtdr = compute_rtdr(result["rt_untimed"], result["rt_timed"], seed=seed)
            sims_rtd.append(rtd)
            sims_rtdr.append(rtdr)

            # Ex-Gaussian fit on combined RT
            all_rt = result["rt_untimed"] + result["rt_timed"]
            if all_rt:
                exg = fit_exgaussian(np.array(all_rt))
                if exg:
                    sims_exg_mu.append(exg["mu"])
                    sims_exg_sigma.append(exg["sigma"])
                    sims_exg_tau.append(exg["tau"])

        # Store averages (convert to plain Python float for JSON serialization)
        results["param_values"].append(float(val))
        results["te_untimed"].append(float(np.mean(sims_te_untimed)))
        results["pe_untimed"].append(float(np.mean(sims_pe_untimed)))
        results["sl_untimed"].append(float(np.mean(sims_sl_untimed)))
        results["te_timed"].append(float(np.mean(sims_te_timed)))
        results["pe_timed"].append(float(np.mean(sims_pe_timed)))
        results["sl_timed"].append(float(np.mean(sims_sl_timed)))
        results["n_miss"].append(float(np.mean(sims_n_miss)))
        results["rtd"].append(float(np.mean(sims_rtd)))
        results["rtdr"].append(float(np.mean(sims_rtdr)))

        if sims_exg_mu:
            results["exg_mu"].append(float(np.mean(sims_exg_mu)))
            results["exg_sigma"].append(float(np.mean(sims_exg_sigma)))
            results["exg_tau"].append(float(np.mean(sims_exg_tau)))
        else:
            results["exg_mu"].append(0.0)
            results["exg_sigma"].append(0.0)
            results["exg_tau"].append(0.0)

    return results


def run_all_sweeps(base_params: Optional[Dict[str, Any]] = None, n_sims: int = 5, base_seed: int = 42) -> Dict[str, Dict[str, List[float]]]:
    """
    Run parameter sweeps for all key parameters.

    Args:
        base_params: Base parameters (uses DEFAULT_PARAMS if None)
        n_sims: Number of simulations per parameter value
        base_seed: Base random seed

    Returns:
        Dict mapping parameter names to sweep results
    """
    if base_params is None:
        base_params = DEFAULT_PARAMS.copy()

    sweeps = {}

    # Utility alpha sweep
    print("Running utility_alpha sweep...")
    sweeps["utility_alpha"] = run_parameter_sweep(
        "utility_alpha",
        [0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5],
        base_params,
        n_sims=n_sims,
        base_seed=base_seed,
    )

    # Utility noise sweep
    print("Running utility_noise sweep...")
    sweeps["utility_noise"] = run_parameter_sweep(
        "utility_noise",
        [0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.25, 2.5],
        base_params,
        n_sims=n_sims,
        base_seed=base_seed,
    )

    # RT variability sweep
    print("Running rt_variability_sd sweep...")
    sweeps["rt_variability_sd"] = run_parameter_sweep(
        "rt_variability_sd",
        [0.05, 0.08, 0.10, 0.12, 0.15, 0.18, 0.20, 0.22, 0.25],
        base_params,
        n_sims=n_sims,
        base_seed=base_seed,
    )

    print("All sweeps complete!")
    return sweeps


# ============================================================================
# Main Demo
# ============================================================================

if __name__ == "__main__":
    print("=" * 70)
    print("WCSTt ACT-R Model - Demo")
    print("=" * 70)

    # Single simulation demo
    print("\nRunning single simulation with default parameters...")
    result = run_wcstt_simulation(DEFAULT_PARAMS, seed=42)

    print("\nSummary Statistics:")
    print(f"  Untimed - TE: {result['summary']['te_untimed']}, PE: {result['summary']['pe_untimed']}, SL: {result['summary']['sl_untimed']}")
    print(f"  Timed   - TE: {result['summary']['te_timed']}, PE: {result['summary']['pe_timed']}, SL: {result['summary']['sl_timed']}")
    print(f"  Misses (timed): {result['summary']['n_miss_timed']}")

    # RT analysis
    rtd = compute_rtd(result["rt_untimed"], result["rt_timed"])
    rtdr = compute_rtdr(result["rt_untimed"], result["rt_timed"])
    print(f"\n  RTD:  {rtd:.3f}")
    print(f"  RTDR: {rtdr:.3f}")

    # Ex-Gaussian fit
    all_rt = result["rt_untimed"] + result["rt_timed"]
    exg = fit_exgaussian(np.array(all_rt))
    if exg:
        print(f"\n  Ex-Gaussian: mu={exg['mu']:.3f}, sigma={exg['sigma']:.3f}, tau={exg['tau']:.3f}")

    # Quick parameter sweep demo
    print("\n" + "=" * 70)
    print("Running quick parameter sweep (n_sims=3)...")
    print("=" * 70)

    sweeps = run_all_sweeps(n_sims=3, base_seed=42)

    print("\nSweep Results Summary:")
    for param_name, sweep_data in sweeps.items():
        print(f"\n{param_name}:")
        print(f"  Values: {sweep_data['param_values']}")
        print(f"  Avg TE (timed): {sweep_data['te_timed']}")
        print(f"  Avg MISS: {sweep_data['n_miss']}")

    print("\n" + "=" * 70)
    print("Demo complete!")
    print("=" * 70)
