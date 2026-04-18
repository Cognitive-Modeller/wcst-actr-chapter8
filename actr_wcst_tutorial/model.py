"""
WCSTt ACT-R Model with Full Trace Capture for Educational Visualisation.

Adapted from wcst_timed_model.py — adds per-trial trace capture, utility
snapshots, and session management so a Flask front-end can step through
the task one trial at a time while showing students exactly what ACT-R
is doing internally.
"""

import io
import contextlib
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import pyactr as actr
from scipy import stats
from typing import Dict, List, Optional, Any


# ── Constants ────────────────────────────────────────────────────────────────

RULES = ["color", "shape", "number"]

# Classic WCST key cards (fixed throughout the test)
KEY_CARDS = [
    {"color": "red",    "shape": "triangle", "number": 1},
    {"color": "green",  "shape": "star",     "number": 2},
    {"color": "yellow", "shape": "cross",    "number": 3},
    {"color": "blue",   "shape": "circle",   "number": 4},
]

COLOR_LIST  = ["red", "green", "yellow", "blue"]
SHAPE_LIST  = ["triangle", "star", "cross", "circle"]
NUMBER_LIST = [1, 2, 3, 4]

DEFAULT_PARAMS = {
    "utility_noise":      1.5,
    "utility_alpha":      0.3,
    "initial_utility":    5.0,
    "correct_reward":    10.0,
    "incorrect_reward": -15.0,
    "lapse_rate":         0.04,
    "set_loss_rate":      0.02,
    "set_loss_strength":  0.5,
    "hypothesis_boost":   4.0,
    "rt_variability_sd":  0.15,
    "time_limit":         1.2,
}

PRODUCTION_NAMES = [
    "select_color", "select_shape", "select_number",
    "fb_correct", "fb_incorrect",
]

# ── Chunk-type guard ─────────────────────────────────────────────────────────

_CHUNK_TYPES_DEFINED = False


def _ensure_chunk_types():
    global _CHUNK_TYPES_DEFINED
    if not _CHUNK_TYPES_DEFINED:
        actr.chunktype("wcst_goal", "state, chosen, correct_rule")
        _CHUNK_TYPES_DEFINED = True


# ── Single trial with trace ──────────────────────────────────────────────────

def run_trial_with_trace(
    utilities: Dict[str, float],
    correct_rule: str,
    params: Dict[str, Any],
) -> Dict[str, Any]:
    """Run one ACT-R trial, capturing the full text trace and utility
    snapshots before/after the run.

    Returns dict with:
        chosen_rule, is_correct, new_utilities, pre_utilities, trace_text
    """
    _ensure_chunk_types()

    pre_utilities = {k: float(v) for k, v in utilities.items()}

    # ── build model ──────────────────────────────────────────────────────
    model = actr.ACTRModel(
        subsymbolic=True,
        utility_noise=params["utility_noise"],
        utility_learning=True,
        utility_alpha=params["utility_alpha"],
        rule_firing=0.05,
    )

    model.goal.add(actr.chunkstring(string=f"""
        isa     wcst_goal
        state   select
        chosen  None
        correct_rule {correct_rule}
    """))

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

    # ── run with trace capture ───────────────────────────────────────────
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        sim = model.simulation(trace=True)
        sim.run(max_time=2.0)
    trace_text = buf.getvalue()

    # ── extract post-run utilities ───────────────────────────────────────
    new_utilities = {}
    for name in PRODUCTION_NAMES:
        new_utilities[name] = float(model.productions[name]["utility"])

    # ── determine which rule was chosen ──────────────────────────────────
    chosen_rule = None
    for rule in RULES:
        key = f"select_{rule}"
        old_u = utilities.get(key, params["initial_utility"])
        new_u = new_utilities[key]
        if abs(new_u - old_u) > 1e-6:
            chosen_rule = rule
            break

    if chosen_rule is None:
        # fallback: highest utility
        chosen_rule = max(RULES, key=lambda r: new_utilities[f"select_{r}"])

    is_correct = chosen_rule == correct_rule

    return {
        "chosen_rule":   chosen_rule,
        "is_correct":    is_correct,
        "new_utilities": new_utilities,
        "pre_utilities": pre_utilities,
        "trace_text":    trace_text,
    }


# ── Session (interactive simulation state) ───────────────────────────────────

class WCSTSession:
    """Holds all mutable state for an interactive WCST run so a Flask
    front-end can call ``step()`` repeatedly."""

    def __init__(self, params: Optional[Dict[str, Any]] = None, seed: int = 42):
        self.params = params or DEFAULT_PARAMS.copy()
        self.seed = seed
        self.rng = np.random.RandomState(seed)
        self._reset()

    # ── public helpers ───────────────────────────────────────────────────

    @property
    def block(self) -> int:
        return self.trial_num // self.cards_per_block

    @property
    def is_timed(self) -> bool:
        return self.block % 2 == 1

    @property
    def card_in_block(self) -> int:
        return self.trial_num % self.cards_per_block

    @property
    def total_trials(self) -> int:
        return self.n_blocks * self.cards_per_block

    # ── reset ────────────────────────────────────────────────────────────

    def _reset(self):
        self.rng = np.random.RandomState(self.seed)
        init_u = self.params["initial_utility"]
        self.utilities = {f"select_{r}": init_u for r in RULES}
        self.utilities["fb_correct"] = init_u
        self.utilities["fb_incorrect"] = init_u

        self.current_rule = "color"
        self.rule_sequence = ["color", "shape", "number"]
        self.consecutive_correct = 0
        self.previous_rule: Optional[str] = None
        self.hypothesis_rules: set = set()

        self.trial_num = 0
        self.trials: List[Dict[str, Any]] = []
        self.rt_untimed: List[float] = []
        self.rt_timed: List[float] = []
        self.completed = False

        self.n_blocks = 4
        self.cards_per_block = 48

        # ex-Gaussian RT base parameters
        self.rt_mu = 0.50
        self.rt_sigma = 0.08

    def reset(self):
        self._reset()

    # ── response card generation (for visual display) ────────────────────

    def _generate_response_card(self) -> Dict[str, Any]:
        """Generate a random response card ensuring each dimension maps
        to a *different* key card (otherwise the trial is trivially
        unambiguous)."""
        while True:
            c_idx = int(self.rng.randint(0, 4))
            s_idx = int(self.rng.randint(0, 4))
            n_idx = int(self.rng.randint(0, 4))
            # require at least two dimensions point to different key cards
            if len({c_idx, s_idx, n_idx}) >= 2:
                break

        return {
            "color":  COLOR_LIST[c_idx],
            "shape":  SHAPE_LIST[s_idx],
            "number": NUMBER_LIST[n_idx],
            "match_by_color":  c_idx,
            "match_by_shape":  s_idx,
            "match_by_number": n_idx,
        }

    # ── step (run one trial) ─────────────────────────────────────────────

    def step(self) -> Dict[str, Any]:
        if self.completed:
            return {"completed": True, "trial_num": self.trial_num}

        block = self.block
        is_timed = self.is_timed
        card_in_block = self.card_in_block
        correct_rule_for_trial = self.current_rule   # snapshot BEFORE update

        response_card = self._generate_response_card()

        is_lapse = bool(self.rng.rand() < self.params["lapse_rate"])
        pre_utilities = {k: float(v) for k, v in self.utilities.items()}

        trace_text = ""
        hypothesis_active = list(self.hypothesis_rules)

        if is_lapse:
            chosen = str(self.rng.choice(RULES))
            base_rt = float(self.rt_mu + self.rng.exponential(0.3))
            post_utilities = pre_utilities.copy()
            production_fired = f"select_{chosen}"
            lapse_note = "LAPSE — random selection (bypasses ACT-R)"
        else:
            # hypothesis boost
            if self.hypothesis_rules:
                temp_utilities = self.utilities.copy()
                for rule in self.hypothesis_rules:
                    temp_utilities[f"select_{rule}"] += self.params["hypothesis_boost"]
            else:
                temp_utilities = self.utilities

            result = run_trial_with_trace(
                temp_utilities, correct_rule_for_trial, self.params
            )
            chosen = result["chosen_rule"]
            trace_text = result["trace_text"]
            self.utilities = result["new_utilities"]
            post_utilities = {k: float(v) for k, v in result["new_utilities"].items()}
            production_fired = f"select_{chosen}"
            lapse_note = None

            # generate RT (ex-Gaussian)
            gaussian_part = float(self.rng.normal(self.rt_mu, self.rt_sigma))
            exponential_part = float(self.rng.exponential(self.params["rt_variability_sd"]))
            base_rt = max(0.2, gaussian_part + exponential_part)

        is_correct = chosen == correct_rule_for_trial

        # miss?
        is_miss = False
        if is_timed and base_rt > self.params["time_limit"]:
            is_miss = True
            is_correct = False

        # perseverative?
        is_perseverative = (
            not is_correct
            and self.previous_rule is not None
            and chosen == self.previous_rule
        )

        # record RT
        if not is_miss:
            (self.rt_timed if is_timed else self.rt_untimed).append(base_rt)

        # update cognitive state
        rule_switched = False
        new_rule = None

        if not is_correct:
            self.hypothesis_rules = set(RULES) - {chosen}
            self.consecutive_correct = 0
        else:
            self.hypothesis_rules = set()
            self.consecutive_correct += 1
            if self.consecutive_correct >= 10:
                self.previous_rule = self.current_rule
                idx = self.rule_sequence.index(self.current_rule)
                self.current_rule = self.rule_sequence[(idx + 1) % 3]
                self.consecutive_correct = 0
                rule_switched = True
                new_rule = self.current_rule
                # set-loss decay
                if self.rng.rand() < self.params["set_loss_rate"]:
                    self.utilities[f"select_{self.previous_rule}"] *= (
                        1 - self.params["set_loss_strength"]
                    )

        # determine which key card the model chose and which was correct
        chosen_card_idx = response_card[f"match_by_{chosen}"]
        correct_card_idx = response_card[f"match_by_{correct_rule_for_trial}"]

        reward = (
            self.params["correct_reward"]
            if is_correct
            else self.params["incorrect_reward"]
        )

        trial_result = {
            "trial_num":           self.trial_num,
            "block":               block,
            "block_label":         f"Block {block+1} ({'Timed' if is_timed else 'Untimed'})",
            "card_in_block":       card_in_block,
            "is_timed":            is_timed,
            "correct_rule":        correct_rule_for_trial,
            "chosen_rule":         chosen,
            "is_correct":          is_correct,
            "is_miss":             is_miss,
            "is_perseverative":    is_perseverative,
            "is_lapse":            is_lapse,
            "lapse_note":          lapse_note,
            "rt":                  round(base_rt, 4),
            "time_limit":          self.params["time_limit"] if is_timed else None,
            "pre_utilities":       pre_utilities,
            "post_utilities":      post_utilities,
            "trace_text":          trace_text,
            "production_fired":    production_fired,
            "response_card":       response_card,
            "chosen_card_idx":     chosen_card_idx,
            "correct_card_idx":    correct_card_idx,
            "rule_switched":       rule_switched,
            "new_rule":            new_rule,
            "consecutive_correct": self.consecutive_correct,
            "hypothesis_rules":    hypothesis_active,
            "reward":              reward,
            "completed":           False,
        }

        self.trials.append(trial_result)
        self.trial_num += 1
        if self.trial_num >= self.total_trials:
            self.completed = True

        return trial_result

    # ── summary statistics ───────────────────────────────────────────────

    def get_summary(self) -> Optional[Dict[str, Any]]:
        if not self.trials:
            return None

        untimed = [t for t in self.trials if not t["is_timed"]]
        timed   = [t for t in self.trials if t["is_timed"]]

        def _count(trials):
            te = sum(1 for t in trials if not t["is_correct"])
            pe = sum(1 for t in trials if t.get("is_perseverative"))
            sl, streak = 0, 0
            for t in trials:
                if t["is_correct"]:
                    streak += 1
                else:
                    if streak >= 5:
                        sl += 1
                    streak = 0
            return te, pe, sl

        te_u, pe_u, sl_u = _count(untimed)
        te_t, pe_t, sl_t = _count(timed)
        n_miss = sum(1 for t in timed if t["is_miss"])

        def _fit_exg(rts):
            if len(rts) < 10:
                return None
            try:
                arr = np.array(rts)
                K, loc, scale = stats.exponnorm.fit(arr)
                return {
                    "mu":    round(float(loc), 4),
                    "sigma": round(float(scale), 4),
                    "tau":   round(float(K * scale), 4),
                }
            except Exception:
                return None

        med_u = float(np.median(self.rt_untimed)) if self.rt_untimed else 0
        med_t = float(np.median(self.rt_timed))   if self.rt_timed   else 0
        rtd   = round(med_u - med_t, 4) if self.rt_untimed and self.rt_timed else 0

        return {
            "te_untimed": te_u, "pe_untimed": pe_u, "sl_untimed": sl_u,
            "te_timed":   te_t, "pe_timed":   pe_t, "sl_timed":   sl_t,
            "n_miss":     n_miss,
            "rtd":        rtd,
            "median_rt_untimed": round(med_u, 4),
            "median_rt_timed":   round(med_t, 4),
            "exg_untimed": _fit_exg(self.rt_untimed),
            "exg_timed":   _fit_exg(self.rt_timed),
            "total_trials":  len(self.trials),
            "total_correct": sum(1 for t in self.trials if t["is_correct"]),
        }

    # ── serialisable state snapshot ──────────────────────────────────────

    def get_state(self) -> Dict[str, Any]:
        return {
            "trial_num":           self.trial_num,
            "total_trials":        self.total_trials,
            "block":               self.block if self.trial_num < self.total_trials else self.n_blocks - 1,
            "is_timed":            self.is_timed if self.trial_num < self.total_trials else False,
            "current_rule":        self.current_rule,
            "consecutive_correct": self.consecutive_correct,
            "completed":           self.completed,
            "utilities":           {k: float(v) for k, v in self.utilities.items()},
            "hypothesis_rules":    list(self.hypothesis_rules),
            "params":              self.params,
        }
