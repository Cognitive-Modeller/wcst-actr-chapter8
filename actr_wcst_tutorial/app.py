"""
Flask app — Interactive ACT-R WCST Tutorial.

Serves a single-page app that lets students step through the timed
Wisconsin Card Sorting Test one trial at a time, inspecting the full
ACT-R production system trace, utility values, and card visuals at
every stage.

Run:  uv run python app.py          (port 5052)
"""

from flask import Flask, render_template, jsonify, request
from model import WCSTSession, DEFAULT_PARAMS, KEY_CARDS, PRODUCTION_NAMES

app = Flask(__name__)

# ── In-memory session (single-user educational tool) ─────────────────────────

session: WCSTSession = WCSTSession(seed=42)


# ── Routes ───────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template(
        "index.html",
        default_params=DEFAULT_PARAMS,
        key_cards=KEY_CARDS,
        production_names=PRODUCTION_NAMES,
    )


@app.route("/api/state")
def api_state():
    """Current simulation state (utilities, trial counter, etc.)."""
    return jsonify(session.get_state())


@app.route("/api/step", methods=["POST"])
def api_step():
    """Advance one trial and return the full result with trace."""
    result = session.step()
    return jsonify(result)


@app.route("/api/step_n", methods=["POST"])
def api_step_n():
    """Advance N trials (batch). Returns list of results."""
    n = request.json.get("n", 10) if request.is_json else 10
    n = min(n, session.total_trials - session.trial_num)
    results = []
    for _ in range(n):
        if session.completed:
            break
        results.append(session.step())
    return jsonify({"trials": results, "state": session.get_state()})


@app.route("/api/run_all", methods=["POST"])
def api_run_all():
    """Run remaining trials. Returns summary + final state."""
    while not session.completed:
        session.step()
    return jsonify({
        "summary": session.get_summary(),
        "state":   session.get_state(),
        "trials":  session.trials,
    })


@app.route("/api/reset", methods=["POST"])
def api_reset():
    """Reset to the beginning with optional new params / seed."""
    global session
    data = request.json or {}
    seed = data.get("seed", 42)
    params = data.get("params", DEFAULT_PARAMS.copy())
    session = WCSTSession(params=params, seed=seed)
    return jsonify(session.get_state())


@app.route("/api/summary")
def api_summary():
    """Return summary statistics for trials run so far."""
    s = session.get_summary()
    if s is None:
        return jsonify({"error": "No trials run yet"}), 404
    return jsonify(s)


@app.route("/api/trials")
def api_trials():
    """Return all trial records collected so far."""
    return jsonify(session.trials)


# ── Entry ────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("ACT-R WCST Tutorial running at http://127.0.0.1:5052")
    app.run(host="0.0.0.0", port=5052, debug=True)
