"""
Flask app for WCSTt (timed Wisconsin Card Sorting Test) model visualization.
Based on PhD thesis Chapter 8.
"""

import os
import json
import threading
from flask import Flask, render_template, jsonify, request

from wcst_timed_model import (
    run_all_sweeps,
    run_wcstt_simulation,
    fit_exgaussian,
    compute_rtd,
    compute_rtdr,
    DEFAULT_PARAMS,
    CHAPTER8_EMPIRICAL,
)

app = Flask(__name__)

# Global state for analysis
analysis_state = {
    'running': False,
    'progress': 0,
    'message': 'Ready',
    'error': None
}

results_cache = None


def _make_serializable(obj):
    """Convert numpy types to Python native for JSON serialization."""
    import numpy as np
    if isinstance(obj, dict):
        return {k: _make_serializable(v) for k, v in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return [_make_serializable(item) for item in obj]
    elif isinstance(obj, (np.integer,)):
        return int(obj)
    elif isinstance(obj, (np.floating,)):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj


RESULTS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results.json')


def load_results():
    """Load results from JSON file if it exists."""
    if os.path.exists(RESULTS_PATH):
        with open(RESULTS_PATH, 'r') as f:
            return json.load(f)
    return None


def save_results(results):
    """Save results to JSON file."""
    serializable_results = _make_serializable(results)
    with open(RESULTS_PATH, 'w') as f:
        json.dump(serializable_results, f, indent=2)
    return serializable_results


def run_analysis_background():
    """Background thread to run the full analysis."""
    global analysis_state, results_cache

    try:
        analysis_state['running'] = True
        analysis_state['progress'] = 0
        analysis_state['message'] = 'Starting parameter sweeps...'
        analysis_state['error'] = None

        # Run parameter sweeps
        analysis_state['progress'] = 10
        sweeps = run_all_sweeps(base_params=None, n_sims=5, base_seed=42)

        analysis_state['progress'] = 50
        analysis_state['message'] = 'Running single simulation...'

        # Run single simulation with default parameters
        sim_result = run_wcstt_simulation(DEFAULT_PARAMS, seed=42)

        analysis_state['progress'] = 70
        analysis_state['message'] = 'Computing statistics...'

        # Use RT lists directly from model output
        untimed_rts = sim_result['rt_untimed']
        timed_rts = sim_result['rt_timed']

        # Compute RTD and RTDR
        rtd = compute_rtd(untimed_rts, timed_rts)
        rtdr = compute_rtdr(untimed_rts, timed_rts)

        # Fit ex-Gaussian distributions
        import numpy as np
        exgaussian_untimed = fit_exgaussian(np.array(untimed_rts)) if untimed_rts else None
        exgaussian_timed = fit_exgaussian(np.array(timed_rts)) if timed_rts else None

        analysis_state['progress'] = 90
        analysis_state['message'] = 'Saving results...'

        # Count misses from summary
        n_miss = sim_result['n_miss']

        # Build results structure
        results = {
            'sweeps': sweeps,
            'single_sim': {
                'summary': sim_result['summary'],
                'n_miss': n_miss,
                'rtd': rtd,
                'rtdr': rtdr,
                'exgaussian_untimed': exgaussian_untimed,
                'exgaussian_timed': exgaussian_timed,
            },
            'empirical': CHAPTER8_EMPIRICAL,
            'default_params': DEFAULT_PARAMS,
        }

        # Save to file and cache
        results_cache = save_results(results)

        analysis_state['progress'] = 100
        analysis_state['message'] = 'Analysis complete!'
        analysis_state['running'] = False

    except Exception as e:
        analysis_state['running'] = False
        analysis_state['error'] = str(e)
        analysis_state['message'] = f'Error: {str(e)}'
        analysis_state['progress'] = 0


@app.route('/')
def index():
    """Serve the main HTML report."""
    global results_cache

    # Load cached results if available
    if results_cache is None:
        results_cache = load_results()

    # Prepare data for template
    results = results_cache if results_cache else {}
    empirical = CHAPTER8_EMPIRICAL
    default_params = DEFAULT_PARAMS

    return render_template(
        'index.html',
        results=results,
        empirical=empirical,
        default_params=default_params
    )


@app.route('/api/run_analysis', methods=['POST'])
def run_analysis():
    """Start background analysis thread."""
    global analysis_state

    if analysis_state['running']:
        return jsonify({'error': 'Analysis already running'}), 400

    # Start background thread
    thread = threading.Thread(target=run_analysis_background)
    thread.daemon = True
    thread.start()

    return jsonify({'message': 'Analysis started'})


@app.route('/api/status', methods=['GET'])
def get_status():
    """Return current analysis state."""
    return jsonify(analysis_state)


@app.route('/api/results', methods=['GET'])
def get_results():
    """Return saved results."""
    global results_cache

    if results_cache is None:
        results_cache = load_results()

    if results_cache is None:
        return jsonify({'error': 'No results available'}), 404

    return jsonify(results_cache)


if __name__ == '__main__':
    # Load results on startup
    results_cache = load_results()

    print("Starting Flask app on http://localhost:5051")
    print("Access the Chapter 8 WCST-ADHD replication at: http://localhost:5051")

    # Run app
    app.run(host='0.0.0.0', port=5051, debug=True)
