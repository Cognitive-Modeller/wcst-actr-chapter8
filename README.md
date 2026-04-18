# ACT-R Computational Model of the Timed Wisconsin Card Sorting Test (WCSTt)

### Replication of Chapter 8 -- Andrea Caso's PhD Thesis

A complete computational replication of the timed Wisconsin Card Sorting Test (WCSTt) paradigm using the **ACT-R cognitive architecture** (via [pyactr](https://github.com/jakdot/pyactr)). This repository contains three complementary components: an **interactive tutorial webapp**, a **research replication webapp**, and a **self-contained Jupyter notebook**.

---

## Interactive ACT-R WCST Tutorial

A three-panel educational webapp that lets you step through the WCSTt one trial at a time, inspecting production utilities, the pyactr trace, card visuals, and the reinforcement learning equation at every stage.

<p align="center">
  <img src="screenshots/actr_wcst_tutorial.png" alt="ACT-R WCST Tutorial" width="100%"/>
</p>

**Features:**
- Step-by-step trial execution with full ACT-R trace output
- Live utility bar charts and utility trace plot over time
- Visual card matching (key cards, response card, correct/incorrect highlighting)
- Built-in WCST walkthrough introduction for students
- Configurable random seed and parameter reset
- Summary overlay with ex-Gaussian RT fit statistics

```bash
cd actr_wcst_tutorial
uv sync && uv run python app.py
# Open http://localhost:5052
```

---

## Chapter 8 Replication Report

A publication-style webapp that presents the full computational replication: empirical findings from the thesis, ACT-R model architecture, parameter sweeps across three key parameters, and comparison of model predictions with empirical correlations.

<p align="center">
  <img src="screenshots/wcst_adhd_replication.png" alt="Chapter 8 Replication Report" width="100%"/>
</p>

**Features:**
- Inline SVG charts for parameter sweep results (utility_alpha, utility_noise, rt_variability_sd)
- Side-by-side empirical vs. model prediction tables
- Background analysis runner with progress bar
- Results cached to `results.json` for instant reloads
- Full discussion of dual-process impulsivity account

```bash
cd wcst_adhd_replication
uv sync && uv run python app.py
# Open http://localhost:5051
```

---

## Jupyter Notebook

A self-contained, Colab-ready notebook covering the entire pipeline from single-trial ACT-R execution through population simulation and parameter sweeps, with publication-quality matplotlib figures.

<p align="center">
  <img src="screenshots/notebook_plot_1.png" alt="Notebook - Single Subject Analysis" width="85%"/>
</p>

<details>
<summary><strong>More notebook plots</strong></summary>

<p align="center">
  <img src="screenshots/notebook_plot_2.png" alt="Notebook - Population Correlations" width="85%"/>
</p>
<p align="center">
  <img src="screenshots/notebook_plot_3.png" alt="Notebook - Parameter Sweeps" width="85%"/>
</p>

</details>

**Notebook sections:**

| # | Section | Content |
|---|---------|---------|
| 1 | Setup & Imports | pyactr, numpy, scipy, matplotlib |
| 2 | Constants & Empirical Data | WCST task structure, Chapter 8 correlations |
| 3 | ACT-R Model Architecture | Chunk types, productions, single-trial runner with trace |
| 4 | Full WCSTt Simulation | 4 blocks x 48 trials, lapse/hypothesis/set-loss mechanisms |
| 5 | RT Analysis | Ex-Gaussian fitting, RTD, RTDR (bootstrapped) |
| 6 | Single-Subject Visualisation | 2x2 diagnostic panel |
| 7 | Population Simulation | N=60 subjects with parameter variation |
| 8 | Parameter Sweeps | Systematic exploration of 3 key parameters |
| 9 | Empirical Comparison | Model predictions vs. Chapter 8 findings |

---

## Background

### The WCSTt Paradigm

The Wisconsin Card Sorting Test is a neuropsychological assessment of **executive function**. Participants sort cards by a hidden rule (colour, shape, or number) and learn from feedback. After 10 consecutive correct responses, the rule switches without warning.

The **timed variant (WCSTt)** alternates blocks:

| Block | Condition | Trials | Time Limit |
|-------|-----------|--------|------------|
| 1 | Untimed | 48 | None |
| 2 | **Timed** | 48 | **1.2 s** |
| 3 | Untimed | 48 | None |
| 4 | **Timed** | 48 | **1.2 s** |

### Key Empirical Findings (Chapter 8)

**Impulsivity** (not inattention) predicted performance under time pressure:

| Measure | CAARS Subscale | tau_b | BF10 | Evidence |
|---------|---------------|-------|------|----------|
| MISS | Impulsivity | 0.274 | 12.2 | **Strong** |
| Ex-Gaussian tau | Impulsivity | 0.312 | 19.5 | **Very strong** |
| RTDR | Impulsivity | 0.237 | 4.5 | Moderate |
| MISS | Inattention | 0.178 | 1.2 | Anecdotal |

### The ACT-R Model

Five production rules compete via **utility-based conflict resolution**:

```
select_color    IF goal.state = select  THEN goal.chosen = color
select_shape    IF goal.state = select  THEN goal.chosen = shape
select_number   IF goal.state = select  THEN goal.chosen = number
fb_correct      IF chosen = correct     THEN done  (reward = +10)
fb_incorrect    IF chosen != correct    THEN done  (reward = -15)
```

Utility learning: **U(n+1) = U(n) + alpha * [R - U(n)]**

Three parameters map to impulsivity constructs:

| Parameter | Symbol | Role |
|-----------|--------|------|
| `utility_alpha` | epsilon_str | Learning rate -- faster adaptation but more volatile |
| `utility_noise` | 1/o_ext | Selection noise -- more stochastic choices |
| `rt_variability_sd` | sigma_theta | Motor timing variability (ex-Gaussian tau) |

---

## Repository Structure

```
.
├── README.md
├── screenshots/                      # README images
│   ├── actr_wcst_tutorial.png
│   ├── wcst_adhd_replication.png
│   ├── notebook_plot_1.png
│   ├── notebook_plot_2.png
│   └── notebook_plot_3.png
│
├── actr_wcst_tutorial/               # Interactive tutorial webapp (port 5052)
│   ├── app.py                        # Flask routes
│   ├── model.py                      # ACT-R session with trace capture
│   ├── templates/index.html          # 3-panel UI
│   ├── pyproject.toml
│   └── wcst_actr_model.ipynb         # Jupyter notebook
│
├── wcst_adhd_replication/            # Research report webapp (port 5051)
│   ├── app.py                        # Flask routes + background analysis
│   ├── wcst_timed_model.py           # Core model + parameter sweeps
│   ├── templates/index.html          # Publication-style report
│   ├── results.json                  # Cached sweep results
│   └── pyproject.toml
│
└── cognitive_digital_twin/           # Experimental: neural network twin
    ├── digital_twin.py               # Transformer-based cognitive twin
    ├── train.py                      # Training loop
    ├── inference.py                  # Inference pipeline
    ├── simulator.py                  # ACT-R simulation data generator
    ├── visualize.py                  # Visualization utilities
    └── pyproject.toml
```

---

## Quick Start

**Requirements:** Python 3.10+, [uv](https://docs.astral.sh/uv/)

```bash
# Clone
git clone https://github.com/Cognitive-Modeller/wcst-actr-chapter8.git
cd wcst-actr-chapter8

# Run the interactive tutorial
cd actr_wcst_tutorial
uv sync
uv run python app.py          # http://localhost:5052

# Run the replication report
cd ../wcst_adhd_replication
uv sync
uv run python app.py          # http://localhost:5051

# Or open the notebook
cd ../actr_wcst_tutorial
jupyter notebook wcst_actr_model.ipynb
```

---

## References

- Anderson, J. R. (2007). *How can the human mind occur in the physical universe?* Oxford University Press.
- Caso, A. (2023). *Computational models of executive function and ADHD* (Doctoral dissertation).
- Grant, D. A. & Berg, E. (1948). A behavioral analysis of degree of reinforcement and ease of shifting. *J. Exp. Psychol., 38*(4), 404--411.
- Heathcote, A., Popiel, S. J., & Mewhort, D. J. (1991). Analysis of response time distributions. *Psychological Bulletin, 109*(2), 340--347.

---

## License

This code is provided for academic and educational purposes. The empirical data referenced is from Andrea Caso's PhD thesis (Chapter 8).
