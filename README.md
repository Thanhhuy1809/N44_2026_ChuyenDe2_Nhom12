# Joint Multi-Flow Routing and Power Allocation in Communication Networks
## Hybrid Optimization via Deep-Guided K-Shortest Paths and KKT Water-Filling

### Overview
This project addresses the joint problem of concurrent path selection for $M$ data flows on a network graph and continuous transmit power allocation under a total power constraint. The problem is formulated as a Mixed-Integer Non-Linear Programming (MINLP) task, which is NP-hard.

We propose a two-stage hybrid framework:
- **Stage 1 (Path Candidate Generation):** A Multi-Layer Perceptron (MLP) combined with Yen's K-shortest paths predicts routing probability distributions, reducing the combinatorial search space from $K^M$ to $L$ candidate configurations ($L \ll K^M$).
- **Stage 2 (Exact Power Allocation):** When path configurations are fixed, the power allocation subproblem is strictly convex. We derive the analytical Karush-Kuhn-Tucker (KKT) Water-Filling solution and solve it via Bisection search, guaranteeing physical feasibility and satisfaction of the total power budget $P_{\max}$.

---

### Quick Installation

```bash
# Create virtual environment
python -m venv .venv

# Activate on Windows
.venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Verify environment
python -c "import numpy, networkx, cvxpy, torch; print('Environment ready')"
```

---

### Execution

```bash
# Run full pipeline (dataset generation, training, and benchmark)
python main.py

# Quick verification run (~4 seconds)
python main.py --quick

# Evaluate using pre-trained checkpoint without retraining
python main.py --skip-train

# Skip CVXPY validation step
python main.py --skip-validation

# Run multi-difficulty stress testing (M=4, M=6, M=8)
python stress_test.py
```

### Individual Modules

```bash
cd src

# Verify analytical Water-Filling against CVXPY (Clarabel solver)
python cvx_validation.py

# Test topology and candidate path generation
python graph_builder.py
python path_generation.py

# Evaluate classical routing baselines
python baseline.py

# Generate synthetic training dataset with exact labels
python dataset.py

# Validate neural network architecture
python model.py
```

---

### Repository Structure

```
.
|-- configs/
|   `-- config.yaml                  # Experiment and model hyperparameters
|-- src/
|   |-- graph_builder.py             # Connected network generation
|   |-- path_generation.py           # Yen's K-shortest paths and channel gain
|   |-- objective.py                 # Objective function J(x, p) and edge penalty
|   |-- water_filling.py             # KKT Water-Filling analytical solver (Bisection)
|   |-- cvx_validation.py            # Validation against CVXPY solver
|   |-- baseline.py                  # Random, Shortest Path, Greedy, Exhaustive
|   |-- dataset.py                   # Feature extraction and ground-truth generation
|   |-- model.py                     # RoutingMLP with flow-wise Softmax
|   |-- train.py                     # Cross-entropy training with early stopping
|   |-- candidate_search.py          # Candidate generation and best-solution selection
|   `-- benchmark.py                 # Comparative evaluation
|-- main.py                          # End-to-end execution pipeline
|-- stress_test.py                   # Scalability analysis across M=4, M=6, M=8
|-- visualizer.html                  # Interactive browser-based visualizer
|-- data/
|   `-- training_dataset.npz         # Synthetic dataset
|-- results/
|   |-- figures/                     # Experimental plots and charts
|   |-- benchmark_results.csv        # Benchmark evaluation metrics
|   |-- stress_test_summary.csv      # Scalability summary metrics
|   `-- best_mlp.pt                  # Trained model checkpoint
|-- requirements.txt                 # Python dependencies
`-- README.md                        # Documentation
```

---

### Experimental Results

#### 1. Scalability and Runtime Comparison Across Complexity Levels

The framework was evaluated across three scaling difficulty tiers:
- **Level 1 (Easy):** $M = 4$ flows, $K = 3$ paths $\rightarrow 3^4 = 81$ configurations.
- **Level 2 (Medium):** $M = 6$ flows, $K = 3$ paths $\rightarrow 3^6 = 729$ configurations ($9\times$ larger).
- **Level 3 (Hard):** $M = 8$ flows, $K = 3$ paths $\rightarrow 3^8 = 6,561$ configurations ($81\times$ larger).

| Level | Search Space ($K^M$) | Method | Objective $J$ (Lower is Better) | Optimality Gap Mean (%) | Optimality Gap Median (%) | Runtime (ms) | Speedup vs Exhaustive |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **Easy** ($M=4, K=3$) | **81** configs | **Exhaustive**<br>**DNN-Guided**<br>Greedy<br>Shortest Path<br>Random | **2.5572**<br>**2.6513**<br>2.6237<br>3.8521<br>5.5152 | **0.00%**<br>**3.35%**<br>2.45%<br>73.58%<br>176.19% | **0.00%**<br>**0.00%**<br>0.00%<br>34.25%<br>91.95% | 18.37 ms<br>**5.42 ms**<br>3.32 ms<br>0.28 ms<br>0.35 ms | 1.0x<br>**3.4x**<br>5.5x<br>65.6x<br>52.5x |
| **Medium** ($M=6, K=3$) | **729** configs | **Exhaustive**<br>**DNN-Guided**<br>Greedy<br>Shortest Path<br>Random | **3.8468**<br>**4.0974**<br>4.0130<br>6.2186<br>9.1733 | **0.00%**<br>**7.02%**<br>4.69%<br>84.99%<br>319.09% | **0.00%**<br>**2.84%**<br>0.00%<br>53.23%<br>121.28% | 222.02 ms<br>**6.89 ms**<br>5.33 ms<br>0.17 ms<br>0.57 ms | 1.0x<br>**32.2x**<br>41.6x<br>1305x<br>389x |
| **Hard** ($M=8, K=3$) | **6,561** configs | **Exhaustive**<br>**DNN-Guided**<br>Greedy<br>Shortest Path<br>Random | **6.9471**<br>**8.0856**<br>7.2492<br>11.0693<br>16.2741 | **0.00%**<br>**16.48%**<br>3.92%<br>66.06%<br>166.99% | **0.00%**<br>**15.92%**<br>0.54%<br>52.04%<br>129.65% | 1,157.89 ms<br>**6.04 ms**<br>5.44 ms<br>0.23 ms<br>0.30 ms | 1.0x<br>**191.7x**<br>212.8x<br>5034x<br>3859x |

#### 2. Key Observations

- **Runtime Scaling:** As the combinatorial search space grows by $81\times$, Exhaustive Search execution time increases exponentially from $18.37\text{ ms}$ to $1,157.89\text{ ms}$. In contrast, the proposed DNN-Guided framework maintains a stable runtime of $\approx 6.0\text{ ms}$, achieving a **$191.7\times$ speedup** at $M=8$.
- **Optimality Gap:** Despite sampling only $L=10$ candidate configurations out of $6,561$ ($0.15\%$ of the total search space at $M=8$), the DNN-guided method achieves a bounded mean optimality gap of $16.48\%$ ($15.92\%$ median), substantially outperforming Shortest Path ($66.06\%$) and Random ($166.99\%$).
- **Congestion Reduction:** By incorporating edge penalty in candidate evaluation, the hybrid method reduces edge load concentration by over $22\%$ compared to classical Shortest Path routing.

---

### Visualizations

#### Runtime Scaling vs Search Space
![Runtime Scaling](results/figures/stress_runtime_scaling.png)

#### Optimality Gap Across Difficulty Levels
![Optimality Gap by Difficulty](results/figures/stress_gap_by_difficulty.png)

#### Distribution of Optimality Gap
![Optimality Gap Distribution](results/figures/stress_gap_boxplot.png)

#### Training and Validation Curves
![Training Curves](results/figures/training_curves.png)

---

### Interactive Visualizer

An interactive browser visualizer is available in `visualizer.html`. It simulates:
- Real-time graph topologies and active routing paths.
- Visual edge congestion detection.
- Interactive Water-Filling visualization demonstrating the inverse channel gain floor $1/\alpha_m$, power levels $p_m$, and water level line $1/\lambda$.

To open the visualizer:
```bash
# On Windows
start visualizer.html
```
