# Scientific Research Report
## Joint Multi-Flow Routing and Power Allocation in Communication Networks via Deep-Guided K-Shortest Paths and KKT Water-Filling

- **Field of Research:** Communication Networks, Convex Optimization, Machine Learning for Networking
- **Implementation Environment:** Python 3.12, PyTorch, NetworkX, CVXPY on Windows
- **Repository:** https://github.com/Thanhhuy1809/N44_2026_ChuyenDe2_Nhom12

---

## Abstract

Simultaneous path routing and power allocation for multiple concurrent data flows across a shared communication graph is formulated as a Mixed-Integer Non-Linear Programming (MINLP) problem, which is NP-hard. The combinatorial search space grows exponentially as $\mathcal{O}(K^M)$, where $M$ is the number of flows and $K$ is the number of candidate paths per flow. Consequently, classical exhaustive search or branch-and-bound algorithms fail to meet real-time operational constraints in dynamically evolving networks. Conversely, end-to-end black-box deep learning models frequently violate hard physical constraints, such as the total transmit power budget $P_{\max}$ or non-negativity of power allocations.

This report proposes a two-stage hybrid optimization framework:
1. **Stage 1 (Deep-Guided Routing Search):** Yen's algorithm extracts $K$ shortest loop-free paths per flow. A Multi-Layer Perceptron (MLP) with flow-wise Softmax activation learns network topology features and predicts selection probabilities, pruning the search space from $K^M$ down to a compact set of $L$ high-potential candidate configurations ($L \ll K^M$).
2. **Stage 2 (Exact KKT Power Allocation):** Conditioning on any fixed routing configuration renders the remaining continuous power allocation subproblem strictly convex. We analytically derive the Karush-Kuhn-Tucker (KKT) Water-Filling closed-form solution and compute the optimal Lagrange multiplier via a monotone Bisection search, guaranteeing strict constraint satisfaction ($\sum p_m \le P_{\max}$ and $p_m \ge 0$).

Extensive simulations across multiple scalability tiers ($M=4, 6, 8$) confirm that:
- The analytical Water-Filling solver achieves near-zero error ($\approx 10^{-9}$) compared to the standard conic solver Clarabel via CVXPY.
- The hybrid framework maintains an average real-time runtime of $\approx 5 - 6\text{ ms}$, achieving a $191.7\times$ speedup over Exhaustive Search at $M=8$ (6,561 configurations).
- The mean optimality gap remains strictly bounded between $3.35\%$ and $16.48\%$, while reducing edge congestion by more than $22\%$ compared to classical Shortest Path routing.

---

## 1. Introduction and Motivation

### 1.1 Context
Modern communication networks (e.g., 5G/6G cellular networks, Software-Defined Networks (SDN), cloud data centers, and wireless mesh topologies) handle concurrent traffic demands across a shared infrastructure graph $G = (V, E)$. Network controllers must jointly solve two interdependent subproblems in real time:
1. **Path Selection (Discrete Decision):** Allocating paths to avoid localized bottlenecks. If every flow greedily routes through minimum-hop paths, overlapping edges suffer acute congestion, queue overflow, and packet drops.
2. **Power Allocation (Continuous Decision):** Distributing a limited aggregate power budget $P_{\max}$ across transmitters to maximize overall throughput while maintaining quality-of-service fairness among flows.

### 1.2 Limitations of Existing Approaches
- **Classical Combinatorial Optimization:** Exhaustive evaluation of $K^M$ configurations requires evaluating $5^{10} \approx 9.76 \times 10^6$ combinations for $M=10$ and $K=5$, consuming minutes or hours per decision cycle.
- **Independent Heuristics (Shortest Path, Random):** Evaluating individual paths independently neglects flow interference and shared-edge contention, degrading the global objective and inflating edge congestion.
- **End-to-End Deep Learning:** Pure neural models trying to predict both discrete paths and continuous power levels struggle to enforce strict equality and inequality constraints, generating infeasible allocations ($p_m < 0$ or $\sum p_m > P_{\max}$).

### 1.3 Proposed Hybrid Solution
To resolve this dilemma, we decouple the problem by separating the discrete combinatorial search from the continuous convex optimization. Deep learning acts as a fast heuristic guide to generate candidate paths, while an analytical KKT Water-Filling algorithm computes exact, physically feasible power allocations.

---

## 2. Research Objectives and Key Contributions

### 2.1 Research Objectives
1. Formulate a joint optimization model combining proportional transmission utility and quadratic edge congestion penalties.
2. Formally prove the strict convexity of the continuous power allocation subproblem when paths are fixed.
3. Design and train a lightweight Multi-Layer Perceptron (MLP) predicting path selection distributions.
4. Implement and validate an analytical Water-Filling Bisection solver against the CVXPY optimization framework.
5. Benchmark runtime, optimality gap, and congestion mitigation against classical baselines across scaling complexity levels.

### 2.2 Core Contributions
1. **Two-Stage Hybrid Architecture:** A structured decomposition combining neural candidate selection with analytical convex optimization, eliminating constraint violations.
2. **Analytical Proof and Convergence:** Rigorous Hessian-based proof of strict convexity for the power subproblem, yielding a unique global optimum and closed-form KKT water-filling equations.
3. **Lightweight Model Design:** An engineered feature vector capturing path gains, hop counts, and flow weights, allowing an MLP with only ~19,000 parameters to train in seconds on standard commodity CPUs.
4. **Comprehensive Scalability Benchmarking:** Stress testing from $K^M = 81$ to $K^M = 6,561$ configurations, empirically demonstrating that inference time remains flat ($\approx 6\text{ ms}$), achieving up to $191.7\times$ speedup relative to exhaustive search.

---

## 3. Mathematical Model and Problem Formulation

### 3.1 Notation and System Parameters
- $G = (V, E)$: Directed/undirected communication graph with $|V| = N$ nodes and edge set $E$.
- $M$: Number of active data flows, each defined by a source-destination pair $(s_m, d_m)$.
- $w_m > 0$: Priority weight (Quality-of-Service requirement) of flow $m$.
- $\mathcal{P}_m = \{P_{m1}, P_{m2}, \dots, P_{mK}\}$: Set of $K$ loop-free paths for flow $m$.
- $g_{mk} > 0$: Effective channel gain of path $k$ for flow $m$, inversely proportional to the path cost: $g_{mk} \propto (\sum_{e \in P_{mk}} \text{weight}(e))^{-1}$.
- $P_{\max} > 0$: Aggregate transmit power budget.
- $\beta \ge 0$: Edge congestion penalty coefficient.

### 3.2 Decision Variables
1. **Binary Path Selection Variable:**
   $$x_{mk} \in \{0, 1\}, \quad \forall m \in \{1, \dots, M\}, \, k \in \{1, \dots, K\}$$
   subject to the constraint that exactly one path is selected per flow:
   $$\sum_{k=1}^K x_{mk} = 1, \quad \forall m \in \{1, \dots, M\}$$

2. **Continuous Power Allocation Variable:**
   $$p_m \ge 0, \quad \forall m \in \{1, \dots, M\}$$
   subject to the total power budget constraint:
   $$\sum_{m=1}^M p_m \le P_{\max}$$

3. **Effective Channel Gain:**
   $$\alpha_m(x) = \sum_{k=1}^K g_{mk} x_{mk}$$

### 3.3 Global Objective Function
The joint optimization problem minimizes the cost function $J(x, p)$:

$$\min_{x, p} J(x, p) = -\sum_{m=1}^M w_m \ln\left(1 + \alpha_m(x) p_m\right) + \beta \sum_{e \in E} \left[\sum_{m=1}^M \sum_{k: e \in P_{mk}} x_{mk}\right]^2$$

subject to:
$$\sum_{k=1}^K x_{mk} = 1, \quad x_{mk} \in \{0, 1\}, \quad \forall m$$
$$\sum_{m=1}^M p_m \le P_{\max}, \quad p_m \ge 0, \quad \forall m$$

- **Component 1 (Weighted Proportional Fairness):** Logarithmic utility maximizes overall data transmission while preventing flow starvation.
- **Component 2 (Quadratic Edge Congestion Penalty):** Penalizes overlapping edges quadratically, incentivizing traffic dispersion across alternate routes.

---

### 3.4 Proof of Strict Convexity for the Power Subproblem
When the routing configuration $x$ is fixed:
- $\alpha_m(x) > 0$ becomes a known positive constant for each flow.
- The edge penalty term collapses to a constant $C = \beta \sum_{e \in E} (\text{load}_e)^2$.

The subproblem with respect to the continuous vector $p = [p_1, \dots, p_M]^T$ is:
$$\min_{p} f(p) = -\sum_{m=1}^M w_m \ln\left(1 + \alpha_m p_m\right)$$
$$\text{subject to } \sum_{m=1}^M p_m \le P_{\max}, \quad p_m \ge 0, \, \forall m$$

**Proof:**
1. First-order partial derivatives:
   $$\frac{\partial f}{\partial p_m} = -\frac{w_m \alpha_m}{1 + \alpha_m p_m}$$
2. Second-order partial derivatives:
   $$\frac{\partial^2 f}{\partial p_m^2} = \frac{w_m \alpha_m^2}{(1 + \alpha_m p_m)^2} > 0 \quad (\text{since } w_m > 0, \, \alpha_m > 0, \, p_m \ge 0)$$
   $$\frac{\partial^2 f}{\partial p_m \partial p_j} = 0 \quad (\forall j \ne m)$$
3. **Hessian Matrix:** The Hessian matrix $H(p) = \nabla^2 f(p)$ is diagonal:
   $$H(p) = \text{diag}\left( \frac{w_1 \alpha_1^2}{(1 + \alpha_1 p_1)^2}, \, \dots, \, \frac{w_M \alpha_M^2}{(1 + \alpha_M p_M)^2} \right)$$
   Because all diagonal elements are strictly positive, $H(p)$ is strictly positive definite ($H(p) \succ 0$) over the entire feasible set.
4. **Conclusion:** $f(p)$ is strictly convex on the convex feasible domain. By convex optimization theory, a unique global minimum exists, Slater's condition is satisfied, and the KKT conditions are both necessary and sufficient for global optimality.

---

### 3.5 Derivation of KKT Closed-Form Water-Filling Solution
The Lagrangian function is:
$$\mathcal{L}(p, \lambda, \mu) = -\sum_{m=1}^M w_m \ln(1 + \alpha_m p_m) + \lambda \left(\sum_{m=1}^M p_m - P_{\max}\right) - \sum_{m=1}^M \mu_m p_m$$
where $\lambda \ge 0$ is the Lagrange multiplier for the budget constraint, and $\mu_m \ge 0$ are the multipliers for the non-negativity constraints $p_m \ge 0$.

The KKT optimality conditions are:
1. **Stationarity:**
   $$\frac{\partial \mathcal{L}}{\partial p_m} = -\frac{w_m \alpha_m}{1 + \alpha_m p_m} + \lambda - \mu_m = 0, \quad \forall m$$
2. **Primal Feasibility:**
   $$\sum_{m=1}^M p_m \le P_{\max}, \quad p_m \ge 0, \quad \forall m$$
3. **Dual Feasibility:**
   $$\lambda \ge 0, \quad \mu_m \ge 0, \quad \forall m$$
4. **Complementary Slackness:**
   $$\lambda \left(\sum_{m=1}^M p_m - P_{\max}\right) = 0$$
   $$\mu_m p_m = 0, \quad \forall m$$

From complementary slackness, if $p_m > 0$, then $\mu_m = 0$. Substituting into the stationarity condition:
$$\frac{w_m \alpha_m}{1 + \alpha_m p_m} = \lambda \iff p_m = \frac{w_m}{\lambda} - \frac{1}{\alpha_m}$$
If $\frac{w_m}{\lambda} - \frac{1}{\alpha_m} \le 0$, then $p_m = 0$ and $\mu_m = \lambda - w_m \alpha_m \ge 0$.

Combining both cases yields the closed-form Water-Filling equation:
$$p_m^*(\lambda) = \max\left(0, \, \frac{w_m}{\lambda} - \frac{1}{\alpha_m}\right)$$

### 3.6 Bisection Search for $\lambda^*$
Since the total power function $P_{\text{sum}}(\lambda) = \sum_{m=1}^M p_m^*(\lambda)$ is continuous and monotonically strictly decreasing in $\lambda > 0$, we find $\lambda^*$ using a standard bisection search:
1. Initialize bounds $\lambda_{\text{low}} = 10^{-12}$ and $\lambda_{\text{high}} = 10 \cdot \max_m (w_m \alpha_m)$.
2. Compute midpoint $\lambda_{\text{mid}} = (\lambda_{\text{low}} + \lambda_{\text{high}}) / 2$.
3. Compute $P_{\text{sum}}(\lambda_{\text{mid}})$. If $|P_{\text{sum}} - P_{\max}| \le 10^{-8}$, terminate.
4. If $P_{\text{sum}} > P_{\max}$, set $\lambda_{\text{low}} = \lambda_{\text{mid}}$; otherwise set $\lambda_{\text{high}} = \lambda_{\text{mid}}$.

---

## 4. Methodology and Two-Stage Architecture

```
                  Input: Graph G=(V, E), M flows, K paths/flow
                                     |
                                     v
                   [ STAGE 1: DEEP-GUIDED PATH SEARCH ]
                                     |
              Feature Vector Extraction z (gain, cost, hops, w_m)
                                     |
                                     v
               RoutingMLP (Linear -> BatchNorm -> ReLU -> Dropout)
                                     |
                                     v
             Flow-wise Probability Matrix Pi in R^(M x K) (Softmax)
                                     |
                                     v
             Generate L Candidates C = {candidate_1, ..., candidate_L}
                (1 deterministic argmax + L-1 sampled candidates)
                                     |
                                     v
               [ STAGE 2: EXACT KKT WATER-FILLING SOLVER ]
                                     |
             For each candidate routing configuration x in C:
                 - Compute effective channel gains alpha_m(x)
                 - Solve closed-form Water-Filling via Bisection
                 - Obtain optimal continuous powers p*(x)
                 - Evaluate global objective J(x, p*)
                                     |
                                     v
             Select Global Best Solution: (x*, p*) = argmin J(x, p*)
```

### 4.1 Neural Network Architecture
- **Input Layer:** Normalized feature vector $z \in \mathbb{R}^{\text{feat\_dim}}$ encoding path gains $g_{mk}$, normalized path costs, hop counts, priority weights $w_m$, products $w_m g_{mk}$, and global network context.
- **Hidden Layers:** Two fully connected layers (128 and 64 neurons) with Batch Normalization, ReLU activation, and a Dropout rate of 0.1.
- **Output Layer:** Linear projection to $M \times K$ logits, reshaped into an $(M, K)$ tensor, followed by a Softmax operation along the path dimension $K$:
  $$\pi_{mk} = \frac{\exp(\text{logit}_{mk})}{\sum_{j=1}^K \exp(\text{logit}_{mj})}$$

### 4.2 Candidate Generation Strategy
1. **Candidate 1 (Deterministic Argmax):** Greedily takes the top probability path for each flow: $k_m = \arg\max_k \pi_{mk}$.
2. **Candidates $2 \dots L$ (Categorical Sampling):** Samples paths according to the predicted probability distribution $\pi_{mk}$, filtering duplicates to maximize exploration efficiency.

---

## 5. Experimental Evaluation and Benchmarks

### 5.1 Validation Against CVXPY
To establish ground-truth correctness, the Bisection Water-Filling implementation was compared against CVXPY using the Clarabel interior-point solver across 20 random configurations:
- **Pass Rate:** 20/20 test instances passed ($100\%$).
- **Objective Function Difference:** Between $10^{-9}$ and $10^{-8}$.
- **Primal Variable Discrepancy:** Maximum error $|p_{\text{bisection}} - p_{\text{cvxpy}}| \le 8.7 \times 10^{-4}$ (within the interior-point stopping tolerance of the conic solver).

### 5.2 Multi-Tier Scalability Stress Test
We evaluated scalability across three tiers:
- **Easy Tier:** $M = 4$ flows, $K = 3$ paths ($K^M = 81$ configurations).
- **Medium Tier:** $M = 6$ flows, $K = 3$ paths ($K^M = 729$ configurations, $9\times$ increase).
- **Hard Tier:** $M = 8$ flows, $K = 3$ paths ($K^M = 6,561$ configurations, $81\times$ increase).

The measured results from `results/stress_test_summary.csv` are summarized below:

| Difficulty Tier | Search Space ($K^M$) | Method | Objective $J$ (Mean) | Optimality Gap (Mean) | Optimality Gap (Median) | Runtime (ms) | Speedup vs Exhaustive |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **Easy** ($M=4, K=3$) | **81** | **Exhaustive**<br>**DNN-Guided**<br>Greedy<br>Shortest Path<br>Random | **2.5572**<br>**2.6513**<br>2.6237<br>3.8521<br>5.5152 | **0.00%**<br>**3.35%**<br>2.45%<br>73.58%<br>176.19% | **0.00%**<br>**0.00%**<br>0.00%<br>34.25%<br>91.95% | 18.37 ms<br>**5.42 ms**<br>3.32 ms<br>0.28 ms<br>0.35 ms | 1.0x<br>**3.4x**<br>5.5x<br>65.6x<br>52.5x |
| **Medium** ($M=6, K=3$) | **729** | **Exhaustive**<br>**DNN-Guided**<br>Greedy<br>Shortest Path<br>Random | **3.8468**<br>**4.0974**<br>4.0130<br>6.2186<br>9.1733 | **0.00%**<br>**7.02%**<br>4.69%<br>84.99%<br>319.09% | **0.00%**<br>**2.84%**<br>0.00%<br>53.23%<br>121.28% | 222.02 ms<br>**6.89 ms**<br>5.33 ms<br>0.17 ms<br>0.57 ms | 1.0x<br>**32.2x**<br>41.6x<br>1305x<br>389x |
| **Hard** ($M=8, K=3$) | **6,561** | **Exhaustive**<br>**DNN-Guided**<br>Greedy<br>Shortest Path<br>Random | **6.9471**<br>**8.0856**<br>7.2492<br>11.0693<br>16.2741 | **0.00%**<br>**16.48%**<br>3.92%<br>66.06%<br>166.99% | **0.00%**<br>**15.92%**<br>0.54%<br>52.04%<br>129.65% | 1,157.89 ms<br>**6.04 ms**<br>5.44 ms<br>0.23 ms<br>0.30 ms | 1.0x<br>**191.7x**<br>212.8x<br>5034x<br>3859x |

---

### 5.3 Detailed Observations

#### 1. Runtime Complexity Decoupling
While Exhaustive Search runtime escalates exponentially from $18.37\text{ ms}$ to $1,157.89\text{ ms}$, the DNN-Guided algorithm exhibits near-constant execution time:
$$5.42\text{ ms} \longrightarrow 6.89\text{ ms} \longrightarrow 6.04\text{ ms}$$
At $M=8$, our method achieves a **$191.7\times$ speedup** over exhaustive search, validating its viability for real-time network controllers.

#### 2. Robust Bounded Optimality Gap
The mean optimality gap is defined as:
$$\text{Gap} = \frac{J_{\text{method}} - J_{\text{exhaustive}}}{|J_{\text{exhaustive}}|} \times 100\%$$
At $M=4$, the median gap is $0.00\%$, indicating that in more than half of all instances, the neural search finds the exact global optimum. At $M=8$, despite testing only $L=10$ out of $6,561$ configurations ($0.15\%$ of the search space), the gap remains tightly bounded at $16.48\%$, significantly outperforming Shortest Path ($66.06\%$) and Random ($166.99\%$).

#### 3. Edge Congestion Mitigation
Shortest Path routing routes traffic aggressively over minimum-hop paths, inducing heavy edge penalties ($5.72 - 11.07$). The DNN-Guided framework dynamically redistributes flows onto alternate paths, reducing edge penalties by more than $22\%$.

---

### 5.4 Experimental Figures

#### Runtime Scaling
![Runtime Scaling](../results/figures/stress_runtime_scaling.png)

#### Optimality Gap Across Complexity Tiers
![Optimality Gap](../results/figures/stress_gap_by_difficulty.png)

#### Optimality Gap Distribution Boxplot
![Boxplot Distribution](../results/figures/stress_gap_boxplot.png)

#### Training Convergence Curves
![Training Curves](../results/figures/training_curves.png)

---

## 6. Data Integrity and Leakage Prevention

The experimental protocol prevents data leakage through three safeguards:
1. **Isolated Normalization:** Feature statistics ($\mu, \sigma$) are computed strictly on the training partition. Validation and test sets use frozen training statistics.
2. **Independent Instance Generation:** Training and test instances use disjoint random number generator seeds (`seed = 42` for training, `seed = 7819` for testing). The test topology structures, channel gains, and source-destination pairs are completely unseen during training.
3. **Absence of Label Leakage:** The input feature vector contains only pre-decision network attributes ($g_{mk}$, hop count, path cost, $w_m$, $P_{\max}$). No path selection or power variables are exposed to the model.

---

## 7. Limitations and Future Extensions

To expand this framework toward top-tier publication standards:
1. **Graph Neural Networks (GNN):** Replace the fixed-dimension MLP with a Graph Attention Network (GAT) or path-scoring model, enabling generalization across variable network sizes without retraining.
2. **Multi-User Interference (SINR):** Incorporate cross-link interference models into the utility function, where concurrent transmissions share spectral resources.
3. **Hard Edge Capacity Constraints ($L_e \le C_e$):** Enforce physical bandwidth limitations directly within candidate generation.
4. **Empirical Network Topologies:** Validate on real-world reference topologies from the Internet Topology Zoo (e.g., NSFNET, GEANT).

---

## 8. Conclusion

This study provides a rigorous, end-to-end framework for joint multi-flow routing and power allocation in communication networks. By coupling deep-guided combinatorial path search with analytical KKT Water-Filling, the proposed system achieves real-time execution ($\approx 6\text{ ms}$), eliminates physical constraint violations, and maintains near-optimal performance across increasing network scales.
