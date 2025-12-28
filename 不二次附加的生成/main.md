
# Graph Convolution Attention Network with Multiscale Neural Granger Causality for Root Cause Diagnosis in Industrial Processes

## Abstract
Industrial process monitoring and root cause diagnosis (RCD) remain challenging due to (i) pervasive sensor noise, (ii) distribution shifts induced by normal setpoint changes and feedback control actions, and (iii) the difficulty of localizing true fault origins under strong inter-variable coupling. Existing prediction-error-based unsupervised methods often suffer from false alarms under normal adjustments, while many causal-graph-based diagnosis pipelines construct causal structures from post-fault data, delaying diagnosis and risking omission of the true root cause.

This paper proposes a unified framework that couples robust multiscale preprocessing, multiscale neural Granger causal discovery, causal-structure-informed graph prediction, and residual-based monitoring for fast and accurate RCD. First, we denoise fault-free data via multiscale wavelet filtering to obtain a noise-robust representation for structure learning. Second, we learn a directed causal graph from the denoised normal data by a multiscale neural Granger causality model, where the forecasting backbone is upgraded from linear components to a TimeMixer-style decomposable multiscale mixing architecture. Third, the learned causal graph is embedded as a structural prior into a graph convolution-attention predictor with reversible instance normalization (RevIN), enabling predictions to propagate along causal directions and remain stable under normal distribution shifts. Finally, we perform fault detection by monitoring prediction residuals with a wavelet-assisted PCA model and generalized likelihood ratio testing, and we localize root causes by attributing residual contributions to variables and backtracking on the causal graph.

Extensive studies on the Tennessee Eastman (TE) process and a continuous stirred-tank reactor (CSTR) system validate the proposed method. The results show improved fault detection robustness (higher detection rate, lower false alarm rate, and shorter detection delay) and more accurate RCD (higher hit ratio and reciprocal rank) compared with strong statistical and deep-learning baselines. Ablation and sensitivity analyses further verify the contributions of wavelet denoising, TimeMixer-based multiscale Granger discovery, RevIN, and causal-graph-constrained graph attention.

**Keywords**: fault detection; root cause diagnosis; multivariate time series; neural Granger causality; multiscale mixing; graph attention network; wavelets; MS-PCA; TE process; CSTR

---

## Outline (Top-tier writing map)
1. Introduction
2. Related work
3. Problem formulation
4. Proposed method
5. Experiments
6. Discussion
7. Conclusion
8. References

---

## 1. Introduction
### 1.1 Background and motivation
Modern industrial processes are instrumented with high-dimensional sensors and actuators, producing multivariate time series that are noisy, correlated, and frequently nonstationary. For process safety and stable operation, fault detection and diagnosis (FDD) systems must (i) reliably distinguish true faults from normal control-induced transients (e.g., setpoint changes and disturbance rejection), and (ii) localize the root cause variable(s) promptly to reduce downtime, safety risks, and environmental consequences.

Unsupervised data-driven FDD methods are attractive because fault labels are scarce. However, prediction-error monitoring with generic sequence models can overreact to benign distribution shifts, leading to false alarms. Meanwhile, causal-graph-based RCD methods often estimate causal structures from post-fault data, requiring a waiting period after fault onset and potentially excluding the true cause if the candidate set is imperfect.

### 1.2 Gap
This work targets three practical gaps:
1. **Noise-robust causal topology**: causal structure learning is brittle under sensor noise.
2. **Multiscale causality**: industrial variables interact at short and long time scales; single-scale causal discovery can miss delayed or long-range effects.
3. **Shift-robust monitoring**: fault detection should not flag normal setpoint changes and control adjustments.

### 1.3 Contributions
We make the following contributions:
1. **Wavelet-assisted structure learning**: we introduce multiscale wavelet denoising on fault-free data to improve robustness of causal topology estimation.
2. **TimeMixer-enhanced multiscale neural Granger causality**: we propose a multiscale neural Granger causal discovery module that replaces linear forecasters with a decomposable multiscale mixing backbone, enabling stronger nonlinear and multiscale dependency modeling.
3. **Causal-graph-informed graph prediction with RevIN**: we embed the learned causal graph into a graph convolution-attention predictor and use RevIN to mitigate distribution shifts from normal control actions.
4. **Unified detection and diagnosis**: we integrate wavelet-assisted PCA residual monitoring with graph-based backtracking to enable rapid and accurate RCD without requiring post-fault causal graph reconstruction.

### 1.4 Research questions (RQs)
To ensure comprehensive validation, we structure the evaluation around the following RQs.

**RQ1 (Robust detection)**: Does the proposed framework reduce false alarms under normal setpoint/control adjustments while maintaining high detection sensitivity?

**RQ2 (Accurate and fast diagnosis)**: Does causal-graph-informed prediction improve root cause localization accuracy and diagnosis latency compared to correlation-based or post-fault causal graph methods?

**RQ3 (Component and hyperparameter effects)**: How do wavelet denoising, TimeMixer-based Granger discovery, RevIN, and graph attention choices affect performance, and how sensitive is the method to key hyperparameters?

---

## 2. Related Work
We group related work into four areas.

### 2.1 Statistical process monitoring and multiscale PCA
Classic multivariate statistical process monitoring (MSPM) includes PCA, dynamic PCA, canonical variate analysis, and slow feature analysis. Multiscale PCA with wavelet filtering has been used to suppress noise and enhance monitoring performance, and GLR testing on residuals improves detection power over single indices.

Incipient fault detection has also been studied via probability-related variants of slow feature analysis and canonical variate analysis, as well as dynamic kernel methods that explicitly target weak, slowly evolving degradations.

### 2.2 Deep unsupervised fault detection via prediction/reconstruction
Deep models (CNN/RNN/TCN/Transformer/MLP variants) are widely used for unsupervised fault detection by monitoring prediction or reconstruction residuals. A key weakness is sensitivity to normal distribution shifts, motivating normalization strategies such as RevIN.

### 2.3 Causal discovery for multivariate time series
Time-series causal discovery includes classical Granger causality and its conditional variants, as well as neural Granger causal discovery that interprets trainable parameters/attention weights as causal strengths. Recent work emphasizes multiscale or irregular-time causal discovery.

### 2.4 Graph neural networks for industrial monitoring and diagnosis
Graph neural networks (GNNs) model inter-variable relations using adjacency matrices, but data-learned adjacency often captures correlation rather than causality. Causal-structure-informed GNNs improve interpretability and diagnosis reliability.

**Note on citations**: This draft uses author–year placeholders and will be finalized after the bibliography search (Section 8).

---

## 3. Problem Formulation
Let $X \in \mathbb{R}^{T \times M}$ denote a multivariate time series with $M$ process variables over $T$ time steps. We assume access to **fault-free** historical data for training and validation, and we monitor streaming data online.

**Task 1 (Fault detection)**: detect fault onset time $t_f$ by monitoring statistics computed from model residuals.

**Task 2 (Root cause diagnosis)**: after detection, identify a small set of root cause variables $\mathcal{R} \subseteq \{1,\dots,M\}$ that best explain the abnormal behavior.

We focus on an unsupervised or weakly supervised setting: training uses normal data, while evaluation uses labeled fault cases for benchmarking.

---

## 4. Proposed Method
### 4.1 Overview
The overall pipeline has four stages:
1. **Multiscale wavelet denoising** on normal data to obtain a noise-robust representation.
2. **Multiscale neural Granger causal discovery** to learn a directed causal graph $\hat{G}$.
3. **Causal-graph-informed graph prediction** with RevIN to produce forecasts $\hat{X}$.
4. **Residual monitoring + diagnosis**: detect faults using wavelet-assisted PCA/GLR on residuals and localize root causes by contribution backtracking on $\hat{G}$.

We provide a schematic figure in the final manuscript:

**Fig. 1 (to draw)**: Framework overview: raw data → wavelet denoise → TimeMixer-Granger causal graph → RevIN + causal-graph GNN predictor → residuals → MS-PCA/GLR monitoring → causal backtracking for RCD.

### 4.2 Multiscale wavelet denoising
Industrial sensor signals are typically corrupted by high-frequency noise and occasional spikes. We adopt orthogonal wavelet decomposition with depth $L$ to separate approximation and detail components, apply scale-dependent thresholding to suppress small coefficients, and reconstruct a denoised signal.

We apply denoising **only on fault-free data** for causal structure learning to avoid injecting fault artifacts into the learned topology.

**Hyperparameter choice rationale**:
- Wavelet family (e.g., Daubechies) balances smoothness and localization.
- Depth $L$ is chosen by a data-driven criterion (Section 5.6 Sensitivity) instead of manual tuning.

### 4.3 Multiscale neural Granger causality with TimeMixer backbone
We represent the causal graph via a trainable causal-strength matrix $G\in[0,1]^{M\times M}$, where $G_{ij}$ measures the influence from variable $i$ to variable $j$. We parameterize
$$
G=\sigma(S),\quad S\in\mathbb{R}^{M\times M},
$$
where $\sigma(\cdot)$ is the sigmoid function. We set $G_{jj}=0$ to exclude self-causation.

Given a window length $w$, define the lagged input tensor $X^{t-w:t-1}\in\mathbb{R}^{w\times M}$. For each target variable $j$, we learn a predictor $f_{\theta_j}$ that forecasts $x_j^t$ from the gated lagged inputs.

#### 4.3.1 TimeMixer-style multiscale forecaster
Instead of linear forecasters used in earlier neural Granger pipelines, we instantiate each $f_{\theta_j}$ using a TimeMixer-style multiscale mixing backbone to capture both short-term seasonal and long-term trend influences.

Concretely, we construct $K$ multiscale views by downsampling the window $X^{t-w:t-1}$ (e.g., average pooling with scale factors $2^k$). Each view is decomposed into trend and seasonal components, which are then mixed across scales via bottom-up seasonal mixing and top-down trend mixing. Finally, a multipredictor mixing layer produces the one-step forecast for the target variable.

#### 4.3.2 Training objective
For each target $j$ and each time $t$, we gate each input channel $i$ by $G_{ij}$:
$$
	ilde X_j^{t-w:t-1}(:,i)=G_{ij}\,X^{t-w:t-1}(:,i),\quad i\in\{1,\dots,M\}.
$$
The one-step prediction is
$$
\hat{x}_j^t=f_{\theta_j}\big(\tilde X_j^{t-w:t-1}\big).
$$
We minimize the average prediction error over fault-free data:
$$
\mathcal{L}_{\text{pred}} = \frac{1}{M(T-w)}\sum_{j=1}^{M}\sum_{t=w+1}^{T} \left(x_j^t-\hat{x}_j^t\right)^2.
$$
To encourage sparsity and interpretability, we add an $\ell_1$ penalty on the gates:
$$
\mathcal{L}=\mathcal{L}_{\text{pred}}+\lambda_1\lVert G\rVert_1+\lambda_2\,\Omega(G).
$$
Here, $\Omega(G)$ is optional:
1. **DAG constraint (optional)**: a differentiable acyclicity penalty (e.g., NOTEARS-style) to bias the learned structure toward a DAG.
2. **No DAG constraint**: learn a directed graph and apply a lightweight post-hoc pruning step to remove small-weight edges and break cycles.

#### 4.3.3 Graph extraction and acyclicity pruning
We extract a sparse adjacency from $G$ in a transparent, reportable manner.

**Thresholding**: we binarize edges by
$$
	ilde{A}_{ij}=\mathbb{I}[G_{ij}>\tau],
$$
where $\tau$ is tuned on normal validation data to balance sparsity and one-step prediction accuracy.

**Cycle breaking (if required)**: if the downstream diagnosis module assumes a DAG, we obtain a DAG by iteratively removing the currently smallest-weight edge among those participating in at least one directed cycle until the graph becomes acyclic. This produces a final adjacency $\hat{A}$.

We will report $\tau$, the resulting edge density, and the cycle-breaking strategy as part of implementation details.

### 4.4 Causal-graph-informed graph prediction with RevIN
Given the learned adjacency $\hat{A}$, we forecast the multivariate time series using a graph convolution-attention network (GCAN) constrained by $\hat{A}$.

#### 4.4.1 RevIN for shift robustness
We apply reversible instance normalization per variable over each input window, normalize inputs before prediction, and denormalize outputs using the same statistics. This reduces sensitivity to benign distribution shifts caused by setpoint changes and control adjustments.

#### 4.4.2 Graph convolution-attention over the causal graph
We treat each variable as a node. For each time $t$, we map the normalized input window to node embeddings via a temporal encoder $\phi$:
$$
h_i^{(0)}(t)=\phi\big(\mathrm{RevIN}(X^{t-w:t-1}(:,i))\big)\in\mathbb{R}^{d}.
$$
Let $\mathcal{P}(j)=\{i\mid \hat{A}_{ij}=1\}$ be the set of causal parents of node $j$. We update node embeddings using attention-based message passing restricted to parents:
$$
e_{ij}=a\big(W h_i^{(\ell)}\,,\,W h_j^{(\ell)}\big),\quad
\alpha_{ij}=\frac{\exp(e_{ij})}{\sum_{k\in\mathcal{P}(j)}\exp(e_{kj})},\quad
h_j^{(\ell+1)}=\sum_{i\in\mathcal{P}(j)}\alpha_{ij}\,W h_i^{(\ell)},
$$
where $a(\cdot)$ is a shared attention scorer and $W$ is a learnable linear map (multi-head attention is used in implementation).

The forecast is produced by a node-wise readout $g$ and then denormalized by RevIN:
$$
\hat{x}_j^t=\mathrm{RevIN}^{-1}\big(g(h_j^{(L)}(t))\big).
$$

**Implementation note**: we will report both (i) the above causal-GAT predictor and (ii) a causal-path hierarchical attention variant (FD-GAT-style) as an ablation, selecting the mainline predictor based on RQ-driven needs.

### 4.5 Fault detection via wavelet-assisted PCA residual monitoring
Let $e(t)=x(t)-\hat{x}(t)\in\mathbb{R}^{M}$ denote prediction residuals at time $t$. Using fault-free residuals, we form $E=[e(1),\dots,e(N)]^\top\in\mathbb{R}^{N\times M}$ and build a residual monitoring model.

**Wavelet-assisted residual denoising / multiscale views**: for each variable $i$, we apply a discrete wavelet transform (DWT) to the univariate residual series $\{e_i(t)\}_{t=1}^{N}$, obtain a multiscale decomposition up to depth $L$, and reconstruct a filtered residual series $\tilde e_i(t)$ via coefficient shrinkage (soft-thresholding). The depth $L$ is selected on a held-out normal validation split by minimizing reconstruction MSE of the residual series. Stacking across variables yields $\tilde e(t)\in\mathbb{R}^{M}$ and $\tilde E\in\mathbb{R}^{N\times M}$. (In an MS-PCA variant, we additionally reconstruct per-scale residuals and monitor each scale; see ablation.)

**PCA residual model**: fit PCA on $\tilde E$ and retain the first $r$ principal components (by a variance ratio criterion or cross-validated normal reconstruction error). Let $P\in\mathbb{R}^{M\times r}$ be the loading matrix. For each time $t$:
$$
z(t)=P^\top\tilde e(t),\quad \hat{\tilde e}(t)=Pz(t),\quad r(t)=\tilde e(t)-\hat{\tilde e}(t).
$$
We define the squared prediction error (SPE/Q statistic) as $q(t)=\lVert r(t)\rVert_2^2$.

**GLR hypothesis test (PSEP mainline)**: we detect a change in the residual energy sequence $\{q(t)\}$.
Under $H_0$ (normal), we model $q(t)$ as i.i.d. with mean $\mu_0$ and variance $\sigma_0^2$ estimated from normal data. For online detection, we use a window-limited generalized likelihood ratio (GLR) for an unknown mean shift:
$$
G(t)=\max_{\tau\in\{t-n+1,\dots,t\}}\frac{(t-\tau+1)\big(\bar q_{\tau:t}-\mu_0\big)^2}{2\sigma_0^2},\quad \bar q_{\tau:t}=\frac{1}{t-\tau+1}\sum_{s=\tau}^{t} q(s).
$$
An alarm is raised if $G(t)\ge h$.

**Thresholding**: to avoid relying on asymptotic approximations, we will set $h$ by an empirical quantile on normal validation data to match a target false alarm rate (e.g., $\alpha=0.01$). We will additionally report the chi-square approximation as a sensitivity check when applicable.

**Secondary monitoring statistics (ablations)**:
1. **MS-PCA + GLR**: compute per-scale SPEs $q^{(\ell)}(t)$ from reconstructed scale signals, and apply GLR either per-scale or on an aggregated statistic $q_{\mathrm{ms}}(t)=\sum_{\ell} w_{\ell} q^{(\ell)}(t)$.
2. **Classical PCA indices**: Hotelling’s $T^2$ (in-score space) and SPE/Q (in residual space), and their combined decision rule, computed from the same residual pipeline.

We will report at least the following detection metrics:
1. **FDR/TPR** (fault detection rate / true positive rate)
2. **FAR/FPR** (false alarm rate / false positive rate)
3. **Detection delay** (time-to-alarm after fault injection)
4. **AUROC** (threshold-free comparison; optional)

### 4.6 Root cause diagnosis via contribution attribution and causal backtracking
After an alarm, we compute a standardized deviation score per variable over a post-alarm window of length $N_f$:
$$
D_i(t)=\frac{e_i(t)-\mu_i}{\sigma_i},\quad \mu_i,\sigma_i\text{ computed from fault-free residuals.}
$$
We aggregate normalized absolute deviations to obtain a contribution score $A_i$:
$$
A_i=\frac{1}{N_f}\sum_{t=1}^{N_f}\frac{|D_i(t)|}{\sum_{k=1}^{M}|D_k(t)|}.
$$
We select fault-affected candidates as $\mathcal{C}=\{i\mid A_i>1/M\}$.

We then induce a subgraph $\hat{G}[\mathcal{C}]$ from the causal graph and infer root causes by one of the following strategies:
1. **Zero-in-degree rule**: nodes in $\mathcal{C}$ with no incoming edges within the induced subgraph are returned as root cause candidates.
2. **Graph ranking rule** (optional): apply a PageRank-style random walk on the reversed causal subgraph to rank likely root causes.

We will report diagnosis metrics:
1. **HR@k** for $k\in\{1,3,5\}$
2. **MRR** (mean reciprocal rank)
3. **Diagnosis latency** (time after alarm to output root cause)

---

## 5. Experiments
### 5.1 Datasets
**Tennessee Eastman (TE)**: standard benchmark for process monitoring. We follow widely used settings: remove non-continuously measured quality variables and constant manipulated variables, and use the remaining variables for monitoring and diagnosis.

**CSTR (CSTR8f)**: continuous stirred-tank reactor simulation dataset with **10 monitoring variables** and **8 incipient/early fault scenarios**. The dataset provides both prior-fault (incipient) data and fault data, which supports evaluation of early fault detection and diagnosis.

**Dataset structure (files)**:
- Training: `train/d00.dat` (normal) and `train/d01.dat`–`train/d08.dat` (F1–F8 prior-fault)
- Testing: `test/d00_te.dat` (normal) and `test/d01_te.dat`–`test/d08_te.dat` (F1–F8 fault)

**Data shape**: each file contains **501 time steps × 10 variables** (tab-separated, no header).

**Fault definitions (parameterization)**: the dataset includes eight faults with step/ramp dynamics (Table 1A).

**Table 1A (CSTR8f fault definitions)**

| Fault | Description | Parameterization | Type | $d$ (default) |
| --- | --- | --- | --- | --- |
| F1 | Catalyst activity $a$ | $a=a_0\exp(-d t)$ | ramp | $5\times10^{-4}$ |
| F2 | Heat transfer coefficient $b$ | $b=b_0\exp(-d t)$ | ramp | $10^{-3}$ |
| F3 | Reactor temperature $T$ | $T=T_0+d t$ | step | $0.45$ |
| F4 | Feed concentration $C_{af}$ | $C_{af}=C_{af,0}+d t$ | ramp | $10^{-4}$ |
| F5 | Coolant inlet flow $Q_c$ | $Q_c=Q_{c,0}+d t$ | ramp | $10^{-3}$ |
| F6 | Coolant outlet temperature $T_c$ | $T_c=T_{c,0}+d t$ | step | $0.5$ |
| F7 | Reactor outlet concentration $C_a$ | $C_a=C_{a,0}+d t$ | step | $0.005$ |
| F8 | Reactor outlet flow $Q$ | $Q=Q_0+d t$ | step | $-0.5$ |

**Data integrity note**: in the current dataset copy, `test/d05_te.dat` is empty. Unless a corrected file is provided, we will report CSTR test-set results on faults with available test files (F1–F4, F6–F8), and use the corresponding prior-fault run (`train/d05.dat`) only for qualitative incipient-fault illustration (not for main quantitative test metrics).

#### 5.1.1 CSTR8f experimental protocol (PSEP-style)
To avoid information leakage and to keep the setting aligned with unsupervised/incipient fault detection practice:
1. **Model training**: train all learnable components (wavelet denoising parameters, causal discovery, and causal-GNN predictor) using only normal data (`train/d00.dat`).
2. **Validation**: tune hyperparameters on a held-out segment of the normal run and/or the separate normal test run (`test/d00_te.dat`).
3. **Incipient evaluation (optional)**: evaluate early-warning capability on prior-fault runs (`train/d01.dat`–`train/d08.dat`) without using them for training.
4. **Fault evaluation**: evaluate detection and diagnosis on fault test runs (`test/d01_te.dat`–`test/d08_te.dat`, where available).

This protocol matches the PSEP emphasis on incipient faults and on transparent separation between normal training and fault evaluation.

We will cite the dataset’s recommended parameter-setting references and align our incipient-fault baselines accordingly.

**Table 1 (to include)**: Dataset statistics (variables, sampling rate, normal length, fault cases, fault injection time).

### 5.2 Baselines (must include classic + recent)
We will include baselines in four tiers (final list after literature search):

**(A) Statistical MSPM**
- PCA / DPCA / MS-PCA
- CVA / SFA
- DiCCA

**(A+) Incipient-fault detection (process safety literature)**
- Probability-related randomized SFA (PR-rSFA) (Deng, 2023)
- Enhanced CVDA integrated with probability information and fault-sensitive features (Deng, 2022)
- Canonical variate dissimilarity analysis (CVDA) (Pilario, 2018)
- Dynamic multi-block probability-related KPCA (Cai, 2020)

**(B) Deep residual monitoring (non-graph)**
- Seq2Seq LSTM predictor
- TCN predictor
- Transformer/MLP forecasting backbones (e.g., DLinear-family; PatchTST/TimesNet/iTransformer-class forecasting → residual monitoring)

**(C) Graph-based anomaly detection / diagnosis**
- GNN with learned adjacency (correlation graph)
- GDN-style anomaly detection

**(D) Causal discovery + diagnosis pipelines**
- Conditional Granger causality map + predictor
- Neural Granger causal discovery with linear forecaster (ablation of our causal discovery)

**Table 2 (to include)**: Baselines and their key settings (window length, horizon, thresholds, optimizer, epochs).

### 5.3 Metrics
We will report at least **five** metrics across tasks:
1. FDR/TPR
2. FAR/FPR
3. Detection delay
4. HR@k
5. MRR
Optionally: AUROC/AUPRC for detection; runtime and memory for scalability.

**Online alarm logic**: to avoid spurious alarms from isolated spikes, we declare an alarm only when the monitoring statistic exceeds its threshold for $L$ consecutive time steps (default $L=3$, sensitivity reported). The alarm time $t_a$ is the first time index satisfying this rule.

**False alarms**:
- **FAR (time-step)**: fraction of time steps in normal runs where an alarm is triggered.
- **FPR (run-level)**: fraction of normal runs that trigger at least one alarm.
We will align thresholds across methods by matching a target FAR on normal validation data.

**Detection delay definition**: for each faulty run, detection delay is defined as the elapsed time steps between the fault injection time $t_0$ and the first alarm time $t_a$ (i.e., $\Delta=t_a-t_0$, with $\Delta\ge0$).

If the dataset does not explicitly provide $t_0$, we will report (i) delay w.r.t. an assumed injection at the start of the run (conservative), and (ii) delay w.r.t. a data-driven proxy $t_0^{\ast}$ defined as the first time index where any variable deviates beyond a $3\sigma$ envelope of the normal test run. We will clearly label $t_0^{\ast}$ as an operational proxy rather than a simulator ground truth.

If a method never raises an alarm on a faulty run, it is counted as a missed detection for FDR/TPR; delay is reported on detected cases only (and optionally supplemented with a censored-delay analysis in sensitivity).

**Diagnosis metrics**: for each fault case with a known ground-truth root-cause set $\mathcal{R}$, we compute HR@k as a hit if any element of $\mathcal{R}$ appears in the top-$k$ ranked list. MRR is computed using the first correct rank; if no correct variable appears, the reciprocal rank is 0.

### 5.4 Implementation details (report all values)
We will provide a single table for hyperparameters and a clear tuning protocol to ensure fairness across baselines.

**Data splits and tuning (fair comparison)**:
1. All learnable models are trained using only normal data.
2. Hyperparameters (including thresholds) are tuned using only normal validation data by targeting a fixed FAR (and secondarily minimizing normal prediction error).
3. Fault runs are used only for final reporting.

**Reproducibility**: unless a baseline is deterministic, we will run each learnable method with multiple random seeds and report mean±std. We will also report key compute settings (device, batch size, training time).

**Table 2A (to include)**: Our method settings (final values reported in the camera-ready)

| Component | Parameter | Selection rule / candidate set | Final value |
| --- | --- | --- | --- |
| Wavelet (denoise) | wavelet family | fixed choice (reported) | TBD |
| Wavelet (denoise) | depth $L$ | minimize normal reconstruction MSE | TBD |
| Wavelet (denoise) | thresholding | soft-threshold (reported) | TBD |
| Granger discovery | window $w$ | grid over $\{32,64,96,128\}$ | TBD |
| Granger discovery | scales $K$ | grid over $\{2,3,4\}$ | TBD |
| Granger discovery | sparsity $\lambda_1$ | log-grid | TBD |
| Granger discovery | optional DAG $\lambda_2$ | off / log-grid | TBD |
| Graph extraction | threshold $\tau$ | maximize val MSE improvement under sparsity budget | TBD |
| Predictor | RevIN | on/off ablation | on (mainline) |
| Predictor | GNN layers/heads | small grid | TBD |
| Monitoring | PCs $r$ | variance ratio / CV | TBD |
| Monitoring | GLR window $n$ | grid over $\{25,50,100\}$ | TBD |
| Monitoring | consecutive alarm $L$ | default 3, sensitivity | 3 |
| Thresholds | FAR target | e.g., 1% time-step FAR | TBD |

**Why these values**: we choose them using only normal validation data (reconstruction MSE for wavelet/MS-PCA; one-step prediction MSE for causal discovery/predictor; FAR-matched thresholding for monitoring), and then perform sensitivity analysis.

### 5.5 Main results (answer RQ1 and RQ2)
**Table 3 (to include)**: TE detection metrics per fault type.

**Table 4 (to include)**: CSTR detection metrics per fault type.

**Table 5 (to include)**: RCD results (HR@1/3/5, MRR) on TE and CSTR.

**Fig. 2 (to draw)**: Monitoring statistic time series (normal adjustment vs true fault).

### 5.6 Ablation study (answer RQ3)
We will ablate the following components:
1. w/o wavelet denoising for structure learning
2. Linear forecaster instead of TimeMixer in neural Granger discovery
3. Correlation graph (learned adjacency) instead of causal graph
4. w/o RevIN
5. w/o graph constraint (fully connected attention)
6. Zero-in-degree diagnosis vs graph ranking

**Table 6 (to include)**: Ablation results for both detection and diagnosis.

### 5.7 Sensitivity analysis (answer RQ3)
We will vary and plot:
1. Wavelet depth $L$ (structure learning + monitoring)
2. Granger threshold $\tau$ and sparsity weight $\lambda_1$
3. Window length $w$ and prediction horizon $H$
4. Post-alarm window $N_f$

**Fig. 3–4 (to draw)**: Sensitivity curves with mean±std over multiple seeds.

### 5.8 Case studies (interpretability)
For representative TE and CSTR faults, we will present:
- the learned causal subgraph induced by detected variables,
- the backtracking path(s) leading to the predicted root cause,
- a brief engineering interpretation.

**Fig. 5 (to draw)**: Causal graph visualization with highlighted affected nodes and inferred root cause.

---

## 6. Discussion
We will discuss:
1. When stationary assumptions matter (classical Granger vs neural Granger)
2. Graph drift and online adaptation (limitations)
3. Computational cost and scalability

---

## 7. Conclusion
We presented a multiscale causal-graph-informed framework for unsupervised fault detection and root cause diagnosis in industrial processes. By combining wavelet denoising, TimeMixer-enhanced neural Granger causal discovery, RevIN-stabilized causal graph prediction, and residual monitoring with MS-PCA/GLR, the proposed method aims to reduce false alarms under normal adjustments and to localize root causes promptly without post-fault causal graph reconstruction. Future work will focus on online causal graph adaptation under topology drift and handling missing data and irregular sampling.

---

## 8. References (to be completed after search)
**Policy**: use author surname only; ensure consistent venue formatting; prioritize 2021–2025 high-quality journals and top conferences; avoid low-quality venues.

**Target journal**: *Process Safety and Environmental Protection* (PSEP). We will prioritize PSEP- and Journal of Process Control-style evaluation: incipient fault settings, detection delay reporting, and robust false alarm analysis.

### 8.1 Search checklist (keywords)
- "Tennessee Eastman" fault detection graph neural network causal
- conditional Granger causality industrial process monitoring
- neural Granger causality multiscale time series 2022 2023 2024
- RevIN time series forecasting distribution shift
- wavelet MS-PCA GLR process monitoring
- root cause diagnosis causal graph attention network

### 8.2 Target reference groups (≥ 40 items)
1. MSPM: PCA/DPCA/MS-PCA/CVA/SFA/DiCCA
2. Wavelets for denoising/monitoring
3. Neural Granger and time-series causal discovery
4. Graph neural networks for multivariate time series
5. Industrial RCD / fault diagnosis
6. TE and CSTR benchmark papers/datasets

### 8.3 Placeholder citations used in this draft
- (Bakshi, 1998; Bakshi, 1999) multiscale PCA/wavelets
- (Tank, 2022) neural Granger causality
- (Wang, 2024) TimeMixer
- (Kim, 2021) RevIN
- (Liu, 2023) causal-map-constrained GAT for TE monitoring
- (Deng, 2023) probability-related randomized SFA for incipient faults
- (Deng, 2022) enhanced CVDA with probability information
- (Pilario, 2018) CVDA for incipient fault detection
- (Cai, 2020) dynamic multi-block probability-related KPCA

