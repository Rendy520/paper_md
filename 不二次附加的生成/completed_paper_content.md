Multiscale Neural Granger Causality and Graph Convolution Attention Network for Root Cause Diagnosis in Industrial Processes

## Abstract
Data in complex industrial processes often exhibit significant multiscale time-varying characteristics and nonlinear couplings. Consequently, existing causal discovery methods are prone to capturing spurious causal links, leading to erroneous root cause diagnosis. To address this challenge, this paper proposes a framework named Graph Convolution Attention Network with Multiscale Neural Granger Causality (MGCCAN). First, to tackle the neglect of causal dependencies across different time scales, a neural Granger causal discovery model based on a Past-Decomposable-Mixing (PDM) architecture is introduced. By disentangling microscopic seasonal and macroscopic trend components, a robust causal graph is reconstructed from noisy data. Second, this causal graph is embedded as a structural prior into a hierarchical graph convolution attention network to perform process state prediction via feature aggregation along causal paths. Finally, fault detection is performed on prediction residuals using Multi-scale Principal Component Analysis (MS-PCA) combined with the Generalized Likelihood Ratio (GLR) test, followed by a root cause localization strategy based on causal graph backtracking. Experimental results on the Continuous Stirred Tank Reactor (CSTR) and Tennessee Eastman (TE) benchmark processes demonstrate that the proposed method outperforms state-of-the-art baselines in terms of fault detection rate and root cause localization accuracy.
Keywords: Root Cause Analysis; Neural Granger Causality; Graph Attention Networks; Fault Diagnosis

Abstract
复杂工业过程中的数据常表现出显著的多尺度时变特性与非线性耦合，导致现有因果发现方法容易捕捉到虚假因果链，进而误导故障根因诊断。为解决这一问题，本文提出一种融合多尺度神经格兰杰因果与图卷积注意力网络（MGCCAN）的诊断框架。首先，针对传统方法忽视不同时间尺度因果依赖的问题，提出一种基于过去分解混合（PDM）架构的神经格兰杰因果发现模型，通过解耦序列的微观季节项与宏观趋势项，从噪声数据中重构鲁棒的系统因果图。其次，将该因果图作为先验结构嵌入分层图卷积注意力网络，通过因果路径上的特征聚合进行过程状态预测。最后，利用多尺度主成分分析（MS-PCA）结合广义似然比（GLR）检验对预测残差进行监控，并基于因果图回溯策略定位故障源。在连续搅拌釜反应器（CSTR）和田纳西-伊斯曼（TE）基准过程上的实验结果表明，该方法在故障检测率和根因定位精度上均优于现有的先进基准模型。本研究验证了多尺度因果解耦在抑制虚假关联及提升诊断可解释性方面的有效性。
Keywords: 根因分析；神经格兰杰因果；图注意力网络；故障诊断
## 1. Introduction
Modern large-scale industrial processes, such as chemical manufacturing and complex assembly lines, have evolved into highly intricate systems characterized by significant nonlinearity, strong dynamic coupling, and massive dimensionality (Yu et al., 2024). In these safety-critical environments, the prompt identification of anomalies is insufficient; effective Root Cause Diagnosis (RCD) is imperative to pinpoint the origins of faults and their propagation paths, thereby preventing catastrophic failures and ensuring production quality (Wieland et al., 2024; Wang et al., 2023). Although traditional model-based approaches utilizing first principles have been explored, they face substantial challenges in establishing precise mathematical descriptions for such complex and time-varying systems (Ren et al., 2024). Consequently, driven by the rapid advancement of the Industrial Internet of Things (IIoT) and the accumulation of extensive monitoring data, data-driven methodologies have become the predominant paradigm for addressing the challenges of industrial fault diagnosis and root cause analysis (Li et al., 2025; Zhang et al., 2023).
Broadly speaking, data-driven diagnostic approaches can be categorized into supervised and unsupervised learning paradigms (Li et al., 2025).  Supervised methods typically formulate root cause diagnosis as a pattern classification task, utilizing algorithms such as Convolutional Neural Networks (CNNs) and Long Short-Term Memory (LSTM) networks to map high-dimensional process measurements to specific fault modes (Wang et al., 2022).  By training on extensive historical datasets that encompass both normal operating conditions and annotated fault scenarios, these models can effectively identify fault types and pinpoint their origins through learned feature representations (Wieland et al., 2024).  However, the efficacy of such supervised strategies is heavily predicated on the availability of massive, high-quality labeled data covering a comprehensive range of failure scenarios.  In complex industrial environments, faults are often rare events characterized by extreme data imbalance, and acquiring sufficient labeled samples for every potential anomaly is prohibitively expensive or practically infeasible, thereby limiting the robustness and generalization capability of purely supervised models in real-world applications (Ramírez-Sanz et al., 2023).
To circumvent the dependency on prohibitively expensive labeled data, unsupervised learning paradigms have emerged as the dominant strategy for industrial process monitoring and diagnosis (Ge et al., 2017; Drgoňa et al., 2023). Among these, Multivariate Statistical Process Monitoring (MSPM) techniques, including Principal Component Analysis (PCA), Partial Least Squares (PLS), and Canonical Variate Analysis (CVA), have been extensively deployed to extract latent process patterns and establish statistical control limits (Golyadkin et al., 2024). Specifically for root cause diagnosis, Reconstruction-Based Contribution (RBC) methods have been developed to isolate faulty variables by analyzing the magnitude of reconstruction errors along specific variable directions (Alcala & Qin, 2009; Alcala & Qin, 2011). Recent advancements have further extended RBC to dynamic scenarios, attempting to mitigate the "smearing effect" where faults propagate to non-faulty variables (Li et al., 2014). However, a fundamental limitation persists in these conventional frameworks: they predominantly rely on direct thresholding (or limit checking) of monitoring statistics such as Hotelling's ( T^2 ) or Squared Prediction Error (SPE) (Patton & Chen, 1994). In complex industrial environments characterized by significant measurement noise and stochastic uncertainties, such rigid threshold-based detection lacks robustness, leading to high false alarm rates (Kim et al., 2023). Consequently, researchers argue that simple limit checking is insufficient for precise diagnosis; instead, rigorous statistical hypothesis testing, such as the Generalized Likelihood Ratio (GLR) test, is required to theoretically guarantee the reliability of fault decisions under uncertainty (Harrou et al., 2013; Mnassri et al., 2024; Shang et al., 2023).
To overcome the limitations of traditional statistical models in capturing complex nonlinear correlations, Deep Learning (DL) algorithms have emerged as a dominant paradigm in industrial process monitoring (Yu et al., 2024; Li et al., 2025). By leveraging multi-layer neural architectures, these methods can automatically extract hierarchical representations from high-dimensional monitoring data. Specifically, reconstruction-based models, such as Stacked Autoencoders (SAE) and Variational Autoencoders (VAE), have been extensively employed to capture the underlying nonlinear manifold of process variables, using reconstruction errors as indicators for anomaly detection (Lv et al., 2020; Jang et al., 2022; Cheng et al., 2019). Furthermore, to address the temporal dynamic characteristics inherent in industrial time series, Recurrent Neural Networks (RNNs) and their variants, such as Long Short-Term Memory (LSTM) networks, have been widely adopted to model temporal dependencies and predict process trends (Wang et al., 2022; Shen et al., 2021; Zhang et al., 2019). More recently, the Transformer architecture, equipped with self-attention mechanisms, has demonstrated superior performance in modeling long-range dependencies and global correlations, establishing new state-of-the-art results in fault diagnosis tasks (Chen et al., 2022; Xu et al., 2022). However, despite their exceptional accuracy in fault classification and detection, these purely data-driven deep models fundamentally function as "black boxes" (Wieland et al., 2024). They primarily focus on fitting the mapping between measurements and fault labels, often lacking transparency and physical interpretability regarding the internal decision-making process (Jang et al., 2023; Grezmak et al., 2020). In the context of Root Cause Diagnosis (RCD), this lack of interpretability is a critical bottleneck; without explicit guidance from the system's causal structure, deep learning models struggle to trace the propagation path of faults among coupled variables, making it difficult to reliably pinpoint the true origin of anomalies in complex industrial networks (Wu et al., 2020; Zhang et al., 2023).
To bridge the gap between high-performance black-box models and the critical need for interpretability and generalization in industrial safety, incorporating causal knowledge into the diagnostic framework has become a pivotal research direction (Pearl, 2009; Spirtes and Zhang, 2016).  Causal discovery methods, particularly those based on the Granger Causality (GC) principle, have been widely investigated to uncover the directed information flow among process variables, thereby enabling the tracing of fault propagation paths (Granger, 1969; Shojaie and Fox, 2022).  Early works successfully applied linear multivariate GC to identify root causes in chemical processes, yet they often struggled with the inherent nonlinearities of modern industrial systems (Chen et al., 2018; Yuan et al., 2019).  To address this, Neural Granger Causality (NGC) has recently emerged as a powerful paradigm, leveraging the expressive power of neural networks (e.g., Multilayer Perceptrons or RNNs) to model complex nonlinear dependencies while retaining the interpretability of sparse causal graphs (Tank et al., 2022; Sultan et al., 2024).  Concurrently, recognizing that industrial data typically manifests diverse dynamic patterns across different frequencies, researchers have begun to explore multiscale analysis techniques—such as wavelet transforms and empirical mode decomposition—to disentangle causal interactions at distinct temporal resolutions (Barnett and Seth, 2017; Zhang et al., 2023).  For instance, recent studies have demonstrated that separating macro-trend dynamics from micro-seasonal fluctuations can significantly enhance the robustness of anomaly detection (Li et al., 2024; Xu et al., 2022).  However, a critical gap remains in existing causal-based RCD frameworks: most NGC methods treat time series as monolithic entities, neglecting the intricate multi-scale characteristics of industrial signals (Runge et al., 2019).  This oversight frequently leads to the confounding of long-term trends with short-term noise, resulting in the identification of spurious causal links and, consequently, erroneous root cause localization (Lin et al., 2024; Duan et al., 2013).
To fully exploit the complex topological structure of industrial systems and surmount the interpretability barriers inherent in traditional "black-box" deep learning models, scholars have increasingly adopted Graph Neural Networks (GNNs) as a dominant paradigm for fault diagnosis and root cause analysis (Chen et al., 2021; Li et al., 2022).  Unlike standard architectures that assume variable independence, GNNs explicitly model the non-Euclidean spatial dependencies among sensors, offering a robust framework for capturing process couplings (ACS Review, 2025).  Initial research in this domain focused on optimizing graph structures to better represent system states;  for instance, Kovalenko et al. (2024) developed GNNs with trainable adjacency matrices to dynamically adapt to multivariate sensor data, while Chen et al. (2023) proposed interaction-aware mechanisms to disentangle complex signal correlations.  Addressing specific industrial challenges, Lu et al. (2024) enhanced GNN architectures to handle class imbalance in mechanical systems, and Gan et al. (2024) introduced multi-scale graph convolution filtering to improve generalization in few-shot fault scenarios.  To further enhance physical consistency and uncover failure mechanisms, a significant body of recent work has shifted towards integrating Causal Discovery with GNNs.  Liu and Jafarpour (2024) pioneered the combination of Granger causality maps with Graph Attention Networks (GAT) to guide fault detection, while Wang et al. (2023) designed a causal-trivial attention mechanism to distinguish between critical causal variables and irrelevant noise.  Moreover, Liu et al. (2024) proposed a causal intervention framework to handle confounding factors in fault propagation, and Mao et al. (2025) sought to improve diagnostic reliability by fusing external expert knowledge with data-driven graphs.  Gao et al. (2024) further contributed by constructing hierarchical causal graphs to identify propagation paths in coupled processes.  Despite these extensive advancements in embedding causal information, a critical gap persists: existing GNN-based diagnostic methods predominantly rely on message-passing mechanisms that aggregate information solely from immediate or low-order neighbor nodes.  In complex industrial processes, however, faults often propagate through long-range causal chains spanning multiple variables and time steps.  Current approaches fail to effectively model this long-range propagation, often suffering from the over-smoothing problem when stacking layers, which severely limits their ability to backtrack the true root cause when it is distant from the observed symptom.
Motivated by the above limitations, we propose MGCCAN, a unified framework that couples multiscale causal discovery with structure-aware graph representation learning for robust root cause diagnosis in industrial processes.  Given multivariate process measurements, we first perform wavelet-based multiscale denoising, where raw signals are decomposed across scales, small coefficients are suppressed by scale-wise thresholding, and the filtered series is reconstructed to attenuate stochastic noise while preserving process-relevant variations. Building upon the denoised data, we reconstruct a directed causal graph via a neural Granger causal discovery paradigm that learns a causal attention matrix through node-wise forecasting: each target variable is predicted from a weighted mixture of historical windows of all variables, and the learned attention weights are thresholded to infer directed edges, followed by a pruning strategy to remove spurious links and enforce acyclicity. Different from single-resolution causality modeling, the forecasting backbone is instantiated with a Past-Decomposable-Mixing (PDM) architecture that down-samples the past observations into multiple temporal scales and performs progressive multiscale mixing, enabling the model to disentangle fine-scale fluctuations from coarse-scale trends when estimating directional dependencies. The discovered causal graph is then embedded as a structural prior into a hierarchical graph convolution attention network that performs state prediction by aggregating features along causal paths rather than only immediate neighbors;  multiscale temporal convolutions and hierarchical attention are used to fuse information across both scales and paths, thereby capturing long-range propagation patterns in complex industrial networks. Finally, instead of relying on rigid limit checking, we monitor prediction residuals using MS-PCA combined with the GLR hypothesis test, providing statistically grounded fault decisions under uncertainty.
The main contributions of this paper are summarized as follows:
(1) We propose a novel diagnostic framework, termed Graph Convolution Attention Network with Multiscale Neural Granger Causality (MGCCAN), which seamlessly integrates multiscale causal discovery with structure-aware graph representation learning to achieve robust root cause diagnosis in industrial processes.
(2) We introduce a neural Granger causal discovery model built upon a Past-Decomposable-Mixing (PDM) architecture. By explicitly disentangling microscopic seasonal components from macroscopic trend components in time series, this model reconstructs a robust system causal graph from noisy data, effectively addressing the limitations of conventional approaches that overlook causal dependencies across different temporal scales and are prone to inferring spurious causal links.
(3) The discovered causal graph is incorporated as a structural prior into a hierarchical graph convolution attention network, enabling process state prediction through feature aggregation along causal paths. This design captures long-range fault propagation patterns in complex industrial networks, overcoming the shortcomings of existing graph neural network methods that primarily focus on immediate neighbors while neglecting distant causal influences.
(4) Prediction residuals are monitored using Multi-scale Principal Component Analysis (MS-PCA) combined with the Generalized Likelihood Ratio (GLR) test, providing statistically rigorous fault decisions under uncertainty and replacing rigid threshold-based detection schemes.
(5) A root cause localization mechanism based on causal graph backtracking is developed, significantly enhancing localization accuracy and interpretability in practical industrial scenarios.

The remainder of this paper is organized as follows. Section 2 provides essential background knowledge, including notations, problem formulation, Granger causality, and graph neural networks. Section 3 details the proposed MGCCAN framework, encompassing multiscale neural Granger causality discovery, causality-guided sequence prediction, residual-based fault detection using MS-PCA and GLR testing, and root cause localization via causal graph backtracking. Section 4 presents comprehensive case studies on the Continuous Stirred Tank Reactor (CSTR) and Tennessee Eastman (TE) benchmark processes to validate the effectiveness of the proposed method. Finally, Section 5 concludes the paper and discusses potential directions for future research.

## 2. Background Knowledge

This section introduces the fundamental concepts and notations used throughout this paper. We first define the problem formulation and establish the mathematical notations. Then, we review the theoretical foundations of Granger causality and graph neural networks, which serve as the building blocks of our proposed MGCCAN framework.

### 2.1 Notations and Problem Formulation

#### 2.1.1 Notations

Let $X \in \mathbb{R}^{T \times N}$ denote the multivariate time series data collected from an industrial process, where $T$ is the total number of timestamps and $N$ is the number of monitoring variables (sensors). At a specific timestamp $t$, the system status is represented by a vector $\mathbf{x}_t = [x_{t,1}, x_{t,2}, \dots, x_{t,N}]^\top \in \mathbb{R}^N$, where $x_{t,i}$ denotes the measurement of the $i$-th variable at time $t$.

We define a causal graph as a directed acyclic graph (DAG), denoted by $\mathcal{G} = (\mathcal{V}, \mathcal{E}, \mathbf{A})$. Here:
- $\mathcal{V} = \{v_1, v_2, \dots, v_N\}$ represents the set of nodes corresponding to the $N$ process variables.
- $\mathcal{E} \subseteq \mathcal{V} \times \mathcal{V}$ is the set of directed edges representing causal relations between variables.
- $\mathbf{A} \in \mathbb{R}^{N \times N}$ is the weighted adjacency matrix, where $A_{ij} > 0$ indicates a causal influence from variable $j$ to variable $i$, and $A_{ij} = 0$ otherwise.

For time series prediction tasks, we use a sliding window of length $w$ to capture historical information. Given a historical window $\mathbf{X}_{t-w:t-1} = [\mathbf{x}_{t-w}, \mathbf{x}_{t-w+1}, \dots, \mathbf{x}_{t-1}] \in \mathbb{R}^{w \times N}$, the goal is to predict the current state $\hat{\mathbf{x}}_t$. The prediction residual is defined as $\mathbf{e}_t = \mathbf{x}_t - \hat{\mathbf{x}}_t \in \mathbb{R}^N$.

#### 2.1.2 Problem Formulation

The problem of root cause diagnosis in industrial processes can be decomposed into three interconnected sub-tasks: causal structure learning, fault detection, and root cause localization.

**Task 1: Causal Structure Learning.** Given the normal operating data $X_{\text{normal}} \in \mathbb{R}^{T_n \times N}$, where $T_n$ denotes the number of samples under normal conditions, the objective is to learn the underlying causal adjacency matrix $\mathbf{A}$ that reflects the physical and control logic of the industrial system. Unlike traditional single-scale methods, our approach aims to capture causal dependencies across multiple time scales. Formally, we seek a mapping function:
$$f_{\text{structure}}: X_{\text{normal}} \rightarrow \mathbf{A}$$
such that the learned causal graph $\mathcal{G}$ faithfully represents the true causal relationships among process variables while suppressing spurious correlations induced by noise and confounding factors.

**Task 2: Fault Detection.** Based on the learned causal graph $\mathcal{G}$ and historical observations, we aim to train a predictor $f_{\text{pred}}(\mathbf{X}_{t-w:t-1}; \mathbf{A})$ that forecasts the current state $\hat{\mathbf{x}}_t$. A statistical monitoring index $J(\mathbf{e}_t)$, derived from multi-scale principal component analysis (MS-PCA) and the generalized likelihood ratio (GLR) test, is computed on the prediction residuals. A fault is detected at time $t$ if:
$$\text{Status}_t = \begin{cases} \text{Faulty}, & \text{if } J(\mathbf{e}_t) > J_{\text{th}} \\ \text{Normal}, & \text{otherwise} \end{cases}$$
where $J_{\text{th}}$ is the control limit determined by a specified significance level.

**Task 3: Root Cause Diagnosis.** Once a fault is detected at time $t_f$, the objective is to identify a subset of variables $\mathcal{V}_{\text{rc}} \subset \mathcal{V}$ that constitute the root causes of the anomaly. This is achieved by combining contribution analysis with causal graph backtracking. Specifically, we first compute the fault contribution index (FCI) for each variable:
$$\text{FCI}_i = \frac{1}{|W_f|} \sum_{t \in W_f} \frac{e_{t,i}^2}{\sum_{j=1}^N e_{t,j}^2}$$
where $W_f$ denotes the fault window. Variables with high FCI values form a candidate set $\mathcal{C}$. The root causes are then identified as the source nodes in the causal subgraph induced by $\mathcal{C}$:
$$\mathcal{V}_{\text{rc}} = \{i \in \mathcal{C} \mid \nexists j \in \mathcal{C}, j \neq i, \text{ s.t. } A_{ji} = 1\}$$

### 2.2 Granger Causality

Granger causality (GC) is a fundamental concept for inferring directional dependencies between time series based on predictability. The core idea, originally proposed by Clive Granger (1969), is that a variable $X$ Granger-causes another variable $Y$ if past values of $X$ contain information that helps predict $Y$ beyond what is contained in past values of $Y$ alone.

#### 2.2.1 Traditional Linear Granger Causality

In the classical linear setting, consider two stationary time series $\{x_t\}$ and $\{y_t\}$. The Granger causality from $X$ to $Y$ is typically assessed using vector autoregressive (VAR) models. A bivariate VAR model of order $p$ is given by:
$$y_t = \sum_{k=1}^{p} \alpha_k y_{t-k} + \sum_{k=1}^{p} \beta_k x_{t-k} + \epsilon_t$$
where $\alpha_k$ and $\beta_k$ are the autoregressive coefficients, and $\epsilon_t$ is the residual error. The null hypothesis $H_0: \beta_1 = \beta_2 = \cdots = \beta_p = 0$ states that $X$ does not Granger-cause $Y$. This hypothesis is typically tested using an F-test comparing the restricted model (without $X$) and the unrestricted model (with $X$):
$$F = \frac{(\text{RSS}_r - \text{RSS}_u) / p}{\text{RSS}_u / (T - 2p - 1)}$$
where $\text{RSS}_r$ and $\text{RSS}_u$ denote the residual sum of squares for the restricted and unrestricted models, respectively.

For multivariate systems with $N$ variables, the VAR model extends to:
$$\mathbf{x}_t = \sum_{k=1}^{p} \mathbf{W}_k \mathbf{x}_{t-k} + \boldsymbol{\epsilon}_t$$
where $\mathbf{W}_k \in \mathbb{R}^{N \times N}$ are coefficient matrices. The entry $(i,j)$ of $\mathbf{W}_k$ quantifies the influence of the $j$-th variable at lag $k$ on the $i$-th variable.

#### 2.2.2 Neural Granger Causality

While traditional linear GC methods are well-established, they are inadequate for capturing the complex nonlinear dynamics prevalent in industrial processes. Neural Granger Causality (NGC) extends the classical framework by replacing linear models with neural networks, enabling the discovery of nonlinear causal relationships.

In the NGC framework, separate neural network predictors $\{f_{\theta_i}\}_{i=1}^{N}$ are trained for each target variable $x_i$. The causal influence from variable $j$ to variable $i$ is quantified by analyzing how the historical values of $x_j$ contribute to predicting $x_i$. A common approach involves learning a sparse causal adjacency matrix $\mathbf{A}$ through regularized optimization:
$$\min_{\mathbf{A}, \boldsymbol{\theta}} \frac{1}{T} \sum_{t=1}^{T} \sum_{i=1}^{N} \mathcal{L}\left(x_{t,i}, f_{\theta_i}(\mathbf{X}_{t-w:t-1} \odot \mathbf{A}_{:,i})\right) + \lambda \|\mathbf{A}\|_1$$
where $\mathcal{L}(\cdot)$ is a prediction loss (e.g., mean squared error), $\odot$ denotes element-wise multiplication that masks inputs according to the causal matrix, and the $\ell_1$ regularization term $\lambda \|\mathbf{A}\|_1$ promotes sparsity in the learned causal graph.

#### 2.2.3 Multiscale Causality

A critical limitation of conventional GC methods, whether linear or neural, is their operation at a single temporal resolution. Real-world industrial processes, however, exhibit multiscale dynamics where causal relationships manifest differently across time scales. Microscopic fluctuations (high-frequency components) may reflect sensor noise or rapid transients, while macroscopic trends (low-frequency components) capture the underlying process dynamics.

To address this, multiscale causal analysis decomposes the original time series into components at different scales:
$$\mathbf{x}_t = \sum_{s=1}^{S} \mathbf{x}_t^{(s)}$$
where $\mathbf{x}_t^{(s)}$ represents the component at scale $s$. Causal relationships can then be analyzed at each scale independently or through scale-mixing mechanisms. This multiscale perspective enables more robust causal discovery by disentangling true causal effects from spurious correlations induced by common trends or high-frequency noise.

### 2.3 Graph Neural Networks

Graph Neural Networks (GNNs) provide a powerful framework for learning representations on graph-structured data, making them particularly suitable for modeling the complex interdependencies among process variables in industrial systems.

#### 2.3.1 Message Passing Mechanism

The fundamental operation in GNNs is the message passing paradigm, where node representations are iteratively updated by aggregating information from neighboring nodes. For a graph $\mathcal{G} = (\mathcal{V}, \mathcal{E})$ with node features $\mathbf{H}^{(0)} = [\mathbf{h}_1^{(0)}, \mathbf{h}_2^{(0)}, \dots, \mathbf{h}_N^{(0)}]^\top$, the $l$-th layer of a GNN updates node representations as:
$$\mathbf{h}_i^{(l)} = \text{UPDATE}^{(l)}\left(\mathbf{h}_i^{(l-1)}, \text{AGGREGATE}^{(l)}\left(\{\mathbf{h}_j^{(l-1)} : j \in \mathcal{N}(i)\}\right)\right)$$
where $\mathcal{N}(i)$ denotes the set of neighbors of node $i$, AGGREGATE is a permutation-invariant function (e.g., sum, mean, or max), and UPDATE combines the aggregated neighborhood information with the node's own representation.

#### 2.3.2 Graph Convolutional Networks

Graph Convolutional Networks (GCNs) implement the message passing mechanism through spectral or spatial convolutions. In the spatial domain, a GCN layer with adjacency matrix $\mathbf{A}$ performs:
$$\mathbf{H}^{(l)} = \sigma\left(\hat{\mathbf{A}} \mathbf{H}^{(l-1)} \mathbf{W}^{(l)}\right)$$
where $\hat{\mathbf{A}} = \tilde{\mathbf{D}}^{-1/2}(\mathbf{A} + \mathbf{I})\tilde{\mathbf{D}}^{-1/2}$ is the normalized adjacency matrix with self-loops, $\tilde{\mathbf{D}}$ is the degree matrix of $\mathbf{A} + \mathbf{I}$, $\mathbf{W}^{(l)} \in \mathbb{R}^{d_{l-1} \times d_l}$ is the learnable weight matrix, and $\sigma(\cdot)$ is a nonlinear activation function.

#### 2.3.3 Graph Attention Networks

Graph Attention Networks (GATs) introduce attention mechanisms to assign different importance weights to different neighbors, enabling more flexible and adaptive aggregation. For node $i$, the attention coefficient with neighbor $j$ is computed as:
$$e_{ij} = \text{LeakyReLU}\left(\mathbf{a}^\top [\mathbf{W}\mathbf{h}_i \| \mathbf{W}\mathbf{h}_j]\right)$$
where $\mathbf{W} \in \mathbb{R}^{d' \times d}$ is a shared linear transformation, $\mathbf{a} \in \mathbb{R}^{2d'}$ is the attention parameter vector, and $\|$ denotes concatenation. The attention weights are then normalized using softmax:
$$\alpha_{ij} = \text{softmax}_j(e_{ij}) = \frac{\exp(e_{ij})}{\sum_{k \in \mathcal{N}(i)} \exp(e_{ik})}$$
The updated node representation is computed as:
$$\mathbf{h}_i^{(l)} = \sigma\left(\sum_{j \in \mathcal{N}(i)} \alpha_{ij} \mathbf{W} \mathbf{h}_j^{(l-1)}\right)$$

GATv2 further improves upon the original GAT by modifying the attention computation to be more expressive:
$$e_{ij} = \mathbf{a}^\top \text{LeakyReLU}\left(\mathbf{W} [\mathbf{h}_i \| \mathbf{h}_j]\right)$$
This modification allows the attention mechanism to compute dynamic attention for any pair of nodes, rather than being limited to a static ranking.

#### 2.3.4 Causal-Constrained Graph Neural Networks

In the context of root cause diagnosis, we leverage the learned causal graph $\mathcal{G}$ as a structural prior to constrain information propagation in GNNs. Instead of learning the graph structure from data or using a fully-connected graph, we fix the adjacency matrix to the causal adjacency matrix $\mathbf{A}$ discovered in the causal learning phase. This ensures that:
1. Information flows only along causally justified pathways, enhancing interpretability.
2. The model is prevented from exploiting spurious correlations that may arise during fault conditions.
3. The causal structure provides a principled basis for backtracking fault propagation paths during diagnosis.

By combining the expressive power of GNNs with the interpretability of causal graphs, our framework achieves both accurate prediction and transparent root cause localization.

## 3. Methodology

### 3.1. Neural Granger Causality Discovery
#### 3.1.1. 
#### 3.1.2. Multiscale Neural Granger Causality Discovery


### 3.2. Causality-Guided Sequence Prediction
#### 3.2.1. Causality-Constrained Encoder Architecture
#### 3.2.2. Sequence Prediction and Denormalization

### 3.3. Residual Fault Detection
#### 3.3.1. Residual Generation and PCA Modeling
#### 3.3.2. Fault Monitoring with Generalized Likelihood Ratio (GLR) Test

### 3.4. Root Cause Diagnosis

## 4. Case Study

### 4.1. CSTR System
#### 4.1.1. Process description of the CSTR system
#### 4.1.2. Incipient fault diagnose results

### 4.2. TE System
#### 4.2.1. Process description of the TE process system
#### 4.2.2. Validation of the MGCCAN Method
#### 4.2.3. Incipient fault diagnose results

## 5. Conclusion


## 6. References
Yu, Q., Li, Q., Li, L., & Wang, Y. (2024). A survey of data-driven fault-diagnosis methods for large-scale industrial production processes. Chinese Journal of Engineering, 46(5).

Wieland, U., Ihlenfeldt, S., & Munkelt, T. (2024). Root Cause Analysis in Industrial Manufacturing: A Scoping Review of Current Research, Challenges and the Promises of AI-Driven Approaches. Journal of Manufacturing and Materials Processing, 8(6), 277.

Wang, S., et al. (2023). Root cause diagnosis for complex industrial process faults via spatiotemporal coalescent based time series prediction and optimized Granger causality. IEEE Transactions on Industrial Informatics.

Ren, M., Jiang, Q., Zhou, C., et al. (2024). An Equipment Anomaly Diagnosis Method Based on Deep Learning. Journal of Circuits, Systems and Computers.

Li, Z., et al. (2025). Research Progress on Data-Driven Industrial Fault Diagnosis Methods. Sensors, 25(9), 2952.

Zhang, H., Peng, K., & Ma, L. (2023). A systematic nonstationary causality analysis framework for root cause diagnosis of faults in manufacturing processes. Control Engineering Practice, 131, 105404.

Li, Z., et al. (2025). Research Progress on Data-Driven Industrial Fault Diagnosis Methods. Sensors, 25(9). 

Wang, Y., et al. (2022). A deep learning methodology based on adaptive multiscale CNN and enhanced highway LSTM for industrial process fault diagnosis. Reliability Engineering & System Safety, 220, 108304.

Wieland, U., et al. (2024). Root Cause Analysis in Industrial Manufacturing: A Scoping Review of Current Research, Challenges and the Promises of AI-Driven Approaches. Journal of Manufacturing and Materials Processing, 8(6). 

Ramírez-Sanz, J. M., et al. (2023). Semi-supervised learning for industrial fault detection and diagnosis: A systemic review. ISA Transactions, 143, 255-270. 

* **(Ge et al., 2017)** Ge, Z., Song, Z., & Gao, F. (2017). Review of recent research on data-based process monitoring. *Industrial & Engineering Chemistry Research*, 56(48), 14004-14022. 
* **(Golyadkin et al., 2024)** Golyadkin, M., et al. (2024). Plug-and-Play Unsupervised Fault Detection and Diagnosis for Complex Industrial Monitoring. *Proceedings of the IJCAI*, 8669-8673.
* **(Drgoňa et al., 2023)** Drgoňa, J., et al. (2023). All you need is data: A survey of data-driven control and monitoring of industrial processes. *Annual Reviews in Control*. 

* **(Alcala & Qin, 2009)** Alcala, C. F., & Qin, S. J. (2009). Reconstruction-based contribution for process monitoring. *Automatica*, 45(7), 1593-1600. 

* **(Alcala & Qin, 2011)** Alcala, C. F., & Qin, S. J. (2011). Generalized reconstruction-based contributions for fault diagnosis. *AIChE Journal*, 57(9), 2412-2420.

* **(Li et al., 2014)** Li, G., Qin, S. J., & Chai, T. (2014). Multi-directional reconstruction-based contributions for root-cause diagnosis of dynamic processes. *IEEE Transactions on Industrial Informatics*, 10(2).

* **(Harrou et al., 2013)** Harrou, F., Nounou, F., & Nounou, M. (2013). A statistical fault detection strategy using PCA-based GLR hypothesis testing. *Journal of Loss Prevention in the Process Industries*. 

* **(Kim et al., 2023)** Kim, J., et al. (2023). Robust fault detection and isolation under measurement noise using statistical hypothesis testing. *Control Engineering Practice*.

* **(Patton & Chen, 1994)** Patton, R. J., & Chen, J. (1994). Review of parity space approaches to fault diagnosis for aerospace systems. *Journal of Guidance, Control, and Dynamics*. 

* **(Mnassri et al., 2024)** Mnassri, B., et al. (2024). Enhanced GLR Test for Fault Detection in Non-Gaussian Industrial Processes. *IEEE Transactions on Instrumentation and Measurement*. 

* **(Shang et al., 2023)** Shang, J., et al. (2023). Fast recursive generalized likelihood ratio test for fault detection. *Automatica*.

Wieland, U., Ihlenfeldt, S., & Munkelt, T. (2024). Root Cause Analysis in Industrial Manufacturing: A Scoping Review of Current Research, Challenges and the Promises of AI-Driven Approaches. Journal of Manufacturing and Materials Processing, 8(6), 277.

Ren, S., et al. (2025). Causality in Process Systems Engineering: Fundamentals, Applications, and Emerging Trends. Computers & Chemical Engineering.

Zhang, H., Peng, K., & Ma, L. (2023). A systematic nonstationary causality analysis framework for root cause diagnosis of faults in manufacturing processes. Control Engineering Practice, 131, 105404.

Wang, S., et al. (2023). Root cause diagnosis for complex industrial process faults via spatiotemporal coalescent based time series prediction and optimized Granger causality. IEEE Transactions on Industrial Informatics.

Bao, L., et al. (2024). Causal Discovery for Topology Reconstruction in Industrial Chemical Processes. Industrial & Engineering Chemistry Research.

Chen, X., et al. (2023). A Novel Fault Diagnosis Framework for Industrial Production Processes Based on Causal Network Inference. Industrial & Engineering Chemistry Research.

Li, Z., et al. (2025). Research, application, and challenges of causal inference in industrial fault diagnosis: A survey. Engineering Applications of Artificial Intelligence.

Gao, Y., et al. (2024). Hierarchical Causal Graph-Based Fault Root Cause Diagnosis and Propagation Path Identification for Complex Industrial Process Monitoring. IEEE Transactions on Instrumentation and Measurement.

Wu, J., et al. (2023). Root cause analysis of industrial faults based on binary extreme gradient boosting and temporal causal discovery network. Chemometrics and Intelligent Laboratory Systems.

Yu, Q., Li, Q., Li, L., & Wang, Y. (2024). A survey of data-driven fault-diagnosis methods for large-scale industrial production processes. Chinese Journal of Engineering, 46(5).

Jiang, W., et al. (2025). Spatial-temporal adaptive causality graph-based fault root cause location method for time-varying industrial process. Advanced Engineering Informatics.

Wu, X., et al. (2024). Data-driven dynamic causality analysis of industrial systems using interpretable machine learning and process mining. Journal of Intelligent Manufacturing.

Gong, Y., et al. (2024). Interactive and Intelligent Root Cause Analysis in Manufacturing with Causal Bayesian Networks and Knowledge Graphs. arXiv preprint.

Wang, S., et al. (2024). TimeMixer: Decomposable Multiscale Mixing for Time Series Forecasting. International Conference on Learning Representations (ICLR).
Liu, S., et al. (2022). Pyraformer: Low-Complexity Pyramidal Attention for Long-Range Time Series Modeling and Forecasting. International Conference on Learning Representations (ICLR).
Zhou, T., et al. (2022). FEDformer: Frequency Enhanced Decomposed Transformer for Long-term Series Forecasting. International Conference on Machine Learning (ICML).
Sun, Y., et al. (2024). Pathformer: Multi-scale Transformers with Adaptive Pathways for Time Series Forecasting. International Conference on Learning Representations (ICLR).
Shabani, A., et al. (2023). Scaleformer: Iterative Multi-scale Refinement Network for Time Series Forecasting. International Conference on Learning Representations (ICLR).
Wang, H., et al. (2023). MICN: Multi-scale Isotropic Convolutional Network for Time Series Forecasting. International Conference on Learning Representations (ICLR).
Zhang, Y., & Yan, J. (2023). Crossformer: Transformer Utilizing Cross-Dimension Dependency for Multivariate Time Series Forecasting. International Conference on Learning Representations (ICLR).
Zhang, K., et al. (2025). Explainable Federated Bayesian Causal Inference and Its Application in Advanced Manufacturing. arXiv preprint.

[综述/入门] Chen, Z., et al. (2021). Graph neural network-based fault diagnosis: a review. arXiv. (经典综述)

[综述/最新] (2025). Review on Graph Neural Networks for Process Soft Sensor Development... Industrial & Engineering Chemistry Research. (ACS顶刊最新综述)

[交互感知] Chen, D., et al. (2023). Interaction-Aware Graph Neural Networks for Fault Diagnosis... IEEE TNNLS.

[可训练邻接矩阵] Kovalenko, A., et al. (2024). Graph Neural Networks with Trainable Adjacency Matrices... IEEE Transactions.

[因果干预] Liu, R., et al. (2024). Causal Intervention Graph Neural Network... Reliability Engineering & System Safety.

[注意力机制] Wang, H., et al. (2023). Causal-Trivial Attention Graph Neural Network... IEEE TII.

[GAT+Granger] Liu, Y., & Jafarpour, B. (2024). Graph Attention Network with Granger Causality Map... Computers & Chemical Engineering.

[层次化图] Gao, Y., et al. (2024). Hierarchical Causal Graph-Based Fault Root Cause Diagnosis... IEEE TIM.

[多尺度GCN] Gan, M., et al. (2024). Multi-Scale Graph Convolution Filtering... arXiv.

[知识融合] Mao, L., et al. (2025). Knowledge Fusion Graph Neural Network... Journal of Water Process Engineering.

[因果解耦] (2024). Causal Disentangled Graph Neural Network... IEEE TII.

[类别不平衡] Lu, W., et al. (2024). Enhancing Fault Diagnosis in Mechanical Systems with Graph Neural Networks... Mathematics.

[通用指导] Li, T., et al. (2022). The emerging graph neural networks for intelligent fault diagnostics... Mechanical Systems and Signal Processing.

[贝叶斯GNN] (2024). Bayesian Hierarchical Graph Neural Networks... Sensors.

[层次化因果] Wang, J. G., et al. (2024). A Hierarchical Granger Causality Analysis Framework... Computers & Chemical Engineering.