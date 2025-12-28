### 1. Introduction
工业过程故障诊断的重要性。
现有方法的局限性（传统格兰杰因果忽略多尺度特性、现有GNN忽略因果结构、单纯的数据驱动缺乏可解释性）。
本文的动机（Motivation）：结合多尺度特性挖掘鲁棒的因果关系，并利用图注意力网络进行精准预测和诊断。
主要贡献（Contributions）：
提出一种结合 TimeMixer PDM 块的神经格兰杰因果发现方法。
构建基于因果路径的图卷积注意力网络（FD-GAT）进行状态预测。
融合 MS-PCA 和 GLR 进行鲁棒的故障检测。
提出基于因果图和预测残差的根因回溯机制。




### Section 2 Problem Definition

这一部分是审稿人判断你数学严谨性的关键。你需要定义清楚输入是什么、图是什么、目标是什么。

**建议内容如下（你可以直接参考修改）：**

#### 2. Problem Definition and Preliminaries

In this section, we provide the formal definition of the industrial fault diagnosis problem and introduce the necessary notations used throughout this paper.

**2.1. Notations**

Let (X \in \mathbb{R}^{T \times N}) denote the multivariate time series data collected from an industrial process, where (T) is the total number of timestamps and (N) is the number of monitoring variables (sensors). At a specific timestamp (t), the system status is represented by a vector (x_t = [x_{t,1}, x_{t,2}, \dots, x_{t,N}]^\top \in \mathbb{R}^N).

We define a causal graph as a directed acyclic graph (DAG), denoted by (\mathcal{G} = (\mathcal{V}, \mathcal{E}, A)). Here, (\mathcal{V} = {v_1, \dots, v_N}) represents the set of nodes corresponding to the (N) variables. (\mathcal{E}) is the set of edges representing causal relations. (A \in \mathbb{R}^{N \times N}) is the weighted adjacency matrix, where (A_{ij} > 0) indicates a causal influence from variable (j) to variable (i), and (A_{ij} = 0) otherwise.

**2.2. Problem Formulation**

The problem of root cause diagnosis in this study is decomposed into three sub-tasks: causal structure learning, fault detection, and root cause localization.

* **Task 1: Causal Structure Learning.** Given the normal operating data (X_{normal}), the goal is to learn the underlying causal adjacency matrix (A) that reflects the physical and control logic of the system. Unlike traditional methods, we aim to capture causal dependencies across multiple time scales. Formally, we seek a mapping function (f_{structure}: X_{normal} \to A).
* **Task 2: Fault Detection.** We aim to train a predictor (f_{pred}(x_{t-w:t-1}; A)) that predicts the current state (\hat{x}_t) based on a historical window (w) and the learned causal graph (A). A residual vector (e_t = |x_t - \hat{x}*t|) is computed. A fault is detected at time (t) if a statistical index (J(e_t)) (derived from MS-PCA and GLR) exceeds a threshold (J*{th}).
  [
  \text{Status}*t = \begin{cases} \text{Faulty}, & \text{if } J(e_t) > J*{th} \ \text{Normal}, & \text{otherwise} \end{cases}
  ]
* **Task 3: Root Cause Diagnosis.** Once a fault is detected at time (t_f), the objective is to identify a subset of variables (\mathcal{V}*{rc} \subset \mathcal{V}) that are the origin of the anomaly. This is achieved by maximizing a scoring function (S(v_i | e*{t_f}, A)) which measures the contribution of each variable to the fault propagation network.

---

### 详细撰写指导：Section 3 Methodology 核心融合点

这部分你需要清晰地描述你是如何把 **RUN** 和 **TimeMixer** 结合的。

**写作思路：**

1. **3.2.2 TimeMixer Backbone (The Innovation Point):**

   * 在 **RUN** (Neural Granger) 原文中，它使用了一个简单的 Encoder 或者 DLinear 来提取特征。
   * 你需要写明：工业数据具有多尺度特性（Multiscale properties），即微观的传感器噪声和宏观的趋势变化。因此，我们替换了普通的 Encoder，采用了 **TimeMixer** 中的 **Past-Decomposable-Mixing (PDM)** 模块。
   * **描述：** 输入序列 (X) 首先通过平均池化（Average Pooling）被下采样为 (M) 个尺度。然后，PDM 模块利用 **Season-Mixing** (Bottom-up) 和 **Trend-Mixing** (Top-down) 分别处理季节项和趋势项。
   * **公式化：** 参考 TimeMixer 的公式 (1) - (5)，但要说明这些提取出的多尺度特征 (H_{mix}) 将被送入格兰杰因果判别层。

2. **3.2.3 Neural Granger Discovery:**

   * 接上一步，利用提取的 (H_{mix}) 进行预测重构。参考 **RUN** 的逻辑，使用一个稀疏约束的邻接矩阵 (A) 来调节不同变量历史信息对当前变量预测的贡献。
   * 损失函数需包含预测误差（MSE）和稀疏惩罚项（L1 norm on (A)）。

3. **3.3 FD-GAT Prediction:**

   * 拿到图 (A) 之后，不要直接用 GCN。要强调使用 **FD-GAT** 的逻辑：即基于 **Causal Paths**（因果路径）的卷积。
   * 强调这一点是为了利用因果图的解释性，避免图卷积网络中的过平滑问题，并聚焦于故障传播路径。

4. **3.4 Fault Detection (PCA + GLR):**

   * 这里是 @PCA_wavelets_high dimension_TEP.md 的主场。
   * 逻辑是：GNN 预测得到的残差 (e_t) 依然可能含有噪声。因此，对 (e_t) 进行多尺度小波分解，针对分解后的系数做 PCA 建模，最后用 GLR (Generalized Likelihood Ratio) 做假设检验。
   * **亮点：** 这种组合（GNN Residual + MS-PCA + GLR）大大降低了误报率（False Alarm Rate）。

---

### 下一步建议

1. **完善 Methodology 的草稿**：按照上述 3.1 - 3.5 的结构填充内容。特别是 TimeMixer 和 Neural Granger 的结合部分，画一个草图（不用太好看，逻辑对就行），有助于你写文字描述。
2. **符号统一**：检查一下，TimeMixer 用的是 (x^l_m)，RUN 用的是 (X)，FD-GAT 用的是 (h_j^l)。你在 Section 2 定义好符号后，全文要统一，不要混用。
3. **检查引用**：在写 Method 时，明确指出“Inspired by [TimeMixer], we design...”，保持学术诚信。

你可以先按照这个大纲修改你的《写好的论文内容.md》，特别是把 Problem Definition 补充进去。完成后发给我，我再帮你润色 Methodology 的具体技术细节。
