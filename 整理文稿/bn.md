## 2. 背景知识

### 2.1 符号与问题定义

#### 2.1.1 符号说明

设 $X \in \mathbb{R}^{T \times N}$ 表示从工业过程中收集的多变量时间序列数据，其中 $T$ 为总时间戳数，$N$ 为监测变量（传感器）数。在特定时间戳 $t$ 处，系统状态由向量 $\mathbf{x}_t = [x_{t,1}, x_{t,2}, \dots, x_{t,N}]^\top \in \mathbb{R}^N$ 表示，其中 $x_{t,i}$ 表示变量 $i$ 在时间 $t$ 的测量值。

定义因果图为有向无环图（DAG），记作 $\mathcal{G} = (\mathcal{V}, \mathcal{E}, \mathbf{A})$。其中：

- $\mathcal{V} = \{v_1, v_2, \dots, v_N\}$ 表示与 $N$ 个过程变量对应的节点集合；
- $\mathcal{E} \subseteq \mathcal{V} \times \mathcal{V}$ 为表示变量间因果关系的定向边集；
- $\mathbf{A} \in \mathbb{R}^{N \times N}$ 为加权邻接矩阵，当 $A_{ij} > 0$ 时表示变量 $j$ 对变量 $i$ 的因果影响，否则 $A_{ij} = 0$。

对于时间序列预测任务，使用长度为 $w$ 的滑动窗口捕获历史信息。给定历史窗口 $\mathbf{X}_{t-w:t-1} = [\mathbf{x}_{t-w}, \mathbf{x}_{t-w+1}, \dots, \mathbf{x}_{t-1}] \in \mathbb{R}^{w \times N}$，目标是预测当前状态 $\hat{\mathbf{x}}_t$。预测残差定义为 $\mathbf{e}_t = \mathbf{x}_t - \hat{\mathbf{x}}_t \in \mathbb{R}^N$。

#### 2.1.2 问题定义

工业过程的根因诊断问题可分解为三个相互关联的子任务：因果结构学习、故障检测和根因定位。

**任务1：因果结构学习**。给定正常运行数据 $X_{\text{normal}} \in \mathbb{R}^{T_n \times N}$，其中 $T_n$ 为正常工况下的样本数，目标是学习反映工业系统物理和控制逻辑的底层因果邻接矩阵 $\mathbf{A}$。与传统的单尺度方法不同，我们的方法旨在捕捉跨多个时间尺度的因果依赖。形式化地，我们寻求一个映射函数：
$$f_{\text{structure}}: X_{\text{normal}} \rightarrow \mathbf{A}$$
使得学习到的因果图 $\mathcal{G}$ 忠实反映过程变量间的真实因果关系，同时抑制由噪声和混杂因素引起的虚假关联。

**任务2：故障检测**。基于学习的因果图 $\mathcal{G}$ 和历史观测值，训练预测器 $f_{\text{pred}}(\mathbf{X}_{t-w:t-1}; \mathbf{A})$ 预测当前状态 $\hat{\mathbf{x}}_t$。根据多尺度主成分分析（MS-PCA）和广义似然比（GLR）检验计算预测残差的统计监控指标 $J(\mathbf{e}_t)$。若满足下式，则在时间 $t$ 检测到故障：
$$\text{Status}_t = \begin{cases} \text{Faulty}, & \text{if } J(\mathbf{e}_t) > J_{\text{th}} \\ \text{Normal}, & \text{otherwise} \end{cases}$$
其中 $J_{\text{th}}$ 是根据指定显著性水平确定的控制限。

**任务3：根因诊断**。一旦在时间 $t_f$ 检测到故障，目标即确定构成异常根因的变量子集 $\mathcal{V}_{\text{rc}} \subset \mathcal{V}$。这通过将贡献分析与因果图回溯相结合实现。具体而言，首先计算各变量的故障贡献指数：
$$\text{FCI}_i = \frac{1}{|W_f|} \sum_{t \in W_f} \frac{e_{t,i}^2}{\sum_{j=1}^N e_{t,j}^2}$$
其中 $W_f$ 表示故障窗口。具有高 FCI 值的变量构成候选集 $\mathcal{C}$。根因是在由 $\mathcal{C}$ 诱导的因果子图中识别的源节点：
$$\mathcal{V}_{\text{rc}} = \{i \in \mathcal{C} \mid \nexists j \in \mathcal{C}, j \neq i, \text{ s.t. } A_{ji} = 1\}$$

### 2.2 格兰杰因果关系

格兰杰因果关系（GC）是基于可预测性推断时间序列间定向依赖的基本概念。Clive Granger（1969）最初提出的核心思想是，若变量 $X$ 的过去值包含有助于预测变量 $Y$ 的信息，而这些信息无法仅通过 $Y$ 自身的过去值获取，则 $X$ 格兰杰导致 $Y$。

#### 2.2.1 传统线性格兰杰因果关系

在经典线性设定下，考虑两个平稳时间序列 $\{x_t\}$ 与 $\{y_t\}$。从 $X$ 到 $Y$ 的格兰杰因果通常使用向量自回归（VAR）模型评估。阶数为 $p$ 的二元 VAR 模型为：
$$y_t = \sum_{k=1}^{p} \alpha_k y_{t-k} + \sum_{k=1}^{p} \beta_k x_{t-k} + \epsilon_t$$
其中 $\alpha_k$ 与 $\beta_k$ 为自回归系数，$\epsilon_t$ 为残差误差。零假设 $H_0: \beta_1 = \beta_2 = \cdots = \beta_p = 0$ 表示 $X$ 不格兰杰导致 $Y$。通常使用 F 检验比较无约束模型（含 $X$）与有约束模型（不含 $X$）来检验该假设：
$$F = \frac{(\text{RSS}_r - \text{RSS}_u) / p}{\text{RSS}_u / (T - 2p - 1)}$$
其中 $\text{RSS}_r$ 与 $\text{RSS}_u$ 分别为有约束与无约束模型的残差平方和。

对于具有 $N$ 个变量的多变量系统，VAR 模型扩展为：
$$\mathbf{x}_t = \sum_{k=1}^{p} \mathbf{W}_k \mathbf{x}_{t-k} + \boldsymbol{\epsilon}_t$$
其中 $\mathbf{W}_k \in \mathbb{R}^{N \times N}$ 为系数矩阵。$\mathbf{W}_k$ 的元素 $(i,j)$ 量化滞后 $k$ 时变量 $j$ 对变量 $i$ 的影响。

#### 2.2.2 神经格兰杰因果关系

尽管传统线性 GC 方法已成熟，但其不足以捕捉工业过程中普遍的复杂非线性动态。神经格兰杰因果关系（NGC）通过用神经网络替换线性模型扩展经典框架，实现非线性因果关系的发现。

在 NGC 框架中，每个目标变量 $x_i$ 均训练独立的神经网络预测器 $\{f_{\theta_i}\}_{i=1}^{N}$。通过分析变量 $x_j$ 的历史值对预测 $x_i$ 的贡献度来量化从变量 $j$ 到变量 $i$ 的因果影响。常用方法涉及通过正则化优化学习稀疏因果邻接矩阵 $\mathbf{A}$：
$$\min_{\mathbf{A}, \boldsymbol{\theta}} \frac{1}{T} \sum_{t=1}^{T} \sum_{i=1}^{N} \mathcal{L}\left(x_{t,i}, f_{\theta_i}(\mathbf{X}_{t-w:t-1} \odot \mathbf{A}_{:,i})\right) + \lambda \|\mathbf{A}\|_1$$
其中 $\mathcal{L}(\cdot)$ 为预测损失（如均方误差），$\odot$ 表示按因果矩阵屏蔽输入的元素乘积，$\ell_1$ 正则化项 $\lambda \|\mathbf{A}\|_1$ 促进学习因果图的稀疏性。

#### 2.2.3 多尺度因果关系

传统 GC 方法（无论是线性还是神经）的关键局限在于其在单一时间分辨率下操作。然而，实际工业过程呈现多尺度动态，其中因果关系在不同时间尺度上表现为不同模式。微观波动（高频分量）可能反映传感器噪声或快速瞬变，而宏观趋势（低频分量）捕捉底层过程动态。

为解决此问题，多尺度因果分析方法将原始时间序列分解为不同尺度的分量：
$$\mathbf{x}_t = \sum_{s=1}^{S} \mathbf{x}_t^{(s)}$$
其中 $\mathbf{x}_t^{(s)}$ 表示尺度 $s$ 的分量。随后可在各尺度独立或通过尺度混合机制分析因果关系。这种多尺度视角通过将真实因果效应与由共同趋势或高频噪声引起的虚假关联解耦，实现更鲁棒的因果发现。

### 2.3 图神经网络

图神经网络（GNNs）为图结构数据上的表征学习提供了强大框架，使其特别适合建模工业系统中过程变量间的复杂相互依赖。

#### 2.3.1 消息传递机制

GNNs 的基本操作是消息传递范式，通过聚合来自邻接节点的信息迭代更新节点表征。

#### 2.3.2 图卷积网络

图卷积网络（GCNs）通过谱或空间卷积实现消息传递机制。

#### 2.3.3 图注意力网络

图注意力网络（GATs）引入注意力机制，为不同邻接节点分配不同重要性权重，实现更灵活和自适应的聚合。对于节点 $i$，与邻接节点 $j$ 的注意力系数计算如下：
$$e_{ij} = \text{LeakyReLU}\left(\mathbf{a}^\top [\mathbf{W}\mathbf{h}_i \| \mathbf{W}\mathbf{h}_j]\right)$$
其中 $\mathbf{W} \in \mathbb{R}^{d' \times d}$ 为共享线性变换，$\mathbf{a} \in \mathbb{R}^{2d'}$ 为注意力参数向量，$\|$ 表示拼接。注意力权重随后通过 softmax 归一化：
$$\alpha_{ij} = \text{softmax}_j(e_{ij}) = \frac{\exp(e_{ij})}{\sum_{k \in \mathcal{N}(i)} \exp(e_{ik})}$$
更新后的节点表征计算如下：
$$\mathbf{h}_i^{(l)} = \sigma\left(\sum_{j \in \mathcal{N}(i)} \alpha_{ij} \mathbf{W} \mathbf{h}_j^{(l-1)}\right)$$
GATv2 进一步改进原始 GAT，通过修改注意力计算以增强表达能力：
$$e_{ij} = \mathbf{a}^\top \text{LeakyReLU}\left(\mathbf{W} [\mathbf{h}_i \| \mathbf{h}_j]\right)$$
这种修改允许注意力机制为任意节点对计算动态注意力，而不仅仅局限于静态排名。

#### 2.3.4 因果约束图神经网络

在根因诊断背景下，利用学习的因果图 $\mathcal{G}$ 作为结构先验，约束 GNNs 中的信息传播。我们不从数据中学习图结构或使用全连接图，而是通过因果学习阶段发现的因果邻接矩阵 $\mathbf{A}$ 来固定邻接矩阵。这确保：

1. 信息仅沿因果合理路径流动，增强可解释性。
2. 防止模型在故障条件下利用可能出现的虚假关联。
3. 因果结构为回溯诊断期间的故障传播路径提供原则依据。

通过结合 GNNs 的表达能力与因果图的可解释性，我们的框架实现了精准预测和透明根因定位。