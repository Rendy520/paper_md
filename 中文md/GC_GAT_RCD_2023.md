# 基于格兰杰因果图的图注意力网络用于故障检测和根本原因诊断
Yingxiang Liu $^a$, Behnam Jafarpour $^b$,*

## 文章信息
**关键词**: 图注意力网络; 故障检测; 根本原因诊断; 条件格兰杰因果分析

## 摘要
无监督数据驱动方法被广泛用于现代工业过程的故障检测和诊断。然而，准确区分故障与正常的反馈控制系统调整，并迅速确定其根本原因，是尚未解决的挑战之一。为了解决这些问题，我们提出了一种由一维卷积神经网络和图注意力网络（CNN-GAT）组成的神经网络模型，该模型使用从无故障数据中通过条件格兰杰因果分析得出的因果图。CNN-GAT模型产生一个监测指标，该指标能准确反映过程的运行状况，并区分故障与正常的控制调整。利用因果图和CNN-GAT模型的预测结果，可以在检测到故障后迅速进行根本原因诊断，为操作员提供更多时间来处理故障。我们使用基准田纳西-伊斯曼过程案例研究，并通过与其他故障检测方法的比较，证明了所提出框架的性能。

## 1. 引言
高效的故障检测和诊断（FDD）是工业过程的一个关键方面，因为它有助于防止意外停机和提高效率（Qin, 2012; Weese et al., 2016; Reis and Gins, 2017）。故障检测的主要目标是识别异常的系统行为，而故障诊断则涉及确定故障的根本原因。近年来，由于工业过程中可获得大量数据，数据驱动的FDD方法越来越受欢迎。这些方法可大致分为监督方法和无监督方法。监督方法使用在正常和故障情景下收集的数据训练的分类模型来识别故障及其根本原因（Wu and Zhao, 2018; Hu and Jiang, 2018; Zhang et al., 2019; Lomov et al., 2021; Amini and Zhu, 2022）。然而，这些方法需要大量在各种故障条件下收集的标记数据，这在现实世界中可能不易获得。此外，这些模型的性能可能无法推广到训练数据集中不存在的新故障案例。

为了解决监督方法的局限性，无监督模型已被广泛应用于故障检测。传统的静态多元统计方法，如主成分分析（PCA），已有效地为故障检测建模高维数据（Ge, 2017）。动态潜在变量模型也已用于从多元数据中提取动态。慢特征分析（SFA）已被用于通过关注一阶动态顺序提取慢变特征并监控过程性能（Song and Zhao, 2022; Zhao and Huang, 2018）。动态内部典型相关分析（DiCCA）使用高阶自回归模型提取动态潜在变量并在潜在空间中执行故障检测（Dong et al., 2020; Dong and Qin, 2020）。凭借其学习复杂非线性特征的能力，神经网络模型在无监督故障检测方面获得了关注。例如，长短期记忆（LSTM）已被用于通过监控神经网络模型的预测误差来检测时间序列数据中的异常（Malhotra et al., 2016）。一种基于卷积神经网络（CNN）和LSTM编码器-解码器的预测模型已被用于执行预测，其重构误差用于确定时间序列数据中的异常点（Zhang et al., 2021）。卷积LSTM已被用于从无故障数据中学习特征并监控预测误差以进行故障检测（Yu et al., 2021a）。然而，这些基于神经网络的无监督故障检测方法依赖于监控预测误差的偏差。当操作过程中发生正常调整（例如控制设定点更改和控制器在扰动补偿期间采取的措施）时，这可能导致误报。因此，这些方法可能会遇到外推问题并产生误报。

因此，开发能够解释由正常调整引起的数据分布变化并反映潜在操作条件以区分故障与操作过程中的正常调整的故障检测方法至关重要。

无监督故障诊断方法通常从根据故障检测结果选择一组受故障影响的变量开始，然后从故障数据构建因果图以识别故障的根本原因。已经开发了各种方法来构建因果图。例如，格兰杰因果分析已被用于确定全厂振荡的来源和准平稳故障的根本原因（Yuan and Qin, 2014; Li et al., 2016）。基于动态时间规整的方法已被开发用于寻找非平稳故障过程的根本原因（Li et al., 2015）。此外，高斯过程回归已被用于从非线性和非平稳数据构建因果图（Chen et al., 2017, 2018）。此外，归一化传递熵已被用于通过分析故障发生后核PCA生成的残差信号来估计变量之间的因果关系强度（Rashidi et al., 2018）。条件格兰杰因果分析已被用于从故障发生后收集的数据构建因果图。然后，通过在将因果图转换为有向无环图后计算其最大生成树来简化模型（Liu et al., 2020）。神经网络模型也已用于构建因果图。使用故障检测后收集的故障数据训练稀疏因果残差神经网络，以构建用于寻找故障根本原因的因果图（Chen and Zhao, 2022）。尽管这些方法有效，但它们有一些局限性。例如，由于因果图是在检测到故障后从选定的故障变量构建的，如果根本原因变量在选择过程中未正确包含，则构建的因果图可能无用。此外，由于因果图是使用故障发生后的故障数据构建的，因此需要等待收集足够量的数据才能执行因果分析。

本研究引入了一种新的故障检测和诊断框架，利用图神经网络（GNN）的一种变体，称为图注意力网络（GAT）。虽然GNN在多元时间序列预测方面取得了巨大成功（Cao et al., 2020; Wu et al., 2020; Xu et al., 2020; Cui et al., 2021），但与其他神经网络结构相比，其在故障检测和诊断中的应用仍相对未被充分探索。大多数先前的研究都集中在使用图神经网络通过分类任务进行故障诊断。例如，利用具有可学习邻接矩阵的图卷积网络（GCN）已被证明在诊断化学过程中的故障方面是有效的（Kovalenko et al., 2022）。同样，深度GCN已被提议用于风力涡轮机变速箱的故障分类（Yu et al., 2021b）。此外，GCN已与图剪枝技术集成，用于通过对一维数据进行分类来诊断故障（Zhang and Yu, 2022）。此外，基于GCN的交互感知图神经网络已被引入，以使用学习的邻接矩阵对传感器网络中的多个交互进行建模，将故障诊断问题转化为图分类任务（Chen et al., 2021）。为了发现因果模式并减少GNN学习的快捷特征的混淆效应，已经为工业故障诊断任务提出了一种因果-平凡注意力图神经网络。该策略迫使GNN模型学习和利用因果特征，并忽略快捷部分，从而实现改进的分类结果（Wang et al., 2023）。此外，已经为故障诊断提出了一种拓扑引导的图学习框架，该框架结合了GCN、ConvLSTM、图池化和GNN解释器。该框架首先通过组合从过程流程图和自注意力机制生成的图来构建邻接矩阵。随后，基于该邻接矩阵…

为了解决上述问题，我们提出了一种基于预测性神经网络模型的无监督故障检测和诊断框架，该模型由一维CNN和图注意力神经网络（CNN-GAT）组成。该框架使用条件格兰杰因果分析从正常数据构建一个因果图作为邻接矩阵。然后使用一维CNN将变量的过去测量序列编码为隐藏向量，这些向量在图注意力网络中被初始化为节点特征。每个变量被视为一个节点，变量之间的连接由第一步构建的因果图定义。然后使用图注意力网络进行预测。然后监控预测误差以确定故障的发生。与先前使用的神经网络模型（如LSTM和CNN）不同，后者基于模型学习到的相关结构进行预测，图注意力网络基于变量之间的因果关系进行预测，从而提供了在检测到故障后识别受故障影响的变量的能力。除了提出的CNN-GAT结构外，我们还利用可逆实例归一化（Kim et al., 2021）来处理由设定点变化和扰动补偿引起的控制调整导致的数据分布变化和非平稳性。这确保了在正常调整下，所提出的CNN-GAT模型的预测性能不受影响，从而有效地将真实故障与正常调整分开，并减少误报。最后，在检测到故障后，根据其预测误差选择一组受故障影响的变量，并使用从一开始的正常数据构建的因果图来识别根本原因。我们提出的无监督故障检测和诊断框架基于图注意力网络，并利用变量之间的因果关系…

本文的其余部分安排如下。第2节介绍了所提出的故障检测和诊断框架的细节。接下来，在第3节中，使用田纳西-伊斯曼过程数据集进行案例研究，以证明所提出方法的有效性。最后，在第4节中给出结论。

## 2. 方法论
### 2.1. 概述
在本节中，我们提出了一个使用神经网络模型的故障检测和诊断框架，该模型包含一维卷积神经网络和图注意力网络。图1说明了所提出方法的框架，该框架包括四个主要组成部分：

1. **因果图学习**：从正常数据中提取因果关系以构建因果图，作为图注意力网络（GAT）的邻接矩阵。这确保了预测仅依赖于因果相关的变量。
2. **基于图注意力网络的预测**：使用一维CNN将过去的测量值编码为隐藏向量作为节点特征。图注意力网络（GAT）利用因果图进行预测，有效地捕捉变量间的相互作用。
3. **基于CNN-GAT模型预测的故障检测**：通过分析训练好的CNN-GAT模型的预测误差来检测故障。新数据中偏离训练数据的异常预测误差可能表明故障的发生。
4. **故障诊断**：故障检测后，根据较大的预测误差确定一组受故障影响的变量。使用学习到的因果图从受故障影响的变量集合中查明故障的根本原因。

每个主要组件的详细信息将在后续小节中介绍。

### 2.2. 使用条件格兰杰因果检验识别因果图
图注意力网络（GAT）是一种深度学习模型，它利用邻接矩阵来表示和传播图中节点之间的关系。在本研究中，我们应用GAT模型来预测过程数据的未来值，其中每个节点对应一个变量。为了提高预测精度并纳入变量间的因果关系，我们引入一个因果图作为GAT模型的邻接矩阵。该因果图是使用条件格兰杰-因果分析对无故障数据构建的。该分析识别变量之间的因果联系，确保每个变量的预测依赖于具有因果影响的其他变量。值得注意的是，条件格兰杰-因果检验假定时间序列数据是平稳的。因此，需要一个在正常操作条件下收集的平稳过程数据序列，通过条件格兰杰-因果关系来构建邻接矩阵。使用条件格兰杰-因果检验的主要目的是提取变量间的因果关系，这些关系随后用于GAT模型中的预测和故障诊断。一旦从平稳数据序列中建立了因果关系，用于训练神经网络模型和在线监测的数据的平稳性假设就不再需要了。

与格兰杰因果（GC）分析相比，条件格兰杰因果在处理相关数据和减少虚假因果关系方面更有效（Barnett and Seth, 2014; Liu et al., 2020）。因此，使用条件GC检验来构建因果图。令 $x_{i}(t)$ 表示在时间 $t$ 收集的变量i的测量值。在条件GC中，一个完整的P阶向量自回归（VAR）可以写成
\[
\begin{aligned} 
x_{1}(t) & =\sum_{k=1}^{p} a_{11, k} x_{1}(t-k)+\sum_{k=1}^{p} a_{12, k} x_{2}(t-k) \ 
& +\sum_{i=3}^{M} \sum_{k=1}^{p} a_{1 i, k} x_{i}(t-k)+\varepsilon_{1}(t) 
\end{aligned}
\]

另一个不含变量 $x_{2}$ 的降阶VAR模型写作

此处an和 $a_{1 i, k}'$ 是VAR模型的系数，$\varepsilon_{1}(t)$ 和 $\varepsilon_{1}'(t)$ 是完整模型和简化模型的预测误差。从 $x_{2}$ 到 $x_{1}$ 的格兰杰因果关系，以其他变量为条件，可以通过对以下假设进行检验
\[
F_{x_{2} \to x_{1} | x_{3}, ..., x_{M}}=\ln \frac {\text{var}(\varepsilon _{1}')}{\text{var}\left(\varepsilon_{1}\right)} 		(3)
\]
零假设为 $H_{0}: F_{x_{2} \to x_{1} | x_{3} ... . x_{M}}=0$，备择假设为 $H_{1}: F_{x_{2} \to x_{1} | x_{3}, ..., x_{M}}>0$。可以使用以下F检验来检验该假设。其中 $R S S_{2}=\sum_{i=1}^{N}\left(\varepsilon_{1}'(i)\right)^{2}$ 是简化模型的残差平方和，$R S S_{1}=\sum_{i=1}^{N}\left(\varepsilon_{1}(i)\right)^{2}$ 是完整模型的残差平方和，N是样本数。如果p值小于具有显著性水平的F分布，则可以拒绝不存在因果关系的零假设。

将条件GC检验应用于过程数据中的每对变量以获得因果图。此外，还可以构建一个表示有向图的邻接矩阵。如果变量 $x_{j}$ 对 $x_{i}$ 有影响，则矩阵的第 $i j$ 个条目设置为1。否则，第 $ij$ 个条目等于0。

### 2.3. 基于图注意力网络的预测
令 $x(t) \in \mathbb{R}^{M}$ 表示在时间 $t$ 由M个变量组成的向量。那么，过去 $T$ 个时间步长的数据矩阵可以写成 $x=$ 
$[x(1), ..., x(T)]^{\top} \in \mathbb{R}^{T \times M}$。给定过去的数据序列，序列到序列预测模型旨在预测未来的数据序列 $Y=[x(T+1), ..., x(T+H)]^{\top}$，其中 $H$ 是预测范围。本节介绍了所提出的预测方法，该方法包括两个主要步骤。首先，一维CNN将过去的测量序列编码为隐藏向量。随后，图注意力神经网络（GAT）利用这些隐藏向量作为节点特征来预测未来的序列。此外，使用可逆实例归一化来处理过程数据中的非平稳性，并减轻当测试数据和训练数据存在差异时预测性能的下降。图2显示了所提出的预测模型的摘要。

#### 2.3.1. 可逆实例归一化 (RevIN)
在本研究中，通过监控预测模型的预测误差来检测故障。当故障发生时，故障数据中的动态与用于训练模型的无故障数据不同，导致较大的预测误差。然而，由于过程中正常调整（例如设定点变化或反馈控制系统为扰动补偿所做的调整）导致的数据分布变化，也可能产生显著的预测误差。为了解决这个问题并防止误报，我们利用可逆实例归一化（RevIN）（Kim et al., 2021）来减少数据分布差异对预测精度的影响。这使得模型能够在各种操作条件下生成准确的预测，只要新测试数据的动态与训练数据保持一致。

RevIN包括两个关键阶段：归一化和反归一化。最初，在将输入序列送入神经网络模型进行预测之前，对序列中的变量进行归一化。一旦模型生成未来数据的输出序列，就使用在归一化阶段计算的统计数据对其进行反归一化，从而得到最终预测。在RevIN中，首先计算输入序列中每个变量 $x_{i}$（$i=1,2, ..., M$）的均值和方差

使用计算出的统计数据，可以对输入数据进行归一化，其中 $\gamma_{i}$ 和 $\beta_{i}$ 是每个变量的可学习参数。然后，预测模型使用转换后的输入序列 $\overline{x}$ 进行预测。预测后，模型的输出 $\overline{Y}=$ 
$[
\overline{x}_{(T+1)}, ..., \overline{x}_{(T+H)}]^{\top}$ 使用在归一化步骤中计算的相同统计数据进行反归一化。对于第 $i$ 个输出变量在步骤 $t$ ，反归一化可以写成

因此，$
\hat{y}_{i}(t)$ 成为时间步长 $t$ 的最终预测。

#### 2.3.2. 用于编码过去测量值的一维卷积神经网络
一维CNN模型已成为从时间序列数据中提取特征的流行方法，广泛应用于各种故障检测和诊断应用（Kiranyaz et al., 2021）。本研究采用一维CNN模型将过去的测量值编码为隐藏向量，用作图注意力神经网络（GAT）模型中的节点特征。每个变量都使用一维CNN单独处理，以确保变量之间的交互仅由GAT使用从条件格兰杰因果分析中学到的邻接矩阵来建模。一维CNN可以看作是从 $\mathbb{R}^{T}$ 到 $\mathbb{R}^{I}$ 的映射，其中 $I$ 是GAT模型节点特征的维度。在使用公式（6）对数据矩阵 $x$ 的第 $i$ 列（对应于变量 $i$ 的过去 $T$ 个测量值）应用RevIN中的归一化阶段后，将一维CNN应用于变量 $i$ 的归一化序列，一维CNN的输出是变量 $i$ 的一个 $l$ 维隐藏向量。

#### 2.3.3. 带有残差连接的图注意力网络
图注意力网络（GAT）是最流行的图神经网络架构之一，被认为是用于图学习的最先进的神经架构（Bronstein et al., 2021）。GAT最初是为了使用基于注意力的邻域聚合来更新节点特征而引入的，通过关注其邻居节点（Velickovic et al., 2017）。最近，提出了GAT的修改版本GATv2，以提高GAT模型的表达能力（Brody et al., 2021）。在本研究中，我们采用GATv2结构，并通过添加残差连接来进一步修改它以执行预测。

在所提出的方法中，过程数据表示为一个图，其中每个变量对应一个节点，从第2.2节学到的因果图捕捉了节点之间的关系。为了对每个节点进行预测，节点特征用从一维CNN模型编码的潜在向量进行初始化。令 $h_{i}(t)$ 表示节点 $i$ 在时间 $t$ 的特征。节点 $i$ 的一步预测可以使用以下等式执行。评分函数 $e$ 计算每对连接节点的得分，该得分表示节点 $j$ 的特征对节点 $i$ 的重要性。其中 $W_{1} \in \mathbb{R}^{l \times l}$，$w_{2} \in \mathbb{R}^{l \times l}$ 和 $\mathbf{a}$ 是可训练的权重，LeakyReLU是非线性激活函数。然后对于节点 $i$ ，使用softmax函数在其邻居 $j \in N_{i}$ 上归一化注意力得分
\[
\alpha_{i j}=\text{softmax}_{j}\left(e_{i j}\right)=\frac{\exp \left(e_{i j}\right)}{\sum_{j' \in \mathcal{N}_{i}} \exp \left(e_{i j'}\right)}
\]

然后，通过使用归一化的注意力分数，可以使用以下公式聚合节点i的邻居的节点特征
\[
\tilde{h}_{i}(t)=\sum_{j \in \mathcal{N}_{i}} \alpha_{i j} W_{2} h_{j}(t) 		(10)
\]

最后，利用残差连接进行预测，其中tanh是双曲正切激活函数。在预测步骤中，将先前的特征 $h_{i}(t)$ 直接添加到预测 $
\hat{h}_{i}(t+1)$ 中，而 $\tilde{h}_{i}(t)$ 用于表示节点特征的创新。通过使用残差连接，梯度信息可以在训练期间轻松地跨层流动，并且预测步骤可以看作是离散动力系统的近似（Qin et al., 2019）。

预测做出后，将线性层 $f_{i}^{\text{out }}$ 应用于每个节点，得到

最后，使用公式（7）将RevIN中的反归一化步骤应用于 $\overline{y}(t+1)$ ，以获得所有变量 $
\hat{y}(t+1)$ 的最终预测。如果需要多步预测，可以将新预测的值视为真实测量值，并将其输入到CNN-GAT模型中以连续执行预测。

### 2.4. 故障检测
CNN-GAT模型在无故障数据上进行训练，通过持续监控其预测误差来进行故障检测。应用基于主成分分析（PCA）的监控技术来创建监控指标和控制限。可以使用以下规则来识别系统扰动和故障。扰动，例如设定点变化和扰动补偿，可能导致数据分布发生变化，因为控制器将系统转换到新的稳态。模型中的可逆实例归一化技术确保预测准确性不受这些变化的影响。因此，只有偏离无故障训练数据的动态变化才会导致异常预测误差。因此，当监控指标暂时高于控制限然后又低于控制限时，表明系统发生了反馈控制系统可以有效抑制的扰动。但是，如果监控指标持续高于控制限，则表明存在持续的异常动态，并表明控制系统无法补偿该扰动，应将其识别为故障。

令 $e(t)=y(t)-
\hat{y}(t)$ 表示在时间 $t$ M个变量的预测误差。对于 $N$ 个无故障样本，我们定义

在对 $E$ 应用PCA后，隐藏状态的预测误差矩阵可以分解为，其中 $T$ 和 $P$ 对应于主成分子空间（PCS），而 $\tilde{T}$ 和 $\tilde{P}$ 对应于残差子空间（RS）。

使用 $n$ 个主成分，Hotelling的 $T^{2}$ 指数可用于监控PCS。对于每个 $e(t)$ ，其 $T^{2}$ 指数定义为，其中 $\Lambda$ 是潜在得分矩阵 $T$ 的协方差矩阵。为了监控RS中的分量，使用平方预测误差（SPE）。在本研究中，由于 $T^{2}$ 和SPE指数同等重要，我们使用一个组合监控指数 $\varphi$ ，其定义如下 Dong and Qin (2020) 其中
$$
g=\frac {\sum _{i=n+1}^{M}\lambda _{i}^{2}}{\sum _{i=n+1}^{M}\lambda _{i}}, h=\frac {\left( \sum _{i=n+1}^{M}\lambda _{i}\right) ^{2}}{\sum _{i=n+1}^{M}\lambda _{i}^{2}} 		(18)
$$
其中 $\lambda_{i}$ 是样本协方差矩阵 $\frac{1}{N-1} E^{\top} E$ 的第 $i$ 个特征值。设a为置信水平，则组合指数的控制限为 $\chi_{n+h ; \alpha}^{2}$

### 2.5. 根本原因诊断
故障检测后，下一步是确定故障的根本原因。由于CNN-GAT模型的预测基于变量之间的因果关系，因此只有与根本原因有因果关系的变量才会表现出显著的预测误差，而其他变量的预测将保持不变。因此，通过将受故障影响的一组变量的预测误差与无故障数据的预测误差进行比较来选择它们。选择基于预测误差的相对变化。

首先，计算每个变量 $i$ （$i \in\{1, ..., M\}$）的 $N$ 个无故障样本的预测误差的均值 $\mu_{i}$ 和标准差 $\sigma_{i}$
\[
\mu_{i}=\frac{1}{N} \sum_{t=1}^{N} e_{i}(t) 		(19)
\]

\[
\sigma_{i}=\sqrt{\frac{1}{N} \sum_{t=1}^{N}\left(e_{i}(t)-\mu_{i}\right)^{2}}
\]

一旦检测到故障，就使用以下公式计算故障数据中每个变量的偏差分数
\[
D_{i}(t)=\frac{e_{i}(t)-\mu_{i}}{\sigma_{i}} 		(21)
\]

为了识别受故障影响的变量集，提出了以下确定候选变量的量化标准：
\[
A_{i}=\frac{1}{N_{f}} \sum_{t=1}^{N_{f}} \overline{D_{i}(t)} 		(22)
\]
其中 $N_{f}$ 是检测到故障后故障样本序列的窗口大小，$
\overline{D_{i}(t)}=\frac{D_{i}(t)}{\sum_{i=1}^{M} D_{i}(t)}$ 是第 $t$ 个样本的变量 $i$ 的归一化偏差分数。由于对于所有样本都成立 $\sum_{i=1}^{M} \overline{D_{i}(t)}=1$，因此 $\sum_{i=1}^{M} A_{i}=1$。在这项工作中，如果 $A_{i}>\frac{1}{M}$，则变量 $i$ 将被选为受故障影响的变量。

在确定了受故障影响的变量集之后，可以使用第2.2节中学到的因果图构建一个有向图。该图由候选变量组成，有向边的存在表示变量之间的因果关系。如果图中的一个变量没有传入边，则它被认为是故障的根本原因。

## 3. 案例研究
田纳西-伊斯曼过程（TEP）被广泛认为是评估过程监控和故障诊断方法的标准基准。在本研究中，利用Reinartz等人（2021）的数据集进行了案例研究，该数据集包括TE过程在正常操作条件以及各种扰动下的模拟。该数据集包含11个操纵变量和41个测量变量，其中包括19个与产品质量相关的指标。然而，鉴于与产品质量相关的测量在过程中不是连续监控的，因此它们被排除在分析之外。此外，两个操纵变量，即“压缩机再循环阀”和“汽提塔阀杆阀”，在整个模拟过程中保持不变，因此未被考虑用于分析。因此，案例研究集中在其余的31个变量上，如表1所示。

**表1 案例研究中使用的过程变量**

| 索引 | 类型 | 描述 | 索引 | 类型 | 描述 |
| --- | --- | --- | --- | --- | --- |
| V1 | 测量 | A进料 | V17 | 测量 | 汽提塔底流 |
| V2 | 测量 | D进料 | V18 | 测量 | 汽提塔温度 |
| V3 | 测量 | E进料 | V19 | 测量 | 汽提塔蒸汽流量 |
| V4 | 测量 | A和C进料 | V20 | 测量 | 压缩机功 |
| V5 | 测量 | 再循环流量 | V21 | 测量 | 反应器冷却剂温度 |
| V6 | 测量 | 反应器进料速率 | V22 | 测量 | 分离器冷却剂温度 |
| V7 | 测量 | 反应器压力 | V23 | 操纵 | D进料流量 |
| V8 | 测量 | 反应器液位 | V24 | 操纵 | E进料流量 |
| V9 | 测量 | 反应器温度 | V25 | 操纵 | A进料流量 |
| V10 | 测量 | 吹扫速率 | V26 | 操纵 | A和C进料流量 |
| V11 | 测量 | 产品分离器温度 | V27 | 操纵 | 吹扫阀 |
| V12 | 测量 | 产品分离器液位 | V28 | 操纵 | 分离器液体流量 |
| V13 | 测量 | 产品分离器压力 | V29 | 操纵 | 汽提塔液体流量 |
| V14 | 测量 | 产品分离器底流 | V30 | 操纵 | 反应器冷却剂流量 |
| V15 | 测量 | 汽提塔液位 | V31 | 操纵 | 冷凝器冷却剂流量 |
| V16 | 测量 | 汽提塔压力 | | | |

### 3.1. 使用无故障数据进行模型训练
使用2000个模拟的无故障样本训练了一个CNN-GAT预测模型，其中1400个样本用于训练，600个样本用于验证。在训练阶段之前，对数据集中的每个变量对进行条件格兰杰因果分析，以构建一个因果图，该因果图随后用于GAT预测和故障诊断。分析中VAR模型的阶数选择为10，如果F统计量的p值小于0.05，则确定变量之间存在因果关系。

我们对各种配置和超参数进行了实验，以优化CNN-GAT神经网络模型。为了避免由大量参数引起的过拟合，我们为具有相同单位的变量设计了共享的一维CNN模型。例如，与温度相关的变量共享相同的一维CNN模型权重，但每个变量都是单独编码的，没有跨变量的交互。该策略为进料速率、温度、压力、阀门开度百分比和电功率产生了五个一维CNN模型。模型细节总结在表2中。

**表2 CNN-GAT模型的配置**

| CNN编码器 | |
| --- | --- |
| 输入形状: (60,31) | |
| 一维CNN × 5 | 输出形状 |
| 输入 | (60,1) |
| Conv1D: (1, 16, kernel = 2, stride = 2)/tanh | (30,16) |
| Conv1D: (16, 16, kernel = 2, stride = 2, groups = 16)/tanh | (15,16) |
| Conv1D: (16, 1, kernel = 1, stride = 1)/tanh | (15,1) |
| 输出形状: (15,31) | |
| 用于预测的GAT | |
| 输入形状: (15,31) | |
| 带残差连接的GAT | 输出形状 |
| ResGAT: (15, 15, n_heads = 1) 线性 × 31: (15, 1) | (15,31) (1,31) |

在训练之前，将变量缩放到0和1之间。输入步长设置为60，预测范围 $H$ 固定为5。训练模型以获得更长的序列有助于提高其学习动态的能力，即使在在线监控阶段只需要一步预测。该模型使用PyTorch的Adam优化器进行训练，学习率为0.001，共100个epoch。使用训练好的CNN-GAT模型，我们然后为来自无故障数据的一步预测误差构建了一个PCA模型。选择PCA模型的主成分数量，以使所选PC捕获95%的方差。组合指数用于监控，计算控制限的置信水平选择为99%。

为了证明我们提出的方法在区分故障与其他可由反馈控制系统补偿的扰动方面的有效性，我们将我们的方法与另外两种方法进行了比较：动态内部典型相关分析（DiCCA）（Dong et al., 2020）和使用LSTM的序列到序列预测（Seq-to-seq LSTM）（Malhotra et al., 2016）。

DiCCA是一种潜在变量模型，它使用高阶自回归（AR）模型从高维时间序列数据中提取动态潜在变量。利用了Dong和Qin（2020）中提出的故障检测程序，该程序涉及使用来自无故障数据的PCA模型构建故障检测指数和控制限，并使用训练好的模型监控新数据。按照该程序，DiCCA中AR模型的阶数设置为12，潜在变量的数量选择为10，并且构建PCA模型以捕获95%的方差。计算控制限的置信水平选择为99%。

Seq-to-seq LSTM是一种广泛用于预测时间序列数据的神经网络模型。它由一个编码器和一个解码器LSTM网络组成，其中编码器将输入序列转换为一个固定长度的向量，解码器生成一个输出序列。与我们的CNN-GAT模型类似，使用无故障数据训练了一个序列到序列的LSTM预测模型，并应用基于PCA的监控技术来监控预测误差。编码序列的长度设置为60，seq-to-seq LSTM的潜在状态维度设置为10。该模型使用PyTorch的Adam优化器进行训练，学习率为0.001，共100个epoch。训练模型后，构建一个用于监控预测误差的PCA模型，以捕获95%的方差，并且计算组合指数控制限的置信水平设置为99%。

### 3.2. 故障检测与诊断结果
一旦使用无故障数据对模型进行训练，就将它们应用于各种模拟的扰动案例。虽然其中一些扰动不是故障，因为过程中的反馈控制器可以抑制它们（Qin and Zheng, 2013; Shang et al., 2015; Zhu et al., 2017; Zhu and Qin, 2019），但许多先前的研究报告了所有扰动案例的高故障检测率，这是由于无故障数据的分布与控制系统在扰动抑制期间将过程移动到新的稳态后的新数据分布之间存在差异。为了证明我们提出的方法在处理过程数据的非平稳性和由正常操作调整引起的数据分布变化方面的有效性，我们将我们的故障检测方法应用于15个扰动案例。根据检测结果，扰动可分为三类：不显示异常动态变化的扰动、具有瞬态异常动态的扰动和具有持续异常动态的扰动。在第一类中，从引入扰动后收集的数据计算的监控指标没有超过控制限，表明没有异常动态。在第二类中，监控指标暂时高于控制限，表明发生了反馈控制系统可以有效抑制的瞬态异常动态。在第三类中，监控指标始终保持在控制限之上，表明存在持续的异常动态，应将其识别为故障。表3总结了我们提出的故障检测方法对所有15个扰动的监控结果。

**表3 提出的方法的监控结果摘要**

| 类别 | 案例编号 | 扰动描述 |
| --- | --- | --- |
| 无异常动态的扰动 | IDV(3) | D进料温度（阶跃） |
| | IDV(5) | 冷凝器冷却水入口温度（阶跃） |
| | IDV(9) | D进料温度（随机变化） |
| | IDV(15) | 冷凝器冷却水阀（卡涩） |
| 具有瞬态异常动态的扰动 | IDV(1) | A/C进料比，B组分恒定（阶跃） |
| | IDV(2) | B组分，A/C比恒定（阶跃） |
| | IDV(4) | 反应器冷却水入口温度（阶跃） |
| | IDV(7) | C总管压力损失（阶跃） |
| 具有持续异常动态的扰动 | IDV(6) | A进料损失（阶跃） |
| | IDV(8) | A、B和C进料组分（随机变化） |
| | IDV(10) | C进料温度（随机变化） |
| | IDV(11) | 反应器冷却水入口温度（随机变化） |
| | IDV(12) | 冷凝器冷却水入口温度（随机变化） |
| | IDV(13) | 反应动力学（漂移） |
| | IDV(14) | 反应器冷却水阀（卡涩） |

我们还详细提供了四种情况的故障检测和根本原因诊断结果，包括两种具有瞬态异常动态的扰动（IDV1，IDV7），这些扰动导致数据分布发生变化。这些案例证明了我们提出的预测模型在处理由于控制调整引起的数据分布变化方面的性能，以及我们的故障检测方法在准确反映过程运行状况方面的有效性。另外两种扰动（IDV10，IDV14）应被识别为故障。这些案例证明了我们的预测模型在基于变量之间的因果关系而不是数据中的相关结构进行预测方面的有效性。因此，只有与故障相关的变量的预测才会显示异常的预测误差，然后可以有效地用于定位故障的根本原因。

#### 3.2.1. 具有瞬态异常动态的扰动：IDV(1)
该扰动是流4中A/C进料比的阶跃变化，导致再循环流中A的量减少，最终影响流6中A的组成。为了抵消该扰动，反馈控制器调整操纵变量A进料流量阀（V25）以增加A进料流量（V1）。该扰动在整个过程中传播，影响各种变量，直到控制器稳定扰动并建立新的稳态。基于此分析，反馈控制系统可以有效地抑制此类扰动，并且扰动的根本原因被确定为V25。

图3比较了DiCCA、seq-to-seq LSTM模型和所提出的CNN-GAT模型的监控结果。在图中，当连续五个样本超过控制限时，会触发异常警报。可以观察到，在第600个样本引入扰动后，所有三个模型的监控指标都超过了其相应的控制限。然而，与其他两个模型相比，所提出模型的指标降至控制限以下，表明过程动态已恢复正常。这与操作条件一致，因为反馈控制系统补偿了扰动并将过程移动到新的稳态。监控结果的差异可以从图4中的预测结果中看出，该图显示了一些变量的一步预测。在过程达到新的稳态后，DiCCA和seq-to-seq LSTM模型变得不准确，导致新数据的预测误差分布与用于训练模型的无故障数据存在差异。相比之下，由于设计了处理数据分布变化的机制，所提出的CNN-GAT模型在扰动稳定后准确地预测了过程动态。

在检测到异常动态后，所提出的框架执行故障诊断以识别扰动的根本原因。图5显示了使用公式（21）计算的CNN-GAT模型预测误差的偏差分数。由于许多变量受到扰动的影响，直接通过查看分数来识别根本原因具有挑战性。因此，遵循故障诊断程序。首先，使用公式（22）计算触发警报后收集的前50个故障样本的异常分数 $A$。然后，根据异常分数，选择一组受故障影响的变量。最后，使用在模型训练阶段开始时从正常数据开发的因果图，为候选变量构建一个有向图，如图6（a）所示。如果因果图指示候选变量中的两个变量之间存在因果关系，则在图中绘制一条有向边。图中橙色标记的节点是没有传入边的节点，在这种情况下，变量V25是唯一没有传入边的节点。因此，V25被确定为扰动的根本原因，这与从扰动描述和过程图得出的根本原因一致。

#### 3.2.2. 具有瞬态异常动态的扰动：IDV(7)
该扰动的特征是C总管压力的阶跃变化，导致流4（V4）的流量急剧下降。根据TE过程中反馈控制系统的设计，控制器将调整相应的阀门V26以补偿扰动。因此，扰动的根本原因可以确定为操纵变量V26，并且控制器可以抑制扰动IDV(7)。

图7显示了所有三个模型的监控结果。与扰动案例IDV(1)类似，所有三个模型都可以检测到在第600个样本引入的扰动的发生。然而，只有来自CNN-GAT模型的指标降至控制限以下，而其他两个模型的指标继续显示异常。根据扰动描述的分析，反馈控制系统可以通过调整阀门V26来补偿该扰动。因此，所提出模型的监控结果可以准确地反映过程状况，并且在扰动被抑制之前仅表现出短暂的异常。图8显示了所有三个模型的部分变量的一步预测结果。可以观察到，在引入扰动之前，所有三个模型都做出了准确的预测。然而，由于V26的急剧变化，数据分布与用于训练模型的数据不同。结果，来自DiCCA和Seq-seq LSTM模型的预测变得不准确，导致监控结果中出现持续的警报。相反，一旦扰动稳定并且动态恢复正常，来自CNN-GAT模型的预测就变得准确，导致其监控指标降至控制限以下。

图9显示了从CNN-GAT模型的预测误差计算的偏差分数。分数表明，与IDV(1)相比，受此扰动影响的变量更少。然后应用所提出的故障诊断程序，并使用因果图为受故障影响的变量构建一个有向图，如图6（b）所示。对应于V26的节点是唯一没有传入边的节点，这表明V26是根本原因，这与基于工程知识的分析一致。

#### 3.2.3. 具有持续异常动态的扰动：IDV(10)
扰动IDV(10)在C进料的温度中引入了随机变化，这影响了流4中气体混合物的温度。因此，扰动的影响应首先在汽提塔的温度（V18）中观察到。由于汽提塔单元上没有温度控制，反馈控制系统无法补偿该扰动。因此，该扰动应被检测为故障，并且V18应被确定为根本原因。

图10显示了所有三个模型的监控结果。DiCCA和Seq-to-seq模型可以成功检测到故障。此外，与来自扰动IDV(1)和IDV(7)的结果不同，来自CNN-GAT模型的监控指标始终显示异常，表明发生了故障。该扰动案例证明了所提出的故障检测方法在将实际故障与可由控制器补偿的其他扰动分开方面的能力。在使用公式（22）从检测到故障后的前50个样本计算异常分数 $A$ 后，只有V18被确定为受故障影响的变量。这一观察结果也反映在图11中，该图显示了从CNN-GAT模型的预测结果获得的偏差分数。因此，V18被确定为故障的根本原因，这与来自扰动描述的分析一致。

#### 3.2.4. 具有持续异常动态的扰动：IDV(14)
扰动IDV(14)是反应器冷却水阀的卡涩，这显然是一个故障。尽管控制系统试图补偿，但在阀门修复之前，它不会达到相同的性能水平。因此，将在反应器的温度相关测量中观察到该扰动。

图12显示了来自DiCCA、Seq-to-seq LSTM和CNN-GAT模型的监控结果。所有三个模型都可以成功检测到故障的发生。然而，如图13所示，这些模型在预测性能上有所不同。DiCCA和Seq-to-seq LSTM模型对与故障无关的变量表现出异常预测，例如Seq-to-seq LSTM模型的“A进料”（V1）和“吹扫阀”（V27），以及DiCCA模型的“A和C流量”（V26）。相比之下，对于CNN-GAT模型，在该图中显示的所有变量中，只有受故障影响的变量“反应器CW出口温度（V21）”显示异常预测误差。因此，CNN-GAT可以有效地利用预测误差揭示受故障影响的变量。

由于该扰动中没有显著的数据分布变化，因此三个模型的预测性能差异不能归因于新数据的分布与用于训练模型的无故障数据分布之间的差异。相反，这些差异源于这三个模型中进行预测的方式。DiCCA和Seq-to-seq LSTM模型学习训练数据的相关结构以进行预测。因此，如果模型未能学习到正确的相关结构，它可能会对与故障无关的变量产生异常预测，即使它们仍然未受影响。相比之下，CNN-GAT模型使用因果图来捕捉节点之间的交互并进行预测。因此，如果故障影响一个变量，只有因果相关的变量才会表现出显著的预测误差，而其余变量将继续产生正常的预测。

图14显示了从CNN-GAT模型计算的该故障的偏差分数。与扰动案例IDV(1)和IDV(7)不同，在这些案例中，来自过程中不同位置的多个变量受到影响，只有三个变量显示出显著的偏差。这些变量是“反应器温度”（V9）、“反应器CW出口温度”（V21）和“反应器冷却剂流量阀”（V30）。因此，故障的根本原因被确定为与反应器的冷却有关。

## 4. 结论
本研究提出了一种使用由一维卷积神经网络和图注意力网络（CNN-GAT）组成的神经网络模型的预测进行无监督故障检测和根本原因诊断的方法。为了解决由反馈控制器的正常调整引起的数据分布变化，应用了可逆实例归一化。此外，使用条件格兰杰因果分析，从无故障数据中导出一个因果图，并将其作为邻接矩阵并入图注意力网络。这使得CNN-GAT模型能够学习和使用超越数据中相关结构的关系。因此，从使用无故障数据训练的CNN-GAT模型的预测误差可用于执行监控和识别一组受故障影响的变量。在检测到故障后，可以使用学习到的因果图通过为受故障影响的变量构建有向图来快速执行根本原因诊断。所提出框架的性能通过田纳西-伊斯曼过程中的各种扰动案例得到了证明。与DiCCA和Seq-to-seq LSTM模型相比，CNN-GAT的监控结果更准确地表示了过程操作条件，并且能够区分真实故障与正常控制调整。此外，所提出的故障诊断程序可用于根据CNN-GAT模型识别扰动和故障的根本原因。

## 附录. GAT模型与CNN模型的比较分析
为了评估GAT模型在我们提出的框架中的有效性，我们对GAT模型和CNN模型进行了比较分析。我们通过用CNN模型替换GAT来训练一个新模型，同时保持所提出的神经网络的其他组件不变。具体来说，我们用两个卷积层替换了GAT模型，由一个双曲正切激活函数隔开：Conv1D(31,64, kernel=1)后跟Conv1D(64,31, kernel=1)。在训练新模型后，我们对其预测结果应用了相同的故障诊断程序。为了进行比较，我们使用由条件格兰杰分析构建的相同因果图为受故障影响的变量构建了一个有向图，从而为仅由CNN组成的新模型实现了根本原因诊断。与GAT模型不同，CNN层缺乏确保预测基于因果关系的机制。相反，它们通过发现为不同变量编码的隐藏特征之间的相关性来学习进行预测。因此，在根本原因诊断过程中，基于预测误差选择的受故障影响的变量可能会被错误识别，导致不准确的诊断结果。图A.15显示了为从没有GAT的模型的预测结果获得的受故障影响的变量构建的有向图。对于IDV(1) ，变量25和变量29都缺少传入边，根据本研究中提出的规则，应将其确定为根本原因。然而，根据第3.2.1节中的分析，根本原因应仅确定为V25。这种不准确的诊断结果是由于CNN模型中缺乏基于因果关系的预测而错误地包含了受故障影响的变量。同样，对于IDV(7)，V28被错误地包含为受故障影响的变量，导致其被错误地识别为该扰动的根本原因。CNN中缺乏基于因果关系的预测…

# References
Amini, N., Zhu, Q., 2022. Fault detection and diagnosis with a novel source-aware autoencoder and deep residual neural network. Neurocomputing 488, 618–633.  
Barnett, L., Seth, A.K., 2014. The mvgc multivariate granger causality toolbox: A new approach to granger-causal inference. J. Neurosci. Methods 223, 50–68.  
Brody, S., Alon, U., Yahav, E., 2021. How attentive are graph attention networks?. arXiv preprint arXiv:2105.14491.  
Bronstein, M.M., Bruna, J., Cohen, T., Veličković, P., 2021. Geometric deep learning: Grids, groups, graphs, geodesics, and gauges. arXiv preprint arXiv:2104.13478.  
Cao, D., Wang, Y., Duan, J., Zhang, C., Zhu, X., Huang, C., Tong, Y., Xu, B., Bai, J., Tong, J., et al., 2020. Spectral temporal graph neural network for multivariate time-series forecasting. Adv. Neural Inf. Process. Syst. 33, 17766–17778.  
Chen, D., Liu, R., Hu, Q., Ding, S.X., 2021. Interaction-aware graph neural networks for fault diagnosis of complex industrial processes. IEEE Trans. Neural Netw. Learn. Syst..  
Chen, H.-S., Yan, Z., Yao, Y., Huang, T.-B., Wong, Y.-S., 2018. Systematic procedure for granger-causality-based root cause diagnosis of chemical process faults. Ind. Eng. Chem. Res. 57 (29), 9500–9512.  
Chen, J., Zhao, C., 2022. Multi-lag and multi-type temporal causality inference and analysis for industrial process fault diagnosis. Control Eng. Pract. 124, 105174.  
Chen, H.-S., Zhao, C., Yan, Z., Yao, Y., 2017. Root cause diagnosis of oscillation-type plant faults using nonlinear causality analysis. IFAC-PapersOnLine 50 (1), 13898–13903.  
Cui, Y., Zheng, K., Cui, D., Xie, J., Deng, L., Huang, F., Zhou, X., 2021. Metro: A generic graph neural network framework for multivariate time series forecasting. Proc. VLDB Endow. 15 (2), 224–236.  
Deng, A., Hooi, B., 2021. Graph neural network-based anomaly detection in multivariate time series. In: Proceedings of the AAAI Conference on Artificial Intelligence, vol. 35, pp. 4027–4035.  
Dong, Y., Liu, Y., Qin, S.J., 2020. Efficient dynamic latent variable analysis for high-dimensional time series data. IEEE Trans. Ind. Inform. 16 (6), 4068–4076.  
Dong, Y., Qin, S.J., 2020. New dynamic predictive monitoring schemes based on dynamic latent variable models. Ind. Eng. Chem. Res. 59 (6), 2353–2365.  
Ge, Z., 2017. Review on data-driven modeling and monitoring for plant-wide industrial processes. Chemometr. Intell. Lab. Syst. 171, 16–25. http://dx.doi.org/10.1016/j.chemolab.2017.09.021.  
Hu, Z., Jiang, P., 2018. An imbalance modified deep neural network with dynamical incremental learning for chemical fault diagnosis. IEEE Trans. Ind. Electron. 66 (1), 540–550.  
Jia, M., Hu, J., Liu, Y., Gao, Z., Yao, Y., 2023. Topology-guided graph learning for process fault diagnosis. Ind. Eng. Chem. Res. 62 (7), 3238–3248.  
Kim, T., Kim, J., Tae, Y., Park, C., Choi, J.-H., Choo, J., 2021. Reversible instance normalization for accurate time-series forecasting against distribution shift. In: International Conference on Learning Representations.  
Kiranyaz, S., Avci, O., Abdeljaber, O., Ince, T., Gabbouj, M., Inman, D.J., 2021. 1D convolutional neural networks and applications: A survey. Mech. Syst. Signal Process. 151, 107398.  
Kovalenko, A., Pozdnyakov, V., Makarov, I., 2022. Graph neural networks with trainable adjacency matrices for fault diagnosis on multivariate sensor data. arXiv preprint arXiv:2210.11164.  
Li, S., Meng, W., He, S., Bi, J., Liu, G., 2023. Staged: A spatial–temporal aware graph encoder–decoder for fault diagnosis in industrial processes. IEEE Trans. Ind. Inform..  
Li, G., Qin, S.J., Yuan, T., 2016. Data-driven root cause diagnosis of faults in process industries. Chemometr. Intell. Lab. Syst. 159, 1–11.  
Li, G., Yuan, T., Qin, S.J., Chai, T., 2015. Dynamic time warping based causality analysis for root-cause diagnosis of nonstationary fault processes. IFAC-PapersOnLine 48 (8), 1288–1293.  
Liu, Y., Chen, H.-S., Wu, H., Dai, Y., Yao, Y., Yan, Z., 2020. Simplified granger causality map for data-driven root cause diagnosis of process disturbances. J. Process Control 95, 45–54.  
Lomov, I., Lyubimov, M., Makarov, I., Zhukov, L.E., 2021. Fault detection in tennessee eastman process with temporal deep learning models. J. Ind. Inf. Integr. 23, 100216. http://dx.doi.org/10.1016/j.jii.2021.100216.  
Malhotra, P., Ramakrishnan, A., Anand, G., Vig, L., Agarwal, P., Shroff, G., 2016. Lstm-based encoder–decoder for multi-sensor anomaly detection. arXiv preprint arXiv:1607.00148.  
Qin, S.J., 2012. Survey on data-driven industrial process monitoring and diagnosis. Annu. Rev. Control 36 (2), 220–234.  
Qin, T., Wu, K., Xiu, D., 2019. Data driven governing equations approximation using deep neural networks. J. Comput. Phys. 395, 620–635.  
Qin, S.J., Zheng, Y., 2013. Quality-relevant and process-relevant fault monitoring with concurrent projection to latent structures. AIChE J. 59 (2), 496–504.  
Rashidi, B., Singh, D.S., Zhao, Q., 2018. Data-driven root-cause fault diagnosis for multivariate non-linear processes. Control Eng. Pract. 70, 134–147.  
Reinartz, C., Kulahci, M., Ravn, O., 2021. An extended tennessee eastman simulation dataset for fault-detection and decision support systems. Comput. Chem. Eng. 149, 107281.  
Reis, M., Gins, G., 2017. Industrial process monitoring in the big data/industry 4.0 era: From detection, to diagnosis, to prognosis. Processes 5 (4), 35. http://dx.doi.org/10.3390/pr5030035.  
Shang, C., Yang, F., Gao, X., Huang, X., Suykens, J.A., Huang, D., 2015. Concurrent monitoring of operating condition deviations and process dynamics anomalies with slow feature analysis. AIChE J. 61 (11), 3666–3682.  
Song, P., Zhao, C., 2022. Slow down to go better: A survey on slow feature analysis. IEEE Trans. Neural Netw. Learn. Syst..  
Velickovic, P., Cucurull, G., Casanova, A., Romero, A., Lio, P., Bengio, Y., 2017. Graph attention networks. stat 1050, 20.  
Wang, H., Liu, R., Ding, S.X., Hu, Q., Li, Z., Zhou, H., 2023. Causal-trivial attention graph neural network for fault diagnosis of complex industrial processes. IEEE Trans. Ind. Inform..  
Weese, M., Martinez, W., Megahed, F.M., Jones-Farmer, L.A., 2016. Statistical learning methods applied to process monitoring: An overview and perspective. J. Qual. Technol. 48 (1), 4–24. http://dx.doi.org/10.1080/00224065.2016.11918148.  
Wu, Z., Pan, S., Long, G., Jiang, J., Chang, X., Zhang, C., 2020. Connecting the dots: Multivariate time series forecasting with graph neural networks. In: Proceedings of the 26th ACM SIGKDD International Conference on Knowledge Discovery & Data Mining. pp. 753–763.  
Wu, H., Zhao, J., 2018. Deep convolutional neural network model based chemical process fault diagnosis. Comput. Chem. Eng. 115, 185–197. http://dx.doi.org/10.1016/j.compchemeng.2018.04.009.  
[39] Xu, H., Huang, Y., Duan, Z., Feng, J., Song, P., 2020. Multivariate time series forecasting based on causal inference with transfer entropy and graph neural network. arXiv preprint arXiv:2005.01185.
[40] Yu, J., Liu, X., Ye, L., 2021a. Convolutional long short-term memory autoencoder-based feature learning for fault detection in industrial processes. IEEE Trans. Instrum. Meas. 70, 1–15. http://dx.doi.org/10.1109/tim.2020.3039614.
[41] Yu, X., Tang, B., Zhang, K., 2021b. Fault diagnosis of wind turbine gearbox using a novel method of fast deep graph convolutional networks. IEEE Trans. Instrum. Meas. 70, 1–14.
[42] Yuan, T., Qin, S.J., 2014. Root cause diagnosis of plant-wide oscillations using granger causality. J. Process Control 24 (2), 450–459.
[43] Zhang, S., Bi, K., Qiu, T., 2019. Bidirectional recurrent neural network-based chemical process fault diagnosis. Ind.; Eng. Chem. Res. 59 (2), 824–834. http://dx.doi.org/10.1021/acs.iecr.9b05885.
[44] Zhang, Y., Yu, J., 2022. Pruning graph convolutional network-based feature learning for fault diagnosis of industrial processes. J. Process Control 113, 101–113.
[45] Zhang, A., Zhao, X., Wang, L., 2021. Cnn and lstm based encoder–decoder for anomaly detection in multivariate time series. In: 2021 IEEE 5th Information Technology, Networking, Electronic and Automation Control Conference. ITNEC, http://dx.doi.org/10.1109/itnec52019.2021.9587207.
[46] Zhao, C., Huang, B., 2018. A full-condition monitoring method for nonstationary dynamic chemical processes with cointegration and slow feature analysis. AIChE J. 64 (5), 1662–1681.
[47] Zhu, Q., Liu, Q., Qin, S.J., 2017. Concurrent monitoring and diagnosis of process and quality faults with canonical correlation analysis. In: Proc. of IFAC Congress. In: IFAC-PapersOnLine, vol. 50, pp. 7999–8004.
[48] Zhu, Q., Qin, S.J., 2019. Supervised diagnosis of quality and process faults with canonical correlation analysis. Ind. Eng. Chem. Res. 58 (26), 11213–11223.