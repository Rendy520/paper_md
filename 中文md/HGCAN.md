# 基于因果路径的层次化图卷积注意力网络在复杂机电系统故障检测中的应用
**作者**：郑淑文（a）、王冲（a）、恩里科·齐奥（b,c,d）、刘杰（a,*）

## 摘要
机电系统的故障检测对其可维护性和安全性至关重要。然而，系统的监测变量通常数量庞大且关联复杂，难以刻画变量间的关系并提取有效特征。本文提出一种基于因果路径的层次化图卷积注意力网络（HGCAN），旨在提升复杂机电系统中数据驱动型故障检测模型的性能与可解释性。引入混合因果发现算法挖掘监测变量间的内在因果关系，将依次连接因果变量的因果路径作为感受野，通过多尺度卷积提取特征。基于层次化注意力机制对不同层级的特征进行聚合，该机制根据特征重要性的差异分配自适应权重。为验证所提方法的有效性，采用高速列车制动系统的真实数据集进行实验。结果表明，该方法性能显著提升，且可解释性分析显示其具有辅助实际决策的潜力。

## 关键词
机电系统；故障检测；因果路径；图卷积网络；注意力机制；高速列车

## 1. 引言
复杂机电系统在现代技术中应用广泛，例如移动机械臂、隧道掘进机和航空发动机等。这些系统通过集成电气、机械、液压等多种异质组件实现功能[1]。与传统系统相比，日益增加的结构和功能复杂性不仅使模块耦合关系变得复杂，还模糊了子系统的边界[2]。由于功能和时空依赖性的增强，这些系统对风险变得更为敏感。微小故障可能通过故障传播和连锁失效不断发展，引发连锁反应，危及整个系统安全。因此，准确、及时地检测正在发生的故障至关重要，这能有效提升系统的可维护性、安全性和可用性[3,4]。

目前已开发的故障检测方法主要分为三类：基于物理模型的方法、基于专家经验的方法和数据驱动的方法。大多数基于物理模型和专家经验的模型建立在以往故障记录的经验分析基础上，已有研究[5,6]报告了令人满意的结果。然而，这些模型的性能高度依赖于对目标系统的扎实认知，而获取此类知识往往成本高昂且耗时。此外，随着系统复杂度的提升，通过经验提取表征系统状态的特征也面临巨大挑战。

随着数据采集和存储技术的发展，众多数据驱动的故障检测方法应运而生[7,8]。这些模型无需大量系统先验知识，能够基于历史监测数据便捷地得出结果。研究人员已通过数据驱动方法构建了多种故障检测模型。例如，Cheliotis 等人[9]将多元多项式岭回归与指数加权移动平均相结合，用于检测船舶系统的早期故障；Liu 等人[10]开发了基于支持向量机（SVM）的故障分类框架，同时解决了数据不平衡问题；为实现变工况下的高效故障检测，文献[11]提出一种稀疏自编码器，支持端到端的异常与健康状态区分流程；针对机器人齿轮箱的故障检测，Oh 等人[12]引入基于残差的卷积神经网络（CNN）增强信号特征，随后通过对比学习实现运动自适应。

然而，大多数最先进的数据驱动故障检测方法直接对输入特征与系统状态之间的相关性进行建模，建模过程可能晦涩难懂，因此可信度较低。此外，随着监测变量数量的增加，建模变量间的内在关系变得极具挑战性，更难以解释所构建的模型及得出的结果。例如，SVM 方法可能能很好地拟合区分不同健康状态的超平面，但难以解释结果，更无法可靠地用于支持维护决策[13]。为克服这些局限性，研究人员开展了一系列提升数据驱动故障检测可信度的研究。Abid 等人[14]开发了一种可解释的深度学习模型用于感应电机故障检测，通过该模型获得了用于解释的滤波器和频段；类似地，Li 等人[15]分析了频域卷积过程，并对故障检测结果进行了解释。但这些方法仅考虑高频振动信号，无法推广到混合了连续变量和离散变量的高维变量场景。

近年来，因果关系被认为是获取可解释变量关系的一种有前景的方法[16]。具体而言，通过揭示和研究变量间内在的因果关系，能够获得变量间因果影响的客观且稳健的知识。已有多项研究[17,18]验证了因果关系在表征高维数据方面的有效性。然而，目前将因果关系应用于系统故障检测的研究非常有限，如何将因果关系有效融入故障检测模型并提升其性能仍是一个亟待解决的问题。

图卷积网络（GCN）因其在处理空间结构化数据方面的有效性而受到广泛研究[19]。这些模型利用数据的非欧几里得特征进行表征学习，在特征提取过程中不仅考虑变量本身，还兼顾变量间的空间关系，这使得其在多个领域取得了最先进的性能[20]。利用 GCN 整合空间知识的突破性进展，启发了研究人员将其应用于故障检测领域[21-23]。Liao 等人[22]采用相似性度量表征样本拓扑结构，并结合 GCN 与分类器实现变压器的有效诊断；针对涡轮齿轮箱，Yu 等人[24]对原始信号进行小波包分解，开发了带有池化操作的 GCN 用于故障检测与诊断，实验表明该方法具有优越的性能和鲁棒性。然而，大多数研究基于聚合相邻节点特征建立模型，无论是对谱信号进行卷积还是对图的相邻节点进行卷积。例如，GCN 中常通过计算拉普拉斯矩阵来整合直接相邻节点特征[25]，从而忽略了图中的长距离影响，这可能降低表征学习能力并导致模型性能下降。

鉴于上述问题，本文提出一种基于因果路径的层次化图卷积注意力网络（HGCAN），用于复杂机电系统的故障检测。该模型主要包括两个步骤：第一步是构建因果图以空间表征高维监测数据。传统的因果发现依赖于领域知识或随机对照试验（RCT），但获取领域知识难度大，且在复杂系统中进行随机对照试验不切实际。因此，数据驱动方法已成为替代选择，但这类方法需要高质量的大型数据集[26,27]。针对上述问题，本文将经验约束与数据驱动的因果发现相结合，以获得更贴合实际且稳定的因果结构。第二步是将因果图输入所开发的 HGCAN 模型。与传统仅关注相邻节点的图模型不同，该模型考虑了因果图中祖先节点对后代节点的影响。具体而言，模型在因果路径上进行处理，这些因果路径由依次连接的节点组成，能够包含系统的主要信息[28]。将指向系统状态变量的因果路径作为输入，首先通过多尺度卷积提取不同分辨率的特征，随后引入层次化注意力机制融合来自不同卷积尺度和路径的特征。该机制为提取的特征分配自适应权重，并根据其在特定情境下的重要性进行聚合。最后，将生成的表征输入全连接层，网络输出系统故障检测结果。

为验证所提模型的有效性，本文以高速列车制动系统为研究对象开展案例研究。与主流的数据驱动基准方法相比，实验结果表明所提模型具有优越性。此外，对 HGCAN 的可解释性分析也显示其具有指导实际决策过程的潜力。

本文的主要贡献包括：
（1）提出 HGCAN 模型，该模型从因果路径中提取特征，并通过层次化注意力机制自适应聚合特征；
（2）引入融合专家知识与数据的混合因果发现方法，用于表征监测变量间的空间关系；
（3）考虑到图中因果路径可能数量庞大，设计了特定的路径筛选规则，以过滤路径信息并提高建模效率；
（4）以高速列车制动系统为实际案例，评估和验证模型的性能与可解释性。

本文其余部分结构如下：第 2 节详细阐述所提 HGCAN 用于复杂机电系统故障检测的框架；第 3 节以高速列车制动系统为案例进行研究，并与多种数据驱动模型进行对比；最后，第 4 节总结全文并指出未来的研究方向。

## 2. 基于因果路径的层次化图卷积注意力网络
图 1 展示了所提基于因果路径的层次化图卷积注意力网络（HGCAN）的框架，该框架主要包括两个步骤，即用于表征监测变量空间结构的因果图构建，以及用于因果路径特征提取的层次化卷积注意力机制。首先，将经验约束融入因果发现算法，以表征高维监测数据的空间关系；然后，提取图中指向系统状态节点的因果路径，基于不同分辨率的卷积进行特征提取；通过层次化注意力机制，根据特征重要性的差异分配自适应权重，对提取的特征进行融合；最后，通过全连接层输出系统检测结果。以下各节将详细阐述该框架的具体内容。

![图 1 所提故障检测方法的流程图](https://example.com/fig1)
（注：原文中图表引用保留，实际使用时需替换为对应图表链接或插入图表）

### 2.1 基于混合因果发现的空间结构挖掘
机电系统中集成的传感器通常种类繁多、数量庞大，这给提取有效的故障特征带来了困难。本文通过因果发现方法构建因果图来表示变量的空间结构，该因果图能够揭示所考虑变量间的因果关系。故障的潜在产生和传播过程可以通过因果图得以揭示和可视化，这有助于特征提取和模型解释。

获取因果关系的传统方法依赖于专家知识或随机对照试验（RCT），但这些方法面临维度灾难问题，即难以分析复杂系统中高维变量的内部结构。研究人员已提出多种从观测数据中挖掘因果关系的数据驱动方法，这些方法主要可分为三类：基于约束的方法、基于评分的方法和功能因果模型[27]。

基于约束的因果发现已被广泛应用于各类研究[29,30]。这类方法基于条件独立性确定因果关系，因此具有坚实的统计基础。目前已提出多种变体，包括 Peter-Clark（PC）算法和归纳因果（IC）算法[31,32]。基于约束的因果发现的一般过程包括两个步骤，即因果骨架确定和因果方向学习。具体而言，首先通过检验变量间的独立性生成因果骨架（带有无向边的图）；然后基于特定规则确定因果方向（详细内容参见[31]）。然而，因果结构学习需要大量干净且多样的数据集，这在实际系统监测中通常难以满足。因此，仅通过数据学习得到的结构可能存在明显误差[33]。

领域知识在因果发现中起着重要作用，它能够有效约束模型搜索过程并提高结果的准确性[34]。为获得更贴合实际的因果关系，本文引入结合 PC 算法与经验约束的混合因果发现方法。目前，关于在 PC 算法中添加经验约束的研究较少，且大多数研究仅通过限制直接因果关系来约束搜索空间[34]。本文对经验约束进行了改进，考虑了更全面的约束类型，不仅包括局部关系约束，还包括全局关系约束。本文添加的经验约束包括以下两类：
（1）局部因果约束：变量\(X_i\)与变量\(X_j\)之间存在（不存在）直接因果关系；因此，因果图中节点\(X_i\)与节点\(X_j\)之间存在（不存在）边；
（2）全局方向约束：变量\(X_i\)是变量\(X_j\)的祖先原因，因此图中因果路径只能从\(X_i\)指向\(X_j\)。此处的因果关系包括直接因果路径和间接因果路径。

这些约束可以通过在 PC 算法中结合以下步骤实现：
（1）边修改：在因果骨架中，根据局部因果约束添加或删除相应的边；
（2）方向控制：将骨架扩展为因果图时，添加以下因果方向识别规则：如果存在\(X_i \to \aleph - X_j\)（或\(X_i - \aleph \to X_j\)），则将\(\aleph - X_j\)（或\(X_i - \aleph\)）修改为\(\aleph \to X_j\)（或\(X_i \to \aleph\)），其中\(\to\)表示从原因到结果的直接因果影响的有向边；\(-\)表示存在因果关系但现有数据无法确定原因的无向边；\(\aleph\)表示任意变量集。如果骨架中\(X_i\)与\(X_j\)相邻，则设置\(X_i \to X_j\)。其他规则与 PC 算法[31]相同。
（3）结构验证：生成因果图后，验证最终图是否满足所有方向约束。如果某一方向约束未满足，则添加最相关的边，或调整 PC 算法中的参数重新进行搜索。

通过上述发现过程，可以得到用于表示因果关系的完全部分有向无环图（CPDAG）。图 2 展示了一个典型的 CPDAG 示例。图中的监测变量表示为节点集合\([X_1, X_2, X_3, X_4]\)，系统状态标签为节点\(Y\)，因果关系通过连接节点的边表示。如果存在从\(X_i\)到\(X_j\)的有向边，则称\(X_i\)为\(X_j\)的父节点。在图 2 中，\(X_1\)是子节点\(X_2\)、\(X_3\)和\(X_4\)的父节点（原因），这意味着节点\(X_1\)可以直接影响\(X_2\)、\(X_3\)和\(X_4\)的值，反之则不成立。

![图 2 因果 CPDAG 示例](https://example.com/fig2)
（注：原文中图表引用保留，实际使用时需替换为对应图表链接或插入图表）

因果 CPDAG 可表示为\(G = \{E, X\}\)，其中\(E\)和\(X = \{X_1, X_2, ..., X_{N-1}, Y\}\)分别表示边集和节点集，\(N\)为节点总数。用于表示\(G\)中因果关系的邻接矩阵定义为\(N×N\)矩阵\(A\)，如下所示：

\[A=\left[\begin{array}{cccc} a_{1,1} & a_{1,2} & \cdots & a_{1, N} \\ a_{2,1} & a_{2,2} & \cdots & a_{2, N} \\ \vdots & \vdots & \ddots & \vdots \\ a_{N, 1} & a_{N, 2} & \cdots & a_{N, N} \end{array}\right]\]

其中\(a_{i,j} \in \{0,1\}\)表示图中第\(i\)个节点和第\(j\)个节点之间因果关系的不存在（0）或存在（1）。如果第\(i\)个节点是第\(j\)个节点的父节点，则\(a_{i,j}=1\)。此处将无向边视为双向边，即如果对应边为无向边，则\(a_{i,j}\)和\(a_{j,i}\)均等于 1。

### 2.2 基于因果路径的层次化卷积注意力机制
获得因果图后，HGCAN 的核心是基于因果路径提取特征。因果路径由一组通过有向边依次连接的节点组成。例如，在图 2 中，节点\(X_1\)与系统状态变量\(Y\)之间存在三条因果路径，即\([X_1, X_4, Y]\)、\([X_1, X_3, Y]\)和\([X_1, X_2, X_4, Y]\)。因果路径可能反映了变量间传播的故障因果信息，最终导致系统故障，能够提供系统的主要信息[28]。通过深入了解故障发展的因果关系，最终可以增强模型的可解释性和效率。相反，当前的 GCN 仅关注节点的相邻节点，忽略了这一特殊特征。所提模型的设计初衷是将因果路径中的故障信息流融入特征提取过程，以提高特征提取能力，从而促进故障检测建模。

复杂系统的图中可能存在大量因果路径，一些不包含目标变量的路径可能不会因果导致系统故障。因此，建模时仅考虑指向系统状态节点的路径。以下步骤详细描述了具体过程，其流程图如图 3 所示。图 4 展示了所提 HGCAN 的详细结构。

![图 3 基于因果路径的层次化卷积注意力机制流程图](https://example.com/fig3)
（注：原文中图表引用保留，实际使用时需替换为对应图表链接或插入图表）

![图 4 所提 HGCAN 的详细结构](https://example.com/fig4)
（注：原文中图表引用保留，实际使用时需替换为对应图表链接或插入图表）

#### （1）因果路径集构建
首先提取从无祖先节点的根节点到系统状态变量\(Y\)的父节点的因果路径（注意路径中不包含\(Y\)）。将图中的第\(j\)条因果路径表示为\(p_j = [x_{j1}, ..., x_{jk}, ..., x_{jK_j}]\)，其中\(x_{jk}\)是路径\(p_j\)中第\(k\)个节点的特征值，\(K_j\)是路径\(p_j\)中的节点数。

令\(K = max\{K_j\}\)，然后通过填充相应的\((K - K_j)\)个零来对齐每条因果路径\(p_j\)。新路径可表示为：

\[p_j' = \left[x_{j1}, ..., x_{jK_j}, ..., x_{jK}\right], x_{jk}' = \begin{cases} x_{jk}, & \text{if } k \leq K_j \\ 0, & \text{else} \end{cases}\]

因果路径矩阵\(P\)为\(J×K\)维，其构造如式（3）所示，其中\(stack[\cdot]\)是用于连接不同路径的算子，\(J\)是因果路径的数量。至此，所有因果导致系统故障状态的监测变量都被依次编码为矩阵\(P\)中的因果路径集：

\[P = stack_j\left[p_1', p_2', ..., p_J'\right] = \left[\begin{array}{llll} x_{11}' & x_{12}' & ... & x_{1K}' \\ x_{21}' & x_{22}' & & x_{2K}' \\ \vdots & \vdots & \ddots & \vdots \\ x_{J1}' & x_{J2}' & ... & x_{JK}' \end{array}\right]\]

#### （2）路径级多尺度卷积
为了从因果路径中提取多样化的特征，首先将输入路径特征与一个可学习参数\(W \in \mathbb{R}^{K×K}\)相乘，将其投影到\(K\)维的高维空间。然后，采用多尺度卷积提取不同感受野大小的因果路径信息。通过提取不同分辨率的特征，有望提升模型性能。路径卷积的整体计算如下：

\[h_j^l = f\left(stack_v\left[Pooling\left[\left(c_{u^{(v)}}^l \otimes W h_j^{l-1}\right) + b^l\right]\right]\right)\]

其中\(h_j^{l-1}\)和\(h_j^l\)分别是第\(l\)层第\(j\)条路径的输入特征和输出特征，且\(h_j^0 = p_j'\)；\(c_{u^{(v)}}^l\)是第\(l\)层第\(v\)个卷积尺度的第\(u\)个核，\(b^l\)是偏置，\(\otimes\)是卷积算子，\(f(\cdot)\)是激活函数。在算子\(stack[\cdot]\)连接来自不同卷积尺度的特征之前，采用池化层降低通道维度。

#### （3）基于层次化注意力机制的特征聚合
经过\(L\)层卷积提取特征后，在最后一层引入注意力机制，以衡量不同特征的重要性并赋予动态权重进行融合。该机制包括两个层次，即对一条路径不同卷积尺度的注意力，以及对不同路径的注意力。

具体而言，将第\(j\)条路径第\(v\)个尺度的输出\(h_{j,v}^l\)与一个可学习的嵌入向量相乘，得到每个尺度的系数，然后对该系数进行归一化处理以获得注意力权重。基于自适应权重融合来自不同卷积尺度的特征，从而获得更具信息量的因果路径特征表征。尺度注意力的计算可表示为：

\[\alpha_v^S = h_{j,v}^l \cdot e_s \quad (5)\]

\[a_v^S = \frac{exp(\alpha_v^S)}{\sum_{v=1}^V exp(\alpha_v^S)} \quad (6)\]

\[H_j = \sum_{v=1}^V a_v^S × h_{j,v}^l \quad (7)\]

其中\(H_j\)是第\(j\)条因果路径的最终特征表征；\(h_{j,v}^l \in \mathbb{R}^{1×K'}\)是第\(v\)个尺度的输入特征，\(K'\)是卷积输出维度；\(V\)是尺度数量；\(e_s \in \mathbb{R}^{K'×1}\)是用于尺度注意力的可学习嵌入向量；\(a_v^S\)是归一化后的尺度注意力标量。

在实际系统中，某些故障模式可能频繁出现，因此特定的因果路径对系统监测可能具有更高的重要性。因此，考虑到不同路径的贡献差异，采用注意力机制自适应聚合不同的路径表征，以获得上下文感知的表征。因果路径上的注意力计算如下：

\[\alpha_j^P = H_j \cdot e_p \quad (8)\]

\[a_j^P = \frac{exp(\alpha_j^P)}{\sum_{j=1}^J exp(\alpha_j^P)} \quad (9)\]

\[H' = \sum_{j=1}^J a_j^P × H_j \quad (10)\]

其中\(H'\)是聚合所有因果路径后的最终表征；\(e_p \in \mathbb{R}^{K'×1}\)是用于路径注意力的可学习嵌入向量；\(a_j^P\)表示第\(j\)条路径的注意力系数。

#### （4）基于全连接层的故障检测结果输出
最后，采用带有非线性激活函数的全连接层作为分类器，将提取的因果图表征映射到系统状态标签。具体而言，将经过层次化注意力聚合后的特征向量输入全连接层，网络中堆叠了一个隐藏层和一个输出层，以产生故障检测结果。

### 2.3 补充：路径筛选规则
在某些情况下，因果路径的数量可能非常庞大，这会对建模效率产生负面影响，并可能导致过拟合。此外，最新研究指出，叶节点和主路径可能包含主要信息[28]。这一发现也可以通过路径上的信息传播来证明，即后续节点可以包含来自祖先节点的信息。因此，设计了以下路径筛选规则，以减少因果路径数量并聚焦于主路径和叶节点特征。

#### （1）移除包含关系
如果路径\(p_m\)中的所有节点都依次包含在路径\(p_n\)（\(m≠n\)）中，则定义\(p_m\)与\(p_n\)之间存在包含关系。由于\(p_n\)包含了\(p_m\)的因果流，为简便起见，删除路径\(p_m\)。例如，在图 2 中，\([X_1, X_4]\)包含在\([X_1, X_2, X_4]\)中，因此删除\([X_1, X_4]\)。

#### （2）从根节点删除
根节点定义为无祖先节点的节点，其信息量可能较少。为提高建模效率，筛选规则如下：从一个根节点开始，如果两条路径\(p_m\)和\(p_n\)（\(m≠n\)）的前\(K_1\)个连续节点相同，则删除\(p_m\)和\(p_n\)的前\(K_1\)个节点，并生成新路径\(p_{m-fuse}\)和\(p_{n-fuse}\)。图 5（a）展示了\(K_1=3\)时从根节点删除的示例。

#### （3）从叶节点保留
叶节点定义为无后代节点的节点，由于它们接收来自祖先节点的信息，因此可能具有更多信息量。筛选规则如下：从叶节点反向开始，如果\(p_m\)和\(p_n\)（\(m≠n\)）的后\(K_2\)个连续节点相同，则通过仅保留后\(K_2\)个节点作为新路径\(p_{fuse}\)，将路径\(p_m\)和\(p_n\)融合。图 5（b）展示了\(K_2=3\)时从叶节点保留的示例。

![图 5 路径筛选示例：（a）从根节点删除；（b）从叶节点保留](https://example.com/fig5)
（注：原文中图表引用保留，实际使用时需替换为对应图表链接或插入图表）

当路径数量显著大于变量数量时，应用移除包含关系的规则，这在复杂系统中应该更频繁地启用。之后，分别调整\(K_1\)和\(K_2\)以进行根节点删除和叶节点保留。采用评分函数\(\frac{N_r}{N×\sqrt{J}}\)衡量筛选后的路径集，其中\(N_r\)表示筛选后相同变量的数量。鼓励在少量路径中包含更多相同变量的路径集，以促进高效的特征提取。利用贪心搜索算法最大化目标评分，从而重构原始的冗余因果路径集，在有限信息损失的情况下提高建模效率。

## 3. 案例研究
本节采用高速列车制动系统的真实数据进行故障检测，以验证所提方法在目标问题上的有效性和可解释性。

### 3.1 数据描述
高速列车制动系统是一种复杂的机电系统，由多个气动、电气和机械子系统组成。鉴于其在高速下减速的重要功能，制动系统是高速列车中最关键的安全系统之一。图 6 展示了所考虑的双管高速列车制动系统的简化示意图。尽管目前制动系统的可靠性已很高，但仍可能发生故障，且其后果可能是灾难性的[35]。因此，早期故障检测至关重要。

![图 6 高速列车制动系统示意图[36]](https://example.com/fig6)
（注：原文中图表引用保留，实际使用时需替换为对应图表链接或插入图表）

本文采用高速列车制动系统一年运行的真实数据集来验证所提方法的有效性。原始数据集共记录了 43 个变量，包括速度、电压、电流、温度、制动模式等。不同类型的传感器导致数据集具有异质性，具体而言，包含 21 个连续数值变量和 22 个离散分类变量。22 个离散变量可进一步分为 20 个非层次变量和 2 个层次变量。

首先进行数据清洗。由于电子设备问题，原始数据集不可避免地包含缺失值和异常值。考虑到可用样本数量较大，且为避免通过插值或外推引入额外噪声，删除了包含缺失值和异常值的样本。数据集中还存在一些无信息变量，其监测值在整个数据集中保持不变，这些变量也被删除，因为它们无法为故障检测提供任何有用信息。由于所采用的因果发现方法只能处理数值型数据，因此将离散分类变量转换为数值型数据。具体而言，非层次变量采用虚拟变量表示，层次变量则通过从低到高的离散数字进行编码。

数据预处理后，数据集包含 38 个变量和 1 个系统状态标签。由于保密性要求，采用 Z 分数标准化[37]对监测数据进行归一化处理，并将变量匿名命名为\(X_1, X_2, ..., X_38\)和\(Y\)。该数据集高度不平衡，在 16269 个样本中仅有 287 个故障记录。此外，监测变量的值分布高度重叠。图 7 展示了原始数据集的 T-SNE 可视化结果[38]。从图中可以看出，样本相互重叠，表明其可分离性较差。

![图 7 原始数据集的 T-SNE 图](https://example.com/fig7)
（注：原文中图表引用保留，实际使用时需替换为对应图表链接或插入图表）

### 3.2 因果图构建
利用预处理后的数据集，通过结合经验约束与 PC 算法的混合因果发现方法，获得制动系统的因果图。具体而言，首先将原始的 38+1 个变量分为三类：客观环境变量（如外部温度、运行时长）、人为因素变量（如制动模式、操作等级）和系统物理属性变量（如线路电流、线路电压、悬挂压力）。根据实际经验，客观环境变量和人为因素变量是系统物理属性变量的祖先节点，且客观环境变量与人为因素变量之间的直接因果关系有限。基于经验约束和第 2.1 节中的算法，得到的因果图如图 8 所示。

![图 8 高速列车制动系统的因果图](https://example.com/fig8)
（注：原文中图表引用保留，实际使用时需替换为对应图表链接或插入图表）

从图 8 可以看出，高速列车系统的因果关系复杂，并非所有依次连接的边都指向系统状态变量\(Y\)，即某些因果影响仅在传感器内部循环，不会对系统状态产生因果影响。因此，建模时仅考虑指向系统状态变量的路径。原始路径集包含约 60 条路径，其中节点特征高度冗余。为提高建模效率，采用第 2.3 节中设计的路径筛选规则减少路径数量。筛选后，最终的路径集包含 13 条路径。

### 3.3 对比研究
为验证所提方法的有效性，采用一组主流的数据驱动方法作为基准进行对比，包括传统的数据驱动方法（基于径向基核函数的成本敏感 SVM（CS-SVM）[35]）、神经网络（人工神经网络（ANN）[39]、带全连接层的 CNN（CNN-FC）[40]、1D-ResNet[41]和多尺度 CNN（MsCNN）[42]）以及最新的图模型（GCN[22]和多头图注意力网络（MHGAT）[43]）。具体而言，前五种方法不考虑变量的空间关系及其因果性，直接对输入的高维数据进行建模以实现检测；GCN 和 MHGAT 基于因果图构建，通过整合相邻节点进行特征提取。实验中，采用网格搜索法调整这些方法的超参数；神经网络采用 Adam 算法作为优化器，训练 300 个 epoch；引入早停策略防止模型过拟合。由于数据集的不平衡比（IR，即多数类样本与少数类样本的比例）较高，本文还考虑了成本敏感性。此外，将数据集分为三个子集，即用于参数调整的训练集和验证集，以及用于性能评估的测试集。最终实验结果为 10 次试验的平均性能，以消除训练过程中的随机性影响。

对比研究的方案设计如图 9 所示。

![图 9 对比实验示意图](https://example.com/fig9)
（注：原文中图表引用保留，实际使用时需替换为对应图表链接或插入图表）

考虑到监测样本高度重叠且数据集的不平衡比很高，采用两个指标衡量不同方法在这些条件下的性能，即 F1 分数（F1-measure）和马修斯相关系数（MCC）。这两个指标都能综合评估召回率和精确率，广泛应用于不平衡数据集的相关研究[44,45]。两个指标的计算如下：

\[F1-measure = 2 × \frac{precision × recall}{precision + recall} \quad (11)\]

\[MCC = \frac{TP × TN - FP × FN}{\sqrt{(TP + FP)(TP + FN)(TN + FP)(TN + FN)}} \quad (12)\]

其中精确率\(precision = TP / (TP + FP)\)，召回率\(recall = TP / (TP + FN)\)；\(TP\)、\(FP\)、\(TN\)和\(FN\)分别表示真阳性、假阳性、真阴性和假阴性样本的数量。

表 1 报告了对比研究的实验结果。从表中可以看出，所提 HGCAN 方法在 F1 分数和 MCC 两个指标上均优于基准方法。HGCAN 在 F1 分数和 MCC 上分别平均提升了 6.85% 和 6.05%。这得益于其先进的表征学习策略，其中因果路径能够提供有关故障因果关系的有效信息。值得注意的是，图模型取得了具有竞争力的性能，这表明通过因果发现挖掘空间结构对于高维故障数据表征具有潜在优势。此外，所提 HGCAN 优于其他图模型。GCN 和 MHGAT 基于相邻节点特征的整合构建，仅考虑局部邻域进行特征提取，忽略了沿因果路径流动的长距离信息。相比之下，HGCAN 以因果路径为感受野，能够基于可能表征故障产生和传播的因果信息流进行特征提取。通过层次化注意力机制对因果路径特征进行提取和融合，并根据不同特征的重要性分配自适应权重，从而获得上下文感知的表征，提升性能。此外，HGCAN 还提高了效率，因为它既不需要所有变量，也不需要整个图结构进行建模。

表 1 高速列车制动系统的故障检测结果

| 方法 | F1 分数 | MCC |
| --- | --- | --- |
| MHGAT [43] | 0.8360 | 0.8349 |
| GCN [22] | 0.8159 | 0.8142 |
| 1D-ResNet [41] | 0.8271 | 0.8259 |
| MsCNN [42] | 0.8201 | 0.8178 |
| ANN [39] | 0.8007 | 0.8036 |
| CNN-FC [40] | 0.7915 | 0.8057 |
| CS-SVM [35] | 0.7402 | 0.7550 |
| HGCAN | 0.8584 | 0.8564 |

### 3.4 模型可解释性
所开发的 HGCAN 还具有令人满意的故障发展逻辑可解释性。基于建立的模型可以计算因果路径聚合的注意力系数，从而量化每条因果路径的贡献，反映其对系统状态影响的重要性，进而识别关键路径。此外，由于故障因果关系编码在因果路径中，反过来它们也有助于定位故障原因以及分析在系统监测中起关键作用的组件，从而为维护决策提供支持。

图 10 展示了具有最大注意力值的识别关键路径。分析高速列车制动系统数据集发现，路径\([X_{32}, X_1, X_2, X_5, X_6, X_7, X_{13}, X_{23}, X_{35}]\)、\([X_{32}, X_5, X_6, X_7, X_{13}, X_{23}, X_{35}]\)和\([X_{10}, X_9, X_8, X_7, X_{13}, X_{23}, X_{35}]\)在所有识别路径中具有最高的权重。因此，这些特定路径被认为是高速列车制动系统潜在故障发生的关键因素。值得注意的是，变量\(X_{35}\)是一个关键因素，可能直接导致故障发生，因为所有三条路径在到达最终系统状态变量\(Y\)之前都汇聚到\(X_{35}\)。通过深入了解这些变量的物理意义，发现橙色和绿色路径与高速列车运行模式的不同设置导致的故障相关，而红色路径则与电机牵引相关的故障有关。三条路径都汇聚到一组变量，即\(X_7\)、\(X_{13}\)、\(X_{23}\)和\(X_{35}\)，这些变量负责测量和控制牵引力和制动力的分配。工业合作伙伴提供的专家领域经验也验证了这些路径和变量在影响系统状态方面的重要性。

![图 10 具有最大注意力值的识别关键路径](https://example.com/fig10)
（注：原文中图表引用保留，实际使用时需替换为对应图表链接或插入图表）

## 4. 结论
本文提出一种名为 HGCAN 的故障检测框架，用于复杂机电系统。首先，采用结合先验约束与 PC 算法的混合因果发现算法表征高维变量间的关系；然后，利用图中指向系统状态变量的因果路径提取故障特征；考虑到特征重要性的差异，采用层次化注意力机制融合提取的特征，实现尺度和路径层面的自适应聚合。通过高速列车制动系统的真实数据集验证了该方法的有效性。对比实验表明所提模型具有优异的性能。此外，还探讨了 HGCAN 在实际故障检测中的可解释性，结果表明该模型能够帮助识别关键路径和变量，从而为后续的维护工作提供支持。

目前，本文将因果关系视为存在与否的二元关系。未来的研究将考虑考察变量连接的强度，并研究节点聚合策略。


## References
[1] Guergov S. A review and analysis of the historical development of machine tools into complex intelligent mechatronic systems[J]. J Mach Eng 2018:18.
[2] Chen Rentong, et al. Importance measures for critical components in complex system based on copula hierarchical bayesian network. Reliab Eng Syst Saf 2023; 230:108883.
[3] Guo J, He Q, Zhen D, et al. Multi-sensor data fusion for rotating machinery fault detection using improved cyclic spectral covariance matrix and motor current signal analysis[J]. Reliab Eng Syst Saf 2023;230:108969.
[4] Abid A, Khan MT, Iqbal J. A review on fault detection and diagnosis techniques: basics and beyond[J]. Artif Intell Rev 2021;54:3639–64.
[5] Pan Y, Jing Y, Wu T, et al. An integrated data and knowledge model addressing aleatory and epistemic uncertainty for oil condition monitoring[J]. Reliab Eng Syst Saf 2021;210:107546.
[6] Hou D, Qi H, Li D, et al. High-speed train wheel set bearing fault diagnosis and prognostics: research on acoustic emission detection mechanism[J]. Mech Syst Signal Process 2022;179:109325.
[7] Xu Z, Saleh JH. Machine learning for reliability engineering and safety applications: review of current status and future opportunities[J]. Reliab Eng Syst Saf 2021;211:107530.
[8] Zio E. Prognostics and Health Management (PHM): where are we and where do we (need to) go in theory and practice[J]. Reliab Eng Syst Saf 2022;218:108119.
[9] Cheliotis M, Lazakis I, Theotokatos G. Machine learning and data-driven fault detection for ship systems operations. Ocean Eng 2020;216(July):107968.
[10] Liu J, Li YF, Zio E. A SVM framework for fault detection of the braking system in a high speed train[J]. Mech Syst Signal Process 2017;87:401–9.
[11] Yang Z, Baraldi P, Zio E. A method for fault detection in multi-component systems based on sparse autoencoder-based deep neural networks[J]. Reliab Eng Syst Saf 2022;220:108278.
[12] Oh Y, Kim Y, Na K, et al. A deep transferable motion-adaptive fault detection method for industrial robots using a residual–convolutional neural network[J]. ISA Trans 2022;128:521–34.
[13] Shukla P, Verma A, Abhishek, et al. Interpreting SVM for medical images using quadtree[J]. Multimed Tools Appl 2020;79:29353–73.
[14] Abid FB, Sallem M, Braham A. Robust interpretable deep learning for intelligent fault diagnosis of induction motors. IEEE Trans Instrum Meas 2020;69(6):3506–15. June.
[15] Li X, Zheng J, Li M, et al. Frequency-domain fusing convolutional neural network: a unified architecture improving effect of domain adaptation for fault diagnosis[J]. Sensors 2021;21(2):450.
[16] Pearl J. Causality: models, reasoning, and inference [M]. 2nd ed. Cambridge University Press; 2000.
[17] Wang C, Kim YS, Kim CY. Causality between logistics infrastructure and economic development in China[J]. Transp Policy 2021;100:49–58 (Oxf).
[18] Castro DC, Walker I, Glocker B. Causality matters in medical imaging[J]. Nat Commun 2020;11(1):3673.
[19] Zhang S, Tong H, Xu J, et al. Graph convolutional networks: a comprehensive review[J]. Comput Soc Netw 2019;6(1):1–23.
[20] Ghorbani M, Baghshah MS, Rabiee HR. MGCN: semi-supervised classification in multi-layer graphs with graph convolutional networks. In: Proceedings of the 2019 IEEE/ACM international conference on advances in social networks analysis and mining (ASONAM); 2019. p. 208–11.
[21] Pan H, Bai Y, He Z, Zhang C. AAGCN: adjacency-aware graph convolutional network for person re-identification. Knowl Based Syst 2021:107300. https://doi.org/10.1016/j.knosys.2021.107300.
[22] Liao W, Yang D, Wang Y, Ren X. Fault diagnosis of power transformers using graph convolutional network. CSEE J Power Energy Syst 2021;7(2):241–9.
[23] Liu J, Zheng S, Wang C. Causal graph attention network with disentangled representations for complex systems fault detection[J]. Reliab Eng Syst Saf 2023; 235:109232.
[24] Yu X, Tang B, Zhang K. Fault diagnosis of wind turbine gearbox using a novel method of fast deep graph convolutional networks. IEEE Trans Instrum Meas 2021; 70:1–14. Art no. 6502714.
[25] Zhou J, et al. Graph neural networks: a review of methods and applications. AI Open 2020;1:57–81.
[26] Nogueira AR, Pugnana A, Ruggieri S, Pedreschi D, Gama J. Methods and tools for causal discovery and causal inference. Wiley Interdiscip Rev Data Min Knowl Discov 2022:e1449.
[27] Glymour C, Zhang K, Spirtes P. Review of causal discovery methods based on graphical models. Front Genet 2019;10:524.
[28] Liu J, Xu Y, Wang L. Fault information mining with causal network for railway transportation system[J]. Reliab Eng Syst Saf 2022;220:108281.
[29] Ebert-Uphoff I, Deng Y. Causal discovery from spatio-temporal data with applications to climate science. In: Proceedings of the 2014 13th international conference on machine learning and applications; 2014. p. 606–13. https://doi.org/10.1109/ICMLA.2014.96.
[30] Sokolova E, Hoogman M, Groot P, et al. Causal discovery in an adult ADHD data set suggests indirect link between DAT1 genetic variants and striatal brain activation during reward processing[J]. Am J Med Genet B Neuropsychiatr Genet 2015;168 (6):508–15.
[31] Spirtes P, Glymour CN, Scheines R, et al. Causation, prediction, and search[M]. MIT press; 2000.
[32] Verma TS, Pearl J. Equivalence and synthesis of causal models. In: Probabilistic and causal inference: The works of Judea Pearl; 2022. p. 221–36.
[33] O’Donnell, Rodney T., et al. “Causal discovery with prior information.” AI 2006: Advances in Artificial Intelligence: 19th Australian Joint Conference on Artificial Intelligence, Hobart, Australia, December 4-8, 2006. Proceedings 19. Springer Berlin Heidelberg, 2006.
[34] Jing LI, Shi J. Knowledge discovery from observational data for process control using causal Bayesian networks[J]. IIE Trans 2007;39(6):681–90.
[35] Liu J, Hu Y, Yang S. A SVM-based framework for fault detection in high-speed trains[J]. Measurement 2021;172:108779.
[36] “Schematic of a two-pipe brake system”. 2023, [Online]. Available: http://www.railway-technical.com/trains/rolling-stock-index-l/train-equipment/brakes/.
[37] Al-Faiz MZ, Ibrahim AA, Hadi SM. The effect of Z-Score standardization (normalization) on binary input due the speed of learning in back-propagation neural network[J]. Iraqi J Inf Commun Technol 2018;1(3):42–8.
[38] Van der Maaten L, Hinton G. Visualizing data using t-SNE[J]. J Mach Learn Res 2008;9(11).
[39] Dhimish M, Zhao X. Enhancing reliability and lifespan of PEM fuel cells through neural network-based fault detection and classification[J]. Int J Hydrogen Energy 2023;48(41):15612–25.
[40] Pietrzak P, Wolkiewicz M, Orlowska-Kowalska T. PMSM stator winding fault detection and classification based on bispectrum analysis and convolutional neural network[J]. IEEE Trans Ind Electron 2022;70(5):5192–202.
[41] Tchatchoua P, Graton G, Ouladsine M, et al. 1D resnet for fault detection and classification on sensor data in semiconductor manufacturing. In: Proceedings of the 2022 International Conference on Control, Automation and Diagnosis (ICCAD). IEEE; 2022. p. 1–6.
[42] Song Q, Jiang P. A multi-scale convolutional neural network based fault diagnosis model for complex chemical processes[J]. Process Saf Environ Prot 2022;159: 575–84.
[43] Jiang L, Li X, Wu L, et al. Bearing fault diagnosis method based on a multi-head graph attention network[J]. Meas Sci Technol 2022;33(7):075012.
[44] Zhou D, Zhuang X, Zuo H, et al. A model fusion strategy for identifying aircraft risk using CNN and Att-BiLSTM[J]. Reliab Eng Syst Saf 2022;228:108750.
[45] Chicco D, Jurman G. The advantages of the Matthews correlation coefficient (MCC) over F1 score and accuracy in binary classification evaluation[J]. Bmc Genom 2020;21(1):1–13 [Electronic Resource].

## Nomenclature
### Abbreviations
| Abbreviation | Full Name |
| --- | --- |
| ANN | artificial neural network |
| CNN | convolutional neural network |
| CPDAG | complete partially directed acyclic graph |
| FN | false negative |
| FP | false positive |
| GAT | graph attention network |
| GCN | graph convolution network |
| HGCAN | hierarchical graph convolution attention network based on causal paths |
| HST | high-speed train |
| MLP | multi-layer perceptron |
| MCC | Matthew’s correlation coefficient |
| RCT | random controlled trail |
| SVM | support vector machine |
| TN | true negative |
| TP | true positive |
| T-SNE | t-distributed stochastic neighbor embedding |

### Symbols
| Symbol | Description |
| --- | --- |
| \(a_{i, j}\) | causal relation between the i-th and j-th nodes |
| \(a_{v}^{S}\) | normalized scale attention coefficient for the v-th scale |
| \(a_{j}^{P}\) | normalized path attention coefficient for the j-th path |
| \(A\) | adjacency matrix of the causal graph |
| \(b^{l}\) | bias in the l-th layer |
| \(c_{u(v)}^{l}\) | u-th kernel for the v-th convolutional scale in the l-th layer |
| \(E\) | set of edges in the causal graph |
| \(e_{s}\) | learnable embedding vector for scale attention |
| \(e_{p}\) | learnable embedding vector for path attention |
| \(h_{j}^{l-1}\) | input of the j-th path in the l-th layer |
| \(h_{j}^{l}\) | output of the j-th path in the l-th layer |
| \(h_{j, v}^{l}\) | v-th scale features of the j-th path in the l-th layer |
| \(H_{j}\) | representation for the j-th causal path |
| \(H'\) | representation aggregating all causal paths |
| \(J\) | total number of causal paths |
| \(k\) | index for the nodes in the causal paths |
| \(K_{j}\) | number of nodes in \(p_{j}\) |
| \(K\) | maximum value of \(K_{j}\) |
| \(K_{1}\) | number of consecutive nodes for path screening rule 2 |
| \(K_{2}\) | number of consecutive nodes for path screening rule 3 |
| \(N\) | total number of the nodes |
| \(p_{j}\) | j-th causal path |
| \(p'_{j}\) | j-th new causal path |
| \(p_{fuse}\) | fuse screened path |
| \(P\) | causal path matrix |
| \(V^{l}\) | total number of convolutional kernels in the l-th layer |
| \(X\) | set of monitoring variables |
| \(X_{i}\) | a monitoring variable (or a node in a causal graph) |
| \(x_{jk}\) | feature value of the k-th node in path \(p_{j}\) |
| \(x'_{jk}\) | new feature value of the k-th node in new path \(p'_{j}\) |
| \(Y\) | system state variable (or the node representing the system state in a causal graph) |