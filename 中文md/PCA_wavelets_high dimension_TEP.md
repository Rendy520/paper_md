# 基于集成多尺度主成分分析和小波的改进异常检测：在高维过程中的应用
作者：K Ramakrishna Kini'; Muddu Madakyaru''  

© 2020, IFAC (国际自动控制联合会) 由爱思唯尔有限公司主办。
可在www.sciencedirect.com在线获取  
DOI: 10.1016/j.ifacol.2020.06.067  

## 摘要
过程监控对于维持可靠和安全的工厂运行变得越来越重要。通过使用依赖于过程中可用数据驱动方法，异常检测已被证明更容易。主成分分析（PCA）是一种数据驱动的方法，在过去几十年中已应用于工业过程中的异常检测。由于大多数过程都处于恶劣的环境中，收集的数据中含有大量的噪声。使用小波的多尺度滤波已被公认为处理噪声数据的有效方法。本文提出了一种新的异常检测策略，该策略集成了多尺度PCA（MS-PCA）和广义似然比（GLR）检验。为了提高MS-PCA的效率，提出了一种计算最佳分解深度的新方法，该方法基于在每个分解深度上建立PCA模型。所提出策略的性能在诸如基准田纳西-伊斯曼过程和实验性四容水箱过程等高维过程上得到了验证。结果表明，所提出的策略在更好地检测故障和减少误报方面具有优势。

### 关键词
多尺度主成分分析（MS-PCA），小波，广义似然比（GLR），田纳西-伊斯曼过程，四容水箱过程

## 1. 引言
为了确保过程和现场操作人员的安全，在当今的加工厂中，拥有一个良好的过程监控-异常检测（PM-AD）策略至关重要（Kini and Madakyaru (2019)）。对良好PM-AD的日益关注导致了各种监控策略的发展，这些策略大致分为基于模型的和基于历史数据的技术。基于模型的技术涉及使用从系统数学模型生成的残差作为异常的指标（Harrou et al. (2018)）。由于现代过程涉及大量变量，开发精确的模型是一项具有挑战性且耗时的任务。数据驱动的PM-AD方法因其通过计算变量之间的关系来提取信息的能力而受到更多关注。主成分分析（PCA）、偏最小二乘法（PLS）和主成分回归（PCR）是常用于监控相关变量的数据驱动PM-AD多变量方法。作为图像处理和可视化领域非常流行的技术，PCA已广泛应用于异常检测问题（Liang and Zhang (2012); Li et al. (2018)）。在PCA技术中，数据从原始的大维度 $m$（m定义输入变量）减少到一个新的较小维度子空间 $l$（l定义潜在变量），该子空间保留了原始数据信息。

PM-AD方案通常面临的一大挑战是数据中存在噪声，这可能是由于外部干扰、任何仪器故障、一般波动和人为错误造成的。通常的化学过程数据由在时频尺度上占据不同区域的特征和噪声组成，使其具有多尺度性质。大多数传统的异常检测技术在执行数据分析时没有考虑数据中存在的多尺度特征。数据的多尺度表示可以通过使用小波来实现，小波可以在时频尺度的不同区域提供信号的紧凑信息（Madakyaru et al. (2017)）。PCA常用的传统异常检测指标，如 $T^2$ 和Q统计量，存在一些缺点。$T^2$ 统计量有很高的漏检几率，而Q统计量在检测加性异常时会失败。在这项工作中，PCA建模与广义似然比检验（GLR）相结合，以提高检测性能。GLR是一种假设检验技术，用于比较两个数据集的拟合优度。在过去几年中，GLR技术已应用于使用基于模型的AD方法检测异常，最近，它也已与基于数据历史的方法相结合（Harrou et al. (2013)）。

目前的工作提出了一种集成的多尺度PCA（MS-PCA）和基于GLR的异常检测策略。在PCA和MS-PCA技术之间进行了比较研究，涉及 $T^2$ 统计量和GLR统计量。本文的其余部分安排如下：第2节回顾了PCA建模方法及其故障指标。在第3节中，讨论了使用小波的数据的多尺度表示。然后，在第4节中描述了假设决策以及GLR技术。接下来，在第5节中介绍了集成的MS-PCA和GLR异常检测策略。在第6节中，介绍了两个高维过程，一个基准田纳西-伊斯曼过程（TEP）和一个实验性四容水箱过程，用于评估所开发方法的性能。最后，在第7节中对该工作进行了总结。

## 2. 主成分分析
主成分分析（PCA）是一种降维技术，旨在消除过程变量中的互相关。考虑数据 $X \in R^{n \times m}$，其中有 $n$ 个观测值和 $m$ 个变量，$X=[x_{1}^{T}, ..., x_{n}^{T}]$ 其中 $x_{i} \in \Re^{m}$。数据预处理后，通过奇异值分解从缩放数据集估计主成分（PC），表示为（Detroja et al. (2007)）：
$X_{sc} = T P^T + F$
其中 $T=[t_{1}, t_{2}, ..., t_{m}]$ 是主成分（PC）矩阵，$P=[p_{1}, p_{2}, ..., p_{m}]$ 是载荷向量矩阵。这两者都与 $X_{sc}$ 的协方差矩阵相关，由下式给出：
$$ \sum = \frac{X_{s c}^{T} X_{s c}}{n-1}=P \Lambda P^{T} $$
其中 $\Lambda=diag(\lambda_{1}, \lambda_{2}, ..., \lambda_{m})$ 构成一个包含 $\sum$ 的特征值的矩阵，这些特征值按降序对角排列。PCA模型开发中最关键的方面是选择最佳数量的PC。在本研究中，使用了累积百分比方差（CPV）方法，表示为：
$CPV = \frac{\sum_{i=1}^{p}\lambda_{i}}{\sum_{i=1}^{m}\lambda_{i}} \times 100$

一旦确定了最佳PC数 $p$，PCA模型可以表示为近似矩阵 $\hat{X_{sc}}$ 和残差矩阵 $F$ 的和：
$X_{sc} = \hat{X_{sc}} + F$

近似矩阵 $\hat{X_{sc}}$ 由与保留的 $p$ 个PC相关的得分矩阵 $\hat{T}$ 和载荷向量矩阵 $\hat{P}$ 组成。残差矩阵 $F$ 由与忽略的 $m-p$ 个PC相关的得分和载荷矩阵 $\tilde{T}$ 和 $\overline{P}$ 组成。

接下来，介绍了PCA策略的两个常用故障指标。$T^2$ 统计量是一个有用的故障指标，用于从PCA的建模部分捕获信息。对于可用数据 $X_{new}$，该故障指标表示为：
$T^2 = X_{new} \hat{P} \hat{\Lambda}^{-1} \hat{P}^T X_{new}^T$
矩阵 $\hat{\Lambda}=diag(\lambda_{1}, \lambda_{2}, ..., \lambda_{p})$ 是一个对角线上为保留PC的特征值的矩阵，与PCA建模部分对应的特征向量矩阵是 $\hat{P}$。

Q统计量是一个故障指标，它从PCA的残差部分捕获必要的信息，数学上表示为：
$Q = \|X_{new} - \hat{X_{new}}\|^2 = X_{new} (I - \hat{P} \hat{P}^T) X_{new}^T$

对于新数据 $X_{new}$，将故障指标分别与阈值 $T_{\alpha}^{2}$ 和 $Q_{\alpha}$ 进行比较。如果 $T^2$ 和Q故障检测指标的值超过阈值，则判定为异常（C.Zhang et al. (2018)）。

## 3. 多尺度PCA建模
由于大多数工业过程的数据在时间上是相关的，因此必须消除噪声效应以提取有用的信息。这可以通过使用小波来实现，小波提供数据的多尺度滤波。小波是具有分离随机特征和确定性特征能力的特殊函数，它们表示为（Bakshi (1998)）：
$\Psi_{ϵ,d}(t) = \frac{1}{\sqrt{ϵ}} \Psi\left(\frac{t - d}{ϵ}\right)$
$\Psi(t)$ 是母小波，具有同时的时间和频率局部化，而 $ϵ$ 和 $d$ 分别表示膨胀和平移参数。通常，任何信号空间都可以分解为两个子空间：一个尺度子空间 $S_{s}$ 和一个细节子空间 $S_{d}$。尺度函数 $\phi_{e,d}(t)=\sqrt{2^{-e}} \phi(2^{e} t - d)$ 和小波函数 $\Psi_{e,d}(t)=\sqrt{2^{-e}} \Psi(2^{-e} t - d)$，$e=1,2,...,L$，$d \in Z$ 分别张成尺度子空间和细节子空间。多尺度信号可以表示为尺度信号和细节信号的总和，由下式给出：
$S(t) = S_L(t) + \sum_{e=1}^{L} D_e(t)$
其中 $S_L(t) = \sum_{d} a_{L,d} \phi_{L,d}(t)$，$D_e(t) = \sum_{d} s_{e,d} \Psi_{e,d}(t)$，$a_{e,d}$ 和 $s_{e,d}$ 分别表示尺度系数和小波系数。每个尺度 $L$ 的尺度信号 $S_{L}(t)$ 是通过将原始信号和下一个尺度 $L-1$ 的尺度信号通过低通滤波器生成的。细节信号 $D_{L}(t)$ 捕捉了尺度 $L$ 和下一个尺度 $L-1$ 之间信号的细节，是通过将尺度信号和尺度 $L+1$ 的尺度信号通过高通滤波器生成的。

基于小波的去噪算法基于以下三个步骤执行：
1. 使用正交小波变换在多个尺度上对原始数据进行分解，以产生各个尺度的小波系数。
2. 在每个尺度上计算阈值，并消除小于阈值的小波系数。
3. 对每个尺度上保留的系数进行小波逆变换，以获得去噪或滤波后的数据。

校正阈值的选择是小波去噪中的一个关键步骤，本工作使用了visu-shrink方法（Bakshi (1999)）。

### 3.1 多尺度PCA建模算法
使用小波进行多尺度滤波的成功主要取决于最佳分解深度 $L$ 的正确选择。交叉验证技术最常用于选择最佳分解深度。在目前的工作中，我们提出了一种新技术，其中在各个尺度上开发PCA模型并进行预测。新提出方法的算法如图1所示。在执行归一化以具有零均值和单位方差后，数据 $X$ 被分成奇数训练数据组 $X_{tr}$ 和偶数测试数据组 $X_{ts}$。数据在多个尺度上分解，并估计PCA模型。通过解决以下优化问题来确定最佳分解深度：
$\min_{L} \text{MSE}(L) = \frac{1}{n_{ts}} \sum_{i=1}^{n_{ts}} \|X_{ts,i} - \hat{X}_{ts,i}(L)\|^2$
受限于 $L \in \{1,2,...,L_{max}\}$

*图1. MS-PCA建模算法示意图（原始数据 → 多尺度分解（尺度1，尺度2，尺度3，...，尺度L）→ 多尺度PCA建模（PCA1，PCA2，PCA3，...，PCAL）→ 模型选择标准 → 集成多尺度PCA）*

上述优化问题的解可以使用标准数值优化算法求解。所提出的方法涉及在每个深度上开发模型，并使用在每个深度上开发的模型的预测能力，从而实现更好的去噪和特征提取。

## 4. GLR检验 (GLRT)
GLR是一种统计检验，通常用于比较两种不同分布的拟合优度（Fillatre, L.; Nikiforov, I. (2007)）。它用于通过最大化似然比函数来解决与复合假设相关的问题。考虑一个异常检测问题，其中 $Y \in R^{n}$ 由以下分布之一生成：$N(0, \sigma^{2})$ 或 $N(\mu \neq 0, \sigma^{2})$。该问题的假设可以定义如下：
$H_0: Y \sim N(0, \sigma^{2})$ (无异常)
$H_A: Y \sim N(\Omega, \sigma^{2})$, $\Omega \neq 0$ (存在异常)

GLR检验使用无异常数据和有异常数据的比率，其中两种分布都假定遵循高斯分布。在GLR检验中，未知参数 $\Omega$（一个可能的异常）被最大似然估计所取代，该估计可通过最大化似然比如下获得：
$$G(\Lambda) = 2\log \frac{\sup_{\Omega \in R^{n}} f_{\Omega}(Y)}{f_{\Omega=0}(Y)}$$
其中 $f_{\Omega}(Y)=\frac{1}{(2 \pi)^{\frac{n}{2}} \sigma^{n}} \exp\left(-\frac{\|Y - \Omega\|_{2}^{2}}{2 \sigma^{2}}\right)$ 是 $Y$ 的概率密度函数，$\mid\cdot\mid$ 是欧几里得范数。上式可以重写为：
$$G(\Lambda) = 2\log \left\{ \frac{\sup_{\Omega} \exp\left(-\frac{\|Y - \Omega\|_{2}^{2}}{2 \sigma^{2}}\right)}{\exp\left(-\frac{\|Y\|_{2}^{2}}{2 \sigma^{2}}\right)} \right\}

简化方程，我们得到：
$$G(\Lambda) = \frac{1}{\sigma^{2}} \left( \min_{\Omega} \|Y - \Omega\|_{2}^{2} + \|Y\|_{2}^{2} \right)$$

在方程中，$\\Omega$ 的最大估计为 $\hat{\Omega}=\arg \min_{\Omega} \|Y - \Omega\|_{2}^{2} = \bar{Y}$（$Y$ 的样本均值）。将其代入方程，得到以下简化表达式：
$$G(\Lambda) = \frac{n \bar{Y}^2}{\sigma^{2}}$$

GLR检验评估两个假设 $H_0$ 和 $H_A$ 以做出决定，如下所示：
$$ \begin{cases} \text{接受 } H_0, & G(\Lambda) \leq v(\alpha) \\ \text{拒绝 } H_0, & G(\Lambda) > v(\alpha) \end{cases} $$

由于 $Y$ 服从高斯分布，GLR统计量 $G(\Lambda)$ 的分布遵循具有1个自由度的卡方 $\chi^{2}$ 分布。当GLR统计量 $G(\Lambda)$ 在限制 $v(\alpha)$（对应于显著性水平 $\alpha$ 的临界值）内时，接受原假设，表明过程正常运行。然而，如果GLR统计量 $G(\Lambda)$ 超过 $v(\alpha)$，则拒绝原假设，这表明存在异常，需要对过程进行调查。

*图2. 使用GLR进行残差评估的示意图*

## 5. 使用集成MS-PCA和GLR检验的异常检测
一个好的异常检测技术通过使用故障指标来捕捉变量偏离通常行为的事件。在目前的工作中，多尺度PCA（MS-PCA）与GLR假设检验相结合，以获得改进的检测策略。当正常操作条件下的数据可用时，将其归一化为零均值和单位方差。接下来，使用小波函数对数据进行多尺度分解和数据重构，以实现去噪数据。利用滤波后的数据建立参考PCA模型。从开发的模型中生成残差，并使用GLR检验进行评估。

所提出的多尺度PCA-GLR方案旨在以最大异常检测概率和最小误报概率评估残差。首先，使用正常过程操作数据，开发一个参考MS-PCA模型，从中提取得分 $T$ 和载荷向量 $P$。对于数据 $X$，计算残差，即观测值与其预测值 $\hat{X}$ 之间的差值，如图2所示。残差生成的数学表示如下：
$Y = X - \hat{X} = X (I - P P^T)$

当新数据表现出正常的过程操作时，残差将最小，而在存在异常的情况下，残差将显示一个较大的值。如果GLR检验统计量小于阈值，则表明数据没有异常。然而，如果GLR检验统计量的值超过阈值，则声明存在异常。

## 6. 案例研究
在这里，我们介绍两个案例研究，以证明基于MS-PCA的GLR监控策略的性能。本文介绍了PCA和MS-PCA与传统 $T^2$ 统计量和GLR统计量的比较研究。首先，考虑一个基准田纳西-伊斯曼过程，其次，考虑一个实验室四容水箱系统。每种策略的性能通过两个因素进行评估：故障检测率（FDR）和误报率（FAR）。对于所提出的MS-PCA策略，已采用daubechies-10（db10）小波进行多尺度分解滤波。

### 6.1 田纳西-伊斯曼过程
田纳西-伊斯曼（TE）问题是一个化学过程的模拟器，在过程工程领域被视为基准问题。该问题由美国田纳西州伊士曼化学公司的Downs和Vogel提出和开发。TE过程利用四种反应物，然后通过不可逆的放热反应生产两种主要产品和一种副产品（Mustapha.A et al. (2018); Yin et al. (2012)）。反应器、产品冷凝器、气液分离器、产品汽提塔和循环压缩机是TE过程的五个重要操作，包括22个连续过程测量、19个成分测量和12个操纵变量。该过程还包括21个故障场景，每个场景都有独立的训练和测试数据。

在本研究中，由于实时测量复杂，排除了19个复合测量。三种情况，即IDV(3)、IDV(9)和IDV(5)，对所有技术都给出了较差的FDR，因此它们被排除了（Yin et al. (2012)）。设置为85%的CPV方法用于确定最佳PC，这导致PCA技术选择20个PC，MS-PCA技术选择18个PC。MS-PCA技术的最佳分解深度为3。为了让读者清楚，我们展示了一个结果，该结果涉及监控IDV(11)异常。图3展示了使用 $T^2$ 异常检测指标的PCA和MS-PCA方法的性能，而图4展示了使用GLR检验的PCA和MS-PCA技术的性能。关于FAR，所提出的策略没有优于其他策略。TE过程不同故障场景的FDR值见表1。结果清楚地表明，基于GLR的集成MS-PCA策略在处理不同异常方面表现优越。

*图3. IDV(11)异常的 $T^2$ 统计量时间演变（x轴：观测号；y轴：$T^2$ 值；水平线：$T^2$ 阈值）*

*图4. IDV(11)异常的GLR统计量时间演变（x轴：观测号；y轴：GLR值；水平线：GLR阈值；垂直线：100）*

| 案例 | PCA $T^2$ | MS-PCA $T^2$ | PCA GLR | MS-PCA GLR |
| --- | --- | --- | --- | --- |
| IDV(1) | 98.45 | 99.25 | 99.62 | 99.62 |
| IDV(2) | 96.37 | 97.12 | 97 | 97 |
| IDV(4) | 1 | 1 | 99.75 | 100 |
| IDV(5) | 13.38 | 17.62 | 23.87 | 26.75 |
| IDV(6) | 98.12 | 98.62 | 100 | 100 |
| IDV(7) | 37.75 | 30.88 | 81 | 100 |
| IDV(8) | 76.25 | 93.13 | 93 | 96.5 |
| IDV(10) | 0 | 1.5 | 78.75 | 87.87 |
| IDV(11) | 7 | 41.25 | 59.38 | 89.88 |
| IDV(12) | 71.37 | 90.12 | 94 | 98 |
| IDV(13) | 81.75 | 91.25 | 94.75 | 94.37 |
| IDV(14) | 68.5 | 61.62 | 90.25 | 96.25 |
| IDV(16) | 1 | 1 | 78.25 | 93.75 |
| IDV(17) | 49.28 | 67 | 93.63 | 90.12 |
| IDV(18) | 87.38 | 89.12 | 90 | 96.88 |
| IDV(19) | 1 | 1 | 30 | 79.95 |
| IDV(20) | 7 | 19.5 | 57.5 | 78.5 |
| IDV(21) | 3 | 18.25 | 40.37 | 51.25 |

*表1. TE过程的FDR（百分比）*

### 6.2 实验性四容水箱过程
该实验室装置的主要组成部分是四个用于储存液体的透明过程水箱，水箱配有液位变送器和流量阻尼器。两个变速正排量泵连接到一个供水箱，用于通过管道和水箱在过程装置中循环液体或水。来自液位变送器（LT）的过程信号连接到一个串行控制器，该控制器又通过USB端口通信连接到计算机。使用数据采集模块ADAM-4561从水箱装置采集数据。该软件将控制过程参数，输出被馈送到用于驱动泵的变频设备。本工作中使用的实验室四容水箱过程的图片如图5所示。在该过程中，可能的操作变量选择为泵的电压输入，即 $v_{1}$ 和 $v_{2}$，测量的输出是两个水箱中的液位，即 $X_{1}$ 和 $X_{2}$。

*图5. 四容水箱实验室装置（储水箱 → 泵-1, 泵-2 → 水箱-1 (LT-1), 水箱-2 (LT-2); 水箱-1 → 水箱-3 (LT-3); 水箱-2 → 水箱-4 (LT-4)）*

通过扰动输入来进行四容水箱过程的数据采集实验。输入以阶跃序列的方式改变，幅度在全节流阀的40%到60%之间变化。以5秒的采样时间测量四个水箱中液位的相应变化。在本实验中，只测量了两个液位，即水箱-1和水箱-2中的液位。从该过程中总共收集了2300个样本。数据预处理后，使用训练数据集开发MS-PCA模型。PCA和MS-PCA策略的最佳PC被发现为两个。小波分解的最佳分解深度为五，如图6所示。由于输入的大阶跃变化，测试数据中有三个实例存在尖峰。

*图6. 四容水箱过程的最佳分解深度（x轴：分解深度；y轴：MSE；y轴范围：9.8×10⁻³至10×10⁻³）*

#### (1) 传感器偏置异常
在这种情况下，研究了对水箱1液位（$X_{1}$）的偏置异常的检测。在测试数据的样本500之后，加入了一个等于 $X_{1}$ 标准偏差1.5倍的偏置。图7和图8分别展示了使用 $T^2$ 和GLR统计量的PCA和MS-PCA技术的性能。可以观察到，当使用 $T^2$ 统计量时，PCA和MS-PCA策略无法检测到异常。基于PCA的GLR技术部分检测到异常，但有许多漏检。然而，基于GLR的集成MS-PCA策略确保了在样本500之后成功检测到异常，没有漏检，从而证明了所提出技术的优越性。

*图7. 偏置异常的 $T^2$ 统计量时间演变（x轴：观测号；y轴：$T^2$ 值；水平线：$T^2$ 阈值；垂直线：600）*

*图8. 偏置异常的GLR统计量时间演变（x轴：观测号；y轴：GLR值；水平线：GLR阈值）*

#### (2) 传感器间歇性异常
该案例涉及检测四容水箱过程测量变量中突然出现的间歇性异常。在样本470至530和1020至1080之间分别加入了幅度为 $X_{1}$ 标准偏差1.5倍的间歇性异常。对于这种情况，所提出的基于GLR的集成MS-PCA技术成功地监控了异常，与其他三种FD策略相比效果更好。

#### (3) 漂移传感器异常
在这里，重点在于检查所提出的技术在监控缓慢漂移异常方面的性能。该案例在水箱2液位（$X_{2}$）高度变量上进行了研究，其中在样本400和测试数据结束之间引入了缓慢漂移。从图9中可以观察到，当PCA和MS-PCA技术与 $T^2$ 异常指示器一起使用时，它们在样本号1000之后非常缓慢地检测到异常。图10展示了使用GLR检验的PCA和MS-PCA技术的检测情况。这些图清楚地表明，基于PCA的集成MS-PCA策略能够更快、更精确地检测到异常。

*图9. 漂移异常的 $T^2$ 统计量时间演变（x轴：观测号；y轴：$T^2$ 值；水平线：$T^2$ 阈值）*

*图10. 漂移异常的GLR统计量时间演变（x轴：观测号；y轴：GLR值；水平线：GLR阈值）*

表2和表3的性能指标表明，基于GLR的集成MS-PCA策略在FDR和FAR方面优于其他策略。

| 异常 | PCA $T^2$ | MS-PCA $T^2$ | PCA GLR | MS-PCA GLR |
| --- | --- | --- | --- | --- |
| 偏置 | 0.9 | 1.8 | 1.2 | 0.8 |
| 间歇性 | 29.12 | 1.75 | 14.57 | 1.75 |
| 漂移 | 0.97 | 1.36 | 1.36 | 0.93 |

*表2. 四容水箱过程的FAR（百分比）*

| 异常 | PCA $T^2$ | MS-PCA $T^2$ | PCA GLR | MS-PCA GLR |
| --- | --- | --- | --- | --- |
| 偏置 | 5.69 | 6.62 | 87.23 | 100 |
| 间歇性 | 52.67 | 62.50 | 93.33 | 100 |
| 漂移 | 24 | 24.93 | 75.60 | 87.07 |

*表3. 四容水箱过程的FDR（百分比）*

## 7. 结论
在异常恶化过程之前及时检测和诊断异常至关重要。从工业化学过程中观察到的数据通常与重噪声相关，这影响了所开发的异常检测策略的效率。通过使用小波来处理多尺度性质的数据，小波通过去噪消除了数据中存在的自相关。在当前的工作中，MS-PCA被用作建模参考框架，基于统计假设的GLR检验被用作异常指示器。GLR检验的应用是在从MS-PCA模型获得的残差上完成的。本研究提出，通过考虑每个尺度的模型参数估计并选择给出最小均方误差的深度来决定最佳分解水平。所开发的异常检测策略的性能通过两个高维过程进行了说明：基准田纳-伊斯曼过程和实验性四容水箱过程。仿真结果表明，所提出的异常检测策略表现出高故障检测率和最小误报率，满足了异常检测算法的期望属性。


## REFERENCES
Bakshi, B.R. (1998). Multiscale pca with application to multivariate statistical process monitoring. AIChE Journal, 44(7), 1596–1610.  
Bakshi, B.R. (1999). Multiscale analysis and modeling using wavelets. Journal of Chemometrics, 13, 415–434.  
C.Zhang, X.Gao, Xu, T., Y.Li, and Y.Pangu (2018). Fault detection and diagnosis strategy based on a weighted and combined index in the residual subspace associated with pca. Journal of Chemometrics, 32(11).  
Detroja, K.P., Gudi, R.D., and Patwardhan, S.C. (2007). Plant-wide detection and diagnosis using correspondence analysis. Control Engineering Practice, 15(12), 1468–1483.  
Fillatre, L.; Nikiforov, I. (2007). Non bayesian detection and detectability of anomalies from a few noisy tomographic projections. IEEE Transactions on Signal Processing, 55(2), 401–413.  
Harrou, F., Nounou, M.N., Nounou, H.N., and Madakyaru, M. (2013). Statistical fault detection using pca based glr hypothesis testing. Journal of Loss Prevention in the Process Industries, 26, 129–139.  
Harrou, F., Sun, Y., Madakyaru, M., and Bouyedou, B. (2018). An improved multivariate chart using partial least squares with continuous ranked probability score. IEEE Sensors Journal, 18(16), 6715–6726.  
Kini, K.R. and Madakyaru, M. (2019). Anomaly detection using multi-scale dynamic principal component analysis for tennessee eastman process. Proceedings of fifth Indian Control Conference, 219–224.  
Li, W., M.Peng, and Q.Wang (2018). Fault identification in pca method during sensor condition monitoring in a nuclear power plant. Annals of Nuclear Energy, 121, 135–145.  
Liang, W. and Zhang, L. (2012). A wave change analysis (wca) method for pipeline leak detection using gaussian mixture model. Journal of Loss Prevention in the Process Industries, 25(1), 60–69.  
Madakyaru, M., Harrou, F., and Sun, Y. (2017). Improved data-based fault detection strategy and application to distillation columns. Process safety and Environment Protection, 107, 22–34.  
Mustapha.A, Kouadri, A., and Bakdi, A. (2018). A combined monitoring scheme with fuzzy logic filter for plant-wide tennessee eastman process fault detection. Chemical Engineering Science, 187, 269–279.  
Yin, S., Ding, S.X., Haghani, A., Hao, H., and Zhang, P. (2012). A comparison study of basic data-driven fault diagnosis and process monitoring methods on the benchmark tennessee eastman process. Journal of Process Control, 22, 1567–1581.