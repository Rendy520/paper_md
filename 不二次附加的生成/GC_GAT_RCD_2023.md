# Graph attention network with Granger causality map for fault detection and root cause diagnosis
Yingxiang Liu <sup>a</sup>, Behnam Jafarpour <sup>b,∗</sup>  
## A R T I C L E I N F O
**Keywords**: Graph attention network; Fault detection; Root cause diagnosis; Conditional Granger causality analysis  

## A B S T R A C T
Unsupervised data-driven methods are widely used for fault detection and diagnosis in modern industrial processes. However, accurately distinguishing faults from normal feedback control system adjustments and promptly identifying their root causes are among unresolved challenges. To address these issues, we propose a neural network model consisting of one-dimensional convolutional neural networks and a graph attention network (CNN-GAT) that uses a causal map derived from fault-free data using conditional Granger causality analysis. The CNN-GAT model produces a monitoring index that accurately reflects the operating conditions of the process and distinguishes faults from normal control adjustments. Using the causal map and prediction results from the CNN-GAT model, the root cause diagnosis can be performed promptly after faults are detected, providing operators with more time to address the fault. We demonstrate the performance of the proposed framework using the benchmark Tennessee Eastman process case studies and through comparison with other fault detection methods.

# 1. Introduction
Efficient fault detection and diagnosis (FDD) is a critical aspect of industrial processes as it helps prevent unexpected shutdowns and improve efficiency (Qin, 2012; Weese et al., 2016; Reis and Gins, 2017). The primary objective of fault detection is to recognize abnormal system behavior, while fault diagnosis involves identifying the underlying causes of faults. In recent years, due to the vast amounts of data available from industrial processes, data-driven FDD approaches have gained increasing popularity. These approaches can be broadly categorized into supervised and unsupervised approaches. Supervised methods use classification models trained on data collected during normal and faulty scenarios to identify faults and their root causes (Wu and Zhao, 2018; Hu and Jiang, 2018; Zhang et al., 2019; Lomov et al., 2021; Amini and Zhu, 2022). However, these methods require large amounts of labeled data collected under various faulty conditions, which may not be readily available in real-world scenarios. Additionally, the performance of these models may not generalize to new fault cases that are not present in the training dataset.

To address the limitations of supervised approaches, unsupervised models have been widely applied to detect faults. Traditional static multivariate statistical methods, such as principal component analysis (PCA), have effectively modeled high-dimensional data for fault detection (Ge, 2017). Dynamic latent variable models have also been used to extract dynamics from multivariate data. Slow feature analysis (SFA) has been utilized to sequentially extract slow-varying features by focusing on first-order dynamics and to monitor the process performance (Song and Zhao, 2022; Zhao and Huang, 2018). Dynamic inner canonical correlation analysis (DiCCA) uses high-order autoregressive models to extract dynamic latent variables and to perform fault detection in the latent space (Dong et al., 2020; Dong and Qin, 2020). With their ability to learn complex nonlinear features, neural network models have gained traction for unsupervised fault detection. For instance, Long Short-Term Memory (LSTM) has been utilized to detect anomalies in time series data by monitoring prediction errors of the neural network model (Malhotra et al., 2016). A predictive model based on convolutional neural networks (CNN) and LSTM encoder–decoder has been used to perform predictions, with the reconstruction errors used to determine abnormal points in time series data (Zhang et al., 2021). Convolutional LSTM has been employed to learn features from fault-free data and monitor the prediction errors for fault detection (Yu et al., 2021a). However, these neural network-based unsupervised fault detection methods rely on monitoring deviations of prediction errors. This can lead to false alarms when normal adjustments occur during operation, such as control setpoint changes and actions taken by the controllers during disturbance compensation. Consequently, these methods may encounter extrapolation issues and produce false alarms.

Therefore, it is crucial to develop fault detection methods that can account for the data distribution shifts due to normal adjustments and reflect the underlying operating conditions to distinguish faults from normal adjustments during operation.

Unsupervised fault diagnosis methods often begin with selecting a set of fault-affected variables based on fault detection results, followed by building causal maps from faulty data to identify the root causes of the faults. Various approaches have been developed to construct causal maps. For instance, Granger causality analysis has been used to determine the source of plant-wide oscillations and the root cause of quasi-stationary faults (Yuan and Qin, 2014; Li et al., 2016). The dynamic time warping-based method has been developed to find the root cause of the nonstationary faulty process (Li et al., 2015). Moreover, Gaussian process regression has been used to construct a causal map from nonlinear and nonstationary data (Chen et al., 2017, 2018). In addition, normalized transfer entropy has been used to estimate the strength of causality between variables by analyzing residual signals generated by the kernel PCA after faults occur (Rashidi et al., 2018). Conditional Granger causality analysis has been used to build a causal graph from data collected after faults occur. The model is then simplified by computing its maximum spanning tree after transforming the causal map into a directed acyclic graph (Liu et al., 2020). Neural network models have also been used for constructing the causal map. A sparse causal residual neural network was trained using faulty data, collected after faults were detected, to build a causal map for finding the root cause of the faults (Chen and Zhao, 2022). Despite their effectiveness, the above methods have a few limitations. For instance, since the causal map is built from the selected faulty variables after faults are detected, the constructed causal map may not be useful if the root cause variable is not correctly included during the selection process. Furthermore, since the causal map is built using faulty data after the faults occur, it needs to wait for a sufficient amount of data to be collected to perform the causal analysis. Thus, even if the root causes are correctly identified, by the time the causal map is established, it might already be too late to address the faults.

This study introduces a novel framework for fault detection and diagnosis by leveraging a variant of graph neural networks (GNN) known as the graph attention network (GAT). While GNNs have shown great success in multivariate time series forecasting (Cao et al., 2020; Wu et al., 2020; Xu et al., 2020; Cui et al., 2021), their application to fault detection and diagnosis is still relatively underexplored compared to other neural network structures. Most prior research has focused on using graph neural networks for fault diagnosis through classification tasks. For instance, the utilization of graph convolutional networks (GCNs) featuring learnable adjacency matrices has proven effective in diagnosing faults in chemical processes (Kovalenko et al., 2022). Similarly, deep GCNs have been proposed for fault classification in wind turbine gearboxes (Yu et al., 2021b). Additionally, GCNs have been integrated with graph pruning techniques for diagnosing faults by classifying one-dimensional data (Zhang and Yu, 2022). Moreover, interaction-aware graph neural networks based on GCNs have been introduced to model multiple interactions in a sensor network using learned adjacency matrices, transforming the fault diagnosis problem into a graph classification task (Chen et al., 2021). To discover causality patterns and reduce the confounding effects of shortcut features learned by GNNs, a causal-trivial attention graph neural network has been proposed for industrial fault diagnosis tasks. This strategy forces the GNN model to learn and utilize causal features and ignores the shortcut part, enabling improved classification results (Wang et al., 2023). Furthermore, a topology-guided graph learning framework has been proposed for fault diagnosis, incorporating GCNs, ConvLSTM, graph pooling, and a GNN explainer. The framework first constructs an adjacency matrix by combining graphs generated from process flowcharts and self-attention mechanisms. Subsequently, based on this adjacency matrix, classification tasks are performed on input data to identify fault categories and explain the diagnostic results (Jia et al., 2023). The aforementioned methods perform fault diagnosis using classification using training based on both normal and faulty scenarios. To develop an unsupervised approach, a graph deviation network (GDN) incorporating attention mechanisms and a learnable adjacency matrix has been utilized for anomaly detection in sensor datasets (Deng and Hooi, 2021). Another unsupervised method relies on GCNs and LSTM for fault detection and diagnosis, using an adjacency matrix learned from the data during training (Li et al., 2023). However, when dealing with correlated multivariate time series data, the learned adjacency matrix captures correlations between variables rather than causal relationships, potentially leading to inaccurate root cause diagnosis.

To address the aforementioned issues, we propose an unsupervised fault detection and diagnosis framework based on a predictive neural network model consisting of one-dimensional CNNs and graph attention neural networks (CNN-GAT). The framework constructs a causal map, as the adjacency matrix, from normal data using the conditional Granger causality analysis. One-dimensional CNNs are then used to encode a sequence of past measurements of variables into hidden vectors, which are initialized as node features in the graph attention network. Each variable is treated as a node, and the connections between variables are defined by the causal map constructed in the first step. The graph attention network is then used for making predictions. The prediction errors are then monitored to determine the occurrence of faults. Unlike previously used neural network models, such as LSTM and CNN, which make predictions based on the correlation structure learned by the models, the graph attention network makes predictions based on the causal relationship between variables, thereby providing the ability to identify fault-affected variables once faults are detected. In addition to the proposed CNN-GAT structure, we utilize reversible instance normalization (Kim et al., 2021) to deal with shifts in data distribution and nonstationarity caused by setpoint changes and control adjustments due to disturbance compensation. This ensures that under normal adjustments, the prediction performance of the proposed CNN-GAT model is not affected, thus effectively separating real faults from the normal adjustments and reducing false alarms. Finally, after the faults are detected, a set of fault-affected variables is selected based on their prediction errors, and the root causes are identified using the causal map constructed from normal data at the beginning. Our proposed unsupervised fault detection and diagnosis framework is based on graph attention networks and utilizes causal relationships among variables. The main contributions of this paper are as follows. Compared to previous unsupervised neural network-based fault detection models, the proposed model makes predictions based on the causal relationship between variables, resulting in only the variables causally related to the root cause showing large prediction errors after faults occur, while predictions of other variables remain unaffected. The proposed method effectively deals with nonstationarity and shifts in data distribution caused by normal operation adjustments, accurately reflecting the actual operating conditions and reducing false alarms. Finally, unlike unsupervised fault diagnosis methods that require data collected after faults occur to construct a causal map and locate the root cause, the proposed fault diagnosis method based on the CNN-GAT model can identify the root cause without using faulty data collected after faults. As a result, the root cause can be identified within a short time after faults are detected, leaving more time for plant operators to deal with the faults.

The remainder of this paper is organized as follows. Section 2 introduces details of the proposed fault detection and diagnosis framework. Next, in Section 3, case studies using the Tennessee Eastman process dataset are performed to demonstrate the effectiveness of the proposed method. Finally, the conclusions are presented in Section 4.

# 2. Methodology
## 2.1. Overview
In this section, we propose a fault detection and diagnosis framework using a neural network model that incorporates one-dimensional convolutional neural networks and graph attention networks. Fig. 1 illustrates the framework of the proposed method, which comprises four primary components:

Fig. 1. Proposed framework for fault detection and root cause diagnosis.  
（注：原文此处含图1，展示了故障检测与根因诊断的框架流程，包含时序数据输入、因果图学习、基于图注意力的预测（1D-CNN与Graph Attention模块）、故障检测、故障诊断（根因识别）等环节）

1. **Causal graph learning**: Extract causal relationships from normal data to construct a causal map, serving as the adjacency matrix for the Graph Attention Network (GAT). This ensures predictions depend solely on causally related variables.  
2. **Graph attention network-based prediction**: Encode past measurements into hidden vectors as node features using 1D-CNN. The Graph Attention Network (GAT) leverages the causal map to make predictions, capturing variable interactions effectively.  
3. **Fault detection based on predictions from the CNN-GAT model**: Detect faults by analyzing prediction errors from the trained CNN-GAT model. Abnormal prediction errors in new data deviating from the training data could indicate the occurrence of faults.  
4. **Fault diagnosis**: After fault detection, identify a set of fault-affected variables based on large prediction errors. Use the learned causal map to pinpoint the root cause of the fault from the set of fault-affected variables.  

Detailed information regarding each of the main components is presented in the subsequent subsections.

## 2.2. Identify causal map using conditional Granger causality test
The Graph Attention Network (GAT) is a deep learning model that leverages an adjacency matrix to represent and propagate relationships between nodes in a graph. In this study, we apply the GAT model to predict future values of process data, where each node corresponds to a variable. To improve predictive accuracy and incorporate causal relationships among variables, we introduce a causal map as the adjacency matrix for the GAT model. The causal map is constructed using conditional Granger causality analysis on fault-free data. This analysis identifies causal connections between variables, ensuring that the predictions for each variable depend on others with causal influence. It is important to note that the conditional Granger causality test assumes the time series data to be stationary. Therefore, a sequence of stationary process data collected under normal operation conditions is required to build the adjacency matrix through conditional Granger causality. The primary purpose of using the conditional Granger causality test is to extract causal relationships among variables, which are then utilized for prediction in the GAT model and for fault diagnosis. Once the causal relationships are established from a sequence of stationary data, the assumption of stationarity for the data used in training the neural network model and online monitoring is no longer required.

Compared to Granger causality (GC) analysis, conditional Granger causality is more effective in handling correlated data and reducing the occurrence of spurious causalities (Barnett and Seth, 2014; Liu et al., 2020). As a result, the conditional GC test is used to build a causal map. Let \(x_{i}(t)\) denote a measurement of variable \(i\) collected at time \(t\). In conditional GC, a full \(P\)-order vector auto-regressive (VAR) can be written as:

\[
\begin{aligned} 
x_{1}(t) & =\sum_{k=1}^{p} a_{11, k} x_{1}(t-k)+\sum_{k=1}^{p} a_{12, k} x_{2}(t-k) \\ 
& +\sum_{i=3}^{M} \sum_{k=1}^{p} a_{1 i, k} x_{i}(t-k)+\varepsilon_{1}(t) 
\end{aligned}
\]

Another reduced-order VAR model without variable \(x_{2}\) is written as:
\[
x_{1}(t) = \sum_{k=1}^{p} a_{11, k}' x_{1}(t-k) + \sum_{i=3}^{M} \sum_{k=1}^{p} a_{1 i, k}' x_{i}(t-k) + \varepsilon_{1}'(t)
\]

Here \(a_{11,k}\), \(a_{12,k}\), \(a_{1i,k}\) and \(a_{11,k}'\), \(a_{1i,k}'\) are coefficients of the VAR models, \(\varepsilon_{1}(t)\) and \(\varepsilon_{1}'(t)\) are the prediction errors of the full and reduced models. The Granger causal relationship from \(x_{2}\) to \(x_{1}\) conditioned on other variables can be tested with a hypothesis test on:

\[
F_{x_{2} \to x_{1} | x_{3}, ..., x_{M}} = \ln \frac{var(\varepsilon _{1}')}{var(\varepsilon_{1})} \quad (3)
\]

with the null hypothesis \(H_{0}: F_{x_{2} \to x_{1} | x_{3}, ..., x_{M}} = 0\), and the alternative hypothesis \(H_{1}: F_{x_{2} \to x_{1} | x_{3}, ..., x_{M}} > 0\). The following F test can be applied to test the hypothesis:

\[
F = \frac{(RSS_{2} - RSS_{1}) / p}{RSS_{1} / (N - 2p - 1)}
\]

where \(RSS_{2} = \sum_{i=1}^{N}(\varepsilon_{1}'(i))^{2}\) is the residual sum of squares of the reduced model, \(RSS_{1} = \sum_{i=1}^{N}(\varepsilon_{1}(i))^{2}\) is the residual sum of squares of the full model, and \(N\) is the number of samples. If the p-value is less than the significance level of the F distribution, the null hypothesis that there is no causality can be rejected.

The conditional GC test is applied to each pair of variables in the process data to obtain a causal map. In addition, an adjacency matrix that represents a directed graph can also be constructed. If the variable \(x_{j}\) has an effect on \(x_{i}\), then the \(ij\)-th entry of the matrix is set to one. Otherwise, the \(ij\)-th entry equals zero.

## 2.3. Graph attention network based prediction
Let \(x(t) \in \mathbb{R}^{M}\) denote a vector consisting of a set of \(M\) variables at time \(t\). Then a data matrix with past \(T\) time steps can be written as \(x = [x(1), ..., x(T)]^{\top} \in \mathbb{R}^{T \times M}\). Given the past sequence of data, a sequence-to-sequence prediction model aims to predict a future sequence of data \(Y = [x(T+1), ..., x(T+H)]^{\top}\) where \(H\) is the prediction horizon. This section presents the proposed prediction method, which involves two main steps. Firstly, 1D-CNNs encode the past sequence of measurements into hidden vectors. Subsequently, the graph attention neural networks (GAT) utilize these hidden vectors as node features to predict future sequences. In addition, reversible instance normalization is used to deal with the nonstationarity in the process data and alleviate degradation of prediction performance when there are discrepancies in testing data and the training data. A summary of the proposed prediction model is shown in Fig. 2.

Fig. 2. Prediction model based on 1D-CNN and graph attention network.  
（注：原文此处含图2，展示了基于1D-CNN和图注意力网络的预测模型流程，包含输入序列、归一化、1D-CNN编码、GAT预测、全连接层（FC Layer）、反归一化、输出预测结果（y(t+1)）等环节）

### 2.3.1. Reversible instance normalization (RevIN)
In this study, faults are detected by monitoring prediction errors from the prediction model. When faults occur, the dynamics in the faulty data differ from the fault-free data used to train the model, resulting in large prediction errors. However, significant prediction errors can arise due to shifts in data distribution resulting from normal adjustments within the process, such as changes in setpoints or adjustments made by feedback control systems for disturbance compensation. To address this issue and prevent false alarms, we utilize reversible instance normalization (RevIN) (Kim et al., 2021) to reduce the effect of data distribution discrepancies on prediction accuracy. This allows the model to generate accurate predictions under various operating conditions, as long as the dynamics of new testing data remain consistent with the training data.

RevIN consists of two key stages: normalization and denormalization. Initially, the variables in the input sequence are normalized before feeding them into the neural network model for prediction. Once the model generates the output sequence of future data, it is denormalized using the statistics calculated during the normalization stage, resulting in the final predictions. In RevIN, the mean and variance for each variable \(x_{i}\), \(i=1,2,...,M\), in the input sequence are first calculated as:

\[
\mu_{i} = \frac{1}{T} \sum_{t=1}^{T} x_{i}(t) \quad (4)
\]
\[
\sigma_{i} = \sqrt{\frac{1}{T} \sum_{t=1}^{T} (x_{i}(t) - \mu_{i})^{2}} \quad (5)
\]

Using the calculated statistics, the input data can be normalized as:

\[
\overline{x}_{i}(t) = \gamma_{i} \cdot \frac{x_{i}(t) - \mu_{i}}{\sigma_{i}} + \beta_{i} \quad (6)
\]

where \(\gamma_{i}\) and \(\beta_{i}\) are learnable parameters for each variable. The prediction model then uses the transformed input sequence \(\overline{x}\) to perform predictions. After prediction, the output of the model \(\overline{Y} = [\overline{x}(T+1), ..., \overline{x}(T+H)]^{\top}\) is denormalized using the same statistics calculated in the normalization step. For the \(i\)-th output variable at step \(t\), the denormalization can be written as:

\[
\hat{y}_{i}(t) = \frac{(\overline{y}_{i}(t) - \beta_{i})}{\gamma_{i}} \cdot \sigma_{i} + \mu_{i} \quad (7)
\]

As a result, the \(\hat{y}_{i}(t)\) becomes the final prediction at time step \(t\).

### 2.3.2. 1-D convolutional neural network for encoding past measurements
One-dimensional CNN models have become popular for feature extraction from time series data in various fault detection and diagnosis applications (Kiranyaz et al., 2021). This study employs 1D-CNN models to encode past measurements into hidden vectors, used as node features in the graph attention neural network (GAT) model. Each variable is processed separately with 1D-CNN to ensure that interactions between variables are modeled solely by the GAT using the adjacency matrix learned from conditional Granger causality analysis. The 1D-CNN can be viewed as a mapping from \(\mathbb{R}^{T}\) to \(\mathbb{R}^{l}\), where \(l\) is the dimension of the node feature of the GAT model. After applying the normalization stage in RevIN using Eq. (6) to the \(i\)-th column of the data matrix \(x\) corresponding to the past \(T\) measurements of variable \(i\), 1D-CNN is applied to the normalized sequence of variable \(i\), and the output of the 1D-CNN is an \(l\)-dimensional hidden vector for variable \(i\).

### 2.3.3. Graph attention network with residual connections
The graph attention network (GAT) is one of the most popular graph neural network architectures and is considered the state-of-the-art neural architecture for learning with graphs (Bronstein et al., 2021). GAT was first introduced to use attention-based neighborhood aggregation to update the node features by attending to its neighbor nodes (Velickovic et al., 2017). Recently, GATv2, a modified version of the GAT, was proposed to improve the expressive power of the GAT model (Brody et al., 2021). In this study, we adopt the GATv2 structure and further modify it by adding residual connections to perform predictions.

In the proposed method, the process data is represented as a graph where each variable corresponds to a node, and the learned causal map from Section 2.2 captures the relationships between the nodes. To perform predictions for each node, the node feature is initialized with the latent vector encoded from the 1D-CNN models. Let \(h_{i}(t)\) denote the feature of node \(i\) at time \(t\). The one-step-ahead prediction of node \(i\) can be performed using the following equations. A scoring function \(e\) computes a score for each pair of connected nodes, which indicates the significance of the feature of node \(j\) to node \(i\):

\[
e_{ij} = \text{LeakyReLU}(a^{\top} (W_{1} h_{i}(t) + W_{2} h_{j}(t))) \quad (8)
\]

where \(W_{1} \in \mathbb{R}^{l \times l}\), \(W_{2} \in \mathbb{R}^{l \times l}\) and \(a \in \mathbb{R}^{2l}\) are trainable weights, and LeakyReLU is the nonlinear activation function. Then for node \(i\), the softmax function is used to normalize the attention scores across its neighbors \(j \in \mathcal{N}_{i}\):

\[
\alpha_{ij} = \text{softmax}_{j}(e_{ij}) = \frac{\exp(e_{ij})}{\sum_{j' \in \mathcal{N}_{i}} \exp(e_{ij'})} \quad (9)
\]

Then by using the normalized attention scores, node features of the neighbors of node \(i\) can be aggregated using:

\[
\tilde{h}_{i}(t) = \sum_{j \in \mathcal{N}_{i}} \alpha_{ij} W_{2} h_{j}(t) \quad (10)
\]

Finally, a residual connection is utilized to perform prediction:

\[
\hat{h}_{i}(t+1) = \tanh(\tilde{h}_{i}(t)) + h_{i}(t) \quad (11)
\]

where tanh is the hyperbolic tangent activation function. In the prediction step, the previous feature \(h_{i}(t)\) is directly added to the prediction \(\hat{h}_{i}(t+1)\), and the \(\tilde{h}_{i}(t)\) is used to represent the innovations of node features. By using the residual connection, gradient information can easily flow across the layer during training, and the prediction step can be viewed as an approximation of a discrete dynamical system (Qin et al., 2019).

After the prediction is made, linear layers \(f_{i}^{\text{out}}\) are applied to each node resulting in:

\[
\overline{y}_{i}(t+1) = f_{i}^{\text{out}}(\hat{h}_{i}(t+1)) \quad (12)
\]

Finally, the denormalization step in RevIN is applied to \(\overline{y}(t+1)\) using Eq. (7) to get the final prediction for all variables \(\hat{y}(t+1)\). If multiple-step-ahead predictions are needed, the newly predicted value can be treated as a real measurement and fed into the CNN-GAT model to perform predictions consecutively.

## 2.4. Fault detection
The CNN-GAT model, trained on fault-free data, is used for fault detection by continuously monitoring its prediction errors. Principal Component Analysis (PCA) based monitoring techniques are applied to create monitoring indices and control limits. The following rules can be used to identify system disturbances and faults. Disturbances, such as setpoint changes and disturbance compensation, can cause shifts in data distribution as the controllers transition the system to a new steady state. The reversible instance normalization technique in the model ensures that prediction accuracy remains unaffected by these shifts. Consequently, only dynamic variations deviating from the fault-free training data lead to abnormal prediction errors. Therefore, when the monitoring index temporarily rises above the control limit and then drops below it, it indicates a system disturbance that the feedback control systems can effectively reject. However, if the monitoring index consistently stays above the control limit, it suggests persistent abnormal dynamics and indicates the control system’s inability to compensate for the disturbance, which should be identified as a fault.

Let \(e(t) = y(t) - \hat{y}(t)\) denote the prediction errors for \(M\) variables at time \(t\). For \(N\) fault-free samples, we define the prediction error matrix \(E = [e(1), e(2), ..., e(N)]^{\top} \in \mathbb{R}^{N \times M}\).

After applying PCA to \(E\), the prediction error matrix of the hidden states can be decomposed as \(E = T P^{\top} + \tilde{T} \tilde{P}^{\top}\), where \(T\) and \(P\) correspond to the principal component subspace (PCS), and \(\tilde{T}\) and \(\tilde{P}\) correspond to the residual subspace (RS).

With \(n\) principal components, Hotelling’s \(T^{2}\) index can be used to monitor the PCS. For each \(e(t)\), its \(T^{2}\) index is defined as:

\[
T^{2}(t) = t(t) \Lambda^{-1} t(t)^{\top} \quad (13)
\]

where \(t(t) = e(t) P\) is the score vector, and \(\Lambda\) is the covariance matrix of the latent scores matrix \(T\). To monitor the components in RS, the squared prediction error (SPE) is used:

\[
\text{SPE}(t) = e(t) (I - P P^{\top}) e(t)^{\top} \quad (14)
\]

In this study, since both \(T^{2}\) and SPE indices are equally important, we use a combined monitoring index \(\phi\), which can be defined as follows (Dong and Qin, 2020):

\[
\phi(t) = T^{2}(t) + \text{SPE}(t) \cdot \frac{g}{h} \quad (15)
\]

where:

\[
g = \frac{\sum_{i=n+1}^{M} \lambda_{i}^{2}}{\sum_{i=n+1}^{M} \lambda_{i}}, \quad h = \frac{(\sum_{i=n+1}^{M} \lambda_{i})^{2}}{\sum_{i=n+1}^{M} \lambda_{i}^{2}} \quad (18)
\]

where \(\lambda_{i}\) is the \(i\)-th eigenvalue of the sample covariance matrix \(\frac{1}{N-1} E^{\top} E\). With \(\alpha\) defined as the confidence level, the control limit of the combined index is \(\chi_{n+h; \alpha}^{2}\).

## 2.5. Root cause diagnosis
After fault detection, the subsequent step involves identifying the root cause of the fault. Since the CNN-GAT model’s predictions are based on the causal relationships between variables, only variables causally linked to the root cause will exhibit significant prediction errors, while the predictions for other variables will remain unchanged. Therefore, a group of variables affected by the fault is selected by comparing their prediction errors to those of the fault-free data. The selection is based on the relative changes in prediction errors.

First, the mean \(\mu_{i}\) and standard deviation \(\sigma_{i}\) of the prediction errors from \(N\) fault-free samples for each variable \(i\) (\(i \in \{1, ..., M\}\)) are calculated as:

\[
\mu_{i} = \frac{1}{N} \sum_{t=1}^{N} e_{i}(t) \quad (19)
\]
\[
\sigma_{i} = \sqrt{\frac{1}{N} \sum_{t=1}^{N} (e_{i}(t) - \mu_{i})^{2}} \quad (20)
\]

Once a fault is detected, a deviation score for each variable in the faulty data is calculated using:

\[
D_{i}(t) = \frac{e_{i}(t) - \mu_{i}}{\sigma_{i}} \quad (21)
\]

To identify the set of fault-affected variables, a quantitative criterion for determining the candidates is proposed as follows:

\[
A_{i} = \frac{1}{N_{f}} \sum_{t=1}^{N_{f}} \overline{D_{i}(t)} \quad (22)
\]

where \(N_{f}\) is the window size of a sequence of faulty samples after the fault is detected, \(\overline{D_{i}(t)} = \frac{|D_{i}(t)|}{\sum_{i=1}^{M} |D_{i}(t)|}\) is the normalized absolute deviation score of variable \(i\) for the \(t\)-th sample. Since \(\sum_{i=1}^{M} \overline{D_{i}(t)} = 1\) holds for all samples, \(\sum_{i=1}^{M} A_{i} = 1\). In this work, if \(A_{i} > \frac{1}{M}\), the variable \(i\) will be selected as a fault-affected variable.

After identifying the set of fault-affected variables, a directed graph can be constructed using the causal map learned in Section 2.2. The graph consists of the candidate variables, and the presence of directed edges indicates causal relationships between the variables. If a variable in the graph has no incoming edges, it is considered the root cause of the fault.

# 3. Case study
The Tennessee Eastman Process (TEP) is widely recognized as a standard benchmark for assessing process monitoring and fault diagnosis methods. In this study, case studies were conducted utilizing a dataset from Reinartz et al. (2021), which comprises simulations of the TE process under normal operating conditions as well as diverse disturbances. The dataset contains 11 manipulated and 41 measured variables, including 19 product quality-related indices. However, given that the measurements related to product qualities are not continuously monitored during the process, they were excluded from the analysis. Additionally, two manipulated variables, namely the ‘‘compressor recycle valve’’ and the ‘‘stripper stem valve’’, were constant throughout the simulation and were thus not considered for analysis. Consequently, the case study focused on the remaining 31 variables, which are presented in Table 1.

Table 1. Process variables used in the case study.

| Index | Type | Description | Index | Type | Description |
| --- | --- | --- | --- | --- | --- |
| V1 | meas | A feed | V17 | meas | Stripper Underflow |
| V2 | meas | D Feed | V18 | meas | Stripper Temp |
| V3 | meas | E Feed | V19 | meas | Stripper Steam Flow |
| V4 | meas | A and C Feed | V20 | meas | Compressor Work |
| V5 | meas | Recycle Flow | V21 | meas | Reactor Coolant Temp |
| V6 | meas | Reactor Feed Rate | V22 | meas | Separator Coolant Temp |
| V7 | meas | Reactor Pressure | V23 | manip | D Feed Flow |
| V8 | meas | Reactor Level | V24 | manip | E Feed Flow |
| V9 | meas | Reactor Temperature | V25 | manip | A Feed Flow |
| V10 | meas | Purge Rate | V26 | manip | A and C Feed Flow |
| V11 | meas | Product Sep Temp | V27 | manip | Purge Valve |
| V12 | meas | Product Sep Level | V28 | manip | Separator Liquid Flow |
| V13 | meas | Product Sep Pressure | V29 | manip | Stripper Liquid Flow |
| V14 | meas | Product Sep Underflow | V30 | manip | Reactor Coolant Flow |
| V15 | meas | Stripper Level | V31 | manip | Condenser Coolant Flow |
| V16 | meas | Stripper Pressure | - | - | - |

## 3.1. Model training using fault-free data
A CNN-GAT prediction model was trained using 2000 simulated fault-free samples, with 1400 samples used for training and 600 samples for validation. Prior to the training phase, conditional Granger causality analysis was performed on each variable pair in the dataset to construct a causal map that was subsequently used for GAT predictions and fault diagnosis. The order of the VAR model in the analysis was chosen to be 10, and variables were determined to be causally related if the p-value of the F-statistic was less than 0.05.

We conducted experiments with various configurations and hyperparameters to optimize the CNN-GAT neural network model. To avoid overfitting caused by a large number of parameters, we designed shared 1D-CNN models for variables with the same units. For instance, temperature-related variables shared the same 1D-CNN model weights, but each variable was encoded individually without cross-variable interaction. This strategy resulted in five 1D-CNN models for feed rate, temperature, pressure, valve opening percentage, and electrical power. The model details are summarized in Table 2.

Table 2. Configurations of the CNN-GAT model.

| Module | Details | Output Shape |
| --- | --- | --- |
| CNN Encoder | Input shape: (60, 31) | - |
| | 1D-CNN × 5 | - |
| | Input (per variable): (60, 1) | (60, 1) |
| | Conv1D: (1, 16, kernel = 2, stride = 2)/tanh | (30, 16) |
| | Conv1D: (16, 16, kernel = 2, stride = 2, groups = 16)/tanh | (15, 16) |
| | Conv1D: (16, 1, kernel = 1, stride = 1)/tanh | (15, 1) |
| | Output shape (all variables): (15, 31) | (15, 31) |
| GAT for Predictions | Input shape: (15, 31) | - |
| | ResGAT: (15, 15, n_heads = 1) | (15, 31) |
| | Linear × 31: (15, 1) | (1, 31) |

Prior to training, the variables were scaled to a range between 0 and 1. The input step size was set to 60, and the prediction horizon \(H\) was fixed to five. Training the model for a longer sequence helps improve its ability to learn the dynamics, even though only one-step-ahead prediction is needed during the online monitoring stage. The model was trained using PyTorch’s Adam optimizer, with a learning rate of 0.001 for 100 epochs. Using the trained CNN-GAT model, we then built a PCA model for the one-step-ahead prediction errors from the fault-free data. The number of principal components for the PCA model is selected so that the chosen PCs capture 95% of the variance. The combined index is used for monitoring, and the confidence level for calculating the control limit is chosen to be 99%.

To demonstrate the effectiveness of our proposed method in distinguishing faults from other disturbances that can be compensated for by the feedback control system, we compared our method with two other approaches: dynamic-inner canonical correlation analysis (DiCCA) (Dong et al., 2020) and sequence to sequence prediction with LSTM (Seq-to-seq LSTM) (Malhotra et al., 2016).

DiCCA is a latent variable model that uses high-order autoregressive (AR) models to extract dynamic latent variables from high-dimensional time series data. The fault detection procedure proposed in Dong and Qin (2020) was utilized, which involves constructing a fault detection index and a control limit using PCA models from fault-free data and monitoring new data with the trained models. Following the procedure, the order of the AR model in DiCCA was set to 12, the number of latent variables was selected to be 10, and the PCA models were built to capture 95% of the variance. The confidence level for computing the control limit was chosen to be 99%.

Seq-to-seq LSTM is a widely used neural network model for predicting time series data. It consists of an encoder and a decoder LSTM network, where the encoder transforms the input sequence into a fixed-length vector, and the decoder generates an output sequence. Similar to our CNN-GAT model, a sequence-to-sequence LSTM prediction model was trained using fault-free data, and PCA-based monitoring techniques were applied to monitor the prediction errors. The length of the encoding sequence was set to 60, and the dimension of the latent states of seq-to-seq LSTM was set to 10. The model was trained using PyTorch’s Adam optimizer, with a learning rate of 0.001 for 100 epochs. After training the model, a PCA model used to monitor the prediction errors was constructed to capture 95% of the variance, and the confidence level for computing the control limit for the combined index was set to 99%.

## 3.2. Fault detection and diagnosis results
Once the models were trained using fault-free data, they were applied to various simulated disturbance cases. While some of these disturbances are not faults as feedback controllers within the process can reject them (Qin and Zheng, 2013; Shang et al., 2015; Zhu et al., 2017; Zhu and Qin, 2019), many previous studies have reported high fault detection rates for all disturbance cases due to discrepancies between the distribution of fault-free data and new data after the control system moves the process into a new steady state during disturbance rejection. To demonstrate the effectiveness of our proposed method in handling the nonstationarity of process data and shifts in data distribution caused by normal operation adjustments, we applied our fault detection method to 15 disturbance cases. Based on the detection results, the disturbances can be divided into three categories: disturbances that do not show abnormal dynamic variations, disturbances with transient abnormal dynamics, and disturbances with persistent abnormal dynamics. In the first category, the monitoring index calculated from the data collected after the introduction of the disturbance did not exceed the control limit, indicating no abnormal dynamics. In the second category, the monitoring index temporarily rose above the control limit, indicating the occurrence of transient abnormal dynamics that the feedback control systems can effectively reject. In the third category, the monitoring index consistently remained above the control limit, indicating the presence of persistent abnormal dynamics, which should be identified as a fault. Table 3 summarizes the monitoring results from our proposed fault detection method for all 15 disturbances.

Table 3. Summary of monitoring results from the proposed method.

| Category | Case number | Disturbance description |
| --- | --- | --- |
| Disturbances without abnormal dynamics | IDV(3) | D feed temperature (Step) |
| | IDV(5) | Condenser cooling water inlet temperature (Step) |
| | IDV(9) | D feed temperature (Random variation) |
| | IDV(15) | Condenser cooling water valve (Sticking) |
| Disturbances with transient abnormal dynamics | IDV(1) | A/C feed ratio, B composition constant (Step) |
| | IDV(2) | B composition, A/C ratio constant (Step) |
| | IDV(4) | Reactor cooling water inlet temperature (Step) |
| | IDV(7) | C header pressure loss (Step) |
| Disturbances with persistent abnormal dynamics | IDV(6) | A feed loss (Step) |
| | IDV(8) | A, B, and C feed composition (Random variation) |
| | IDV(10) | C feed temperature (Random variation) |
| | IDV(11) | Reactor cooling water inlet temperature (Random variation) |
| | IDV(12) | Condenser cooling water inlet temperature (Random variation) |
| | IDV(13) | Reaction kinetics (Drift) |
| | IDV(14) | Reactor cooling water valve (Sticking) |

We also provide fault detection and root cause diagnosis results for four cases in detail, including two disturbances (IDV1, IDV7) with transient abnormal dynamics that result in shifts in data distribution. These cases demonstrate the performance of our proposed prediction model in dealing with data distribution shifts due to control adjustment and the effectiveness of our fault detection method in accurately reflecting the operating condition of the process. The other two disturbances (IDV10, IDV14) should be identified as faults. These cases demonstrate the effectiveness of our prediction model in making predictions based on the causal relationship between variables instead of correlation structures in data. As a result, only the predictions of fault-related variables show abnormal prediction errors, which can then be effectively used to locate the root cause of the fault.

### 3.2.1. Disturbance with transient abnormal dynamics: IDV(1)
This disturbance is a step change in the A/C feed ratio in stream 4, which causes a decrease in the amount of A in the recycling stream, eventually affecting the composition of A in stream 6. To counteract the disturbance, the feedback controller adjusts the manipulated variable A feed flow valve (V25) to increase the A feed flow (V1). This disturbance propagates throughout the process, impacting various variables until the controllers settle the disturbance and establish a new steady state. Based on this analysis, feedback control systems can effectively reject this type of disturbance, and the root cause of the disturbance is identified as V25.

Fig. 3 compares the monitoring results of DiCCA, the seq-to-seq LSTM model, and the proposed CNN-GAT model. In the plot, an alarm for abnormality is triggered when five consecutive samples exceed the control limit. It can be observed that after the disturbance is introduced at the 600th sample, the monitoring indices for all three models exceed their corresponding control limits. However, compared to the other two models, the index from the proposed model drops below the control limit, indicating that the process dynamics have returned to normal. This is consistent with the operating conditions since feedback control systems compensate for the disturbance and move the process to a new steady state. Differences in the monitoring results can be seen from their prediction results in Fig. 4, which shows the one-step-ahead predictions for some variables. The DiCCA and seq-to-seq LSTM models become inaccurate after the process reaches a new steady state, causing discrepancies in the distribution of prediction errors of new data and fault-free data used to train the models. In contrast, the proposed CNN-GAT model accurately predicts the process dynamics after the disturbance settles due to the designed mechanism for handling shifts in data distribution.

Fig. 3. Disturbance IDV(1): comparison of monitoring results.  
（注：原文此处含图3，横轴为样本数（0-1600），纵轴为监测指标值，展示了DiCCA、Seq-to-seq LSTM、CNN-GAT三种模型在IDV(1)扰动下的监测指标变化，含控制限横线及扰动发生时刻（600样本处）标注）

After detecting abnormal dynamics, the proposed framework performs fault diagnosis to identify the root cause of the disturbance. Fig. 5 shows the deviation scores calculated for the prediction errors of the CNN-GAT model using Eq. (21). Since many variables are affected by the disturbance, directly identifying the root cause by looking at the scores is challenging. Therefore, the fault diagnosis procedure is followed. First, the anomaly score \(A\) of the first 50 faulty samples collected after the alarm is triggered is calculated using Eq. (22). Then, based on the anomaly score, a set of fault-affected variables is selected. Finally, a directed graph, shown in Fig. 6(a), is constructed for the candidate variables using the causal map developed from the normal data at the beginning of the model training stage. If the causal map indicates a causal relationship between two variables among the candidate variables, a directed edge is drawn in the graph. The node marked in orange in the plot is the node without incoming edges, and in this case, the variable V25 is the only node with no incoming edges. Therefore, V25 is identified as the root cause of the disturbance, which is consistent with the root cause derived from the disturbance description and process diagram.

Fig. 4. Disturbance IDV(1): comparison of prediction results.  
（注：原文此处含图4，展示了IDV(1)扰动下部分变量（A feed、D feed、Reactor feed rate等）的实测值与三种模型（DiCCA、Seq-to-seq LSTM、CNN-GAT）的预测值对比，横轴为样本数）

Fig. 5. Disturbance IDV(1): deviation scores calculated from prediction errors of the CNN-GAT model.  
（注：原文此处含图5，横轴为样本数（600-1000），纵轴为偏差分数，展示了CNN-GAT模型预测误差的偏差分数变化）

Fig. 6. Directed graph of fault-affected variables constructed from the causal map. The node marked in orange is the node without incoming edges, which is identified as the root cause.  
（注：原文此处含图6，(a)为IDV(1)的故障影响变量有向图，(b)为IDV(7)的故障影响变量有向图，橙色节点为无入边的根因变量）

### 3.2.2. Disturbance with transient abnormal dynamics: IDV(7)
This disturbance is characterized by a step change in the C header pressure, which causes a sharp drop in the flow of stream 4 (V4). According to the design of the feedback control system in the TE process, controllers will adjust the corresponding valve V26 to compensate for the disturbance. Therefore, the root cause of the disturbance can be identified as the manipulated variable V26, and the controller can reject the disturbance IDV(7).

Fig. 7 shows the monitoring results from all three models. Similar to the disturbance case IDV(1), all three models can detect the occurrence of the disturbance introduced at the 600th sample. However, only the index from the CNN-GAT model drops below the control limit, while the indices of the other two models continue to show abnormality. According to the analysis from the disturbance description, the feedback control system can compensate for this disturbance by adjusting valve V26. Therefore, the monitoring results from the proposed model can accurately reflect the process condition and exhibit only a brief period of abnormality before the disturbance is rejected. Fig. 8 presents the one-step-ahead prediction results for part of the variables from all three models. It can be observed that all three models make accurate predictions before the disturbance is introduced. However, due to the sharp changes in V26, the data distribution differs from the data used to train the models. As a result, the predictions from the DiCCA and Seq-seq LSTM models become inaccurate, leading to constant alarms in the monitoring results. On the contrary, once the disturbance is settled and the dynamics return to normal, the predictions from the CNN-GAT model become accurate, resulting in its monitoring index dropping below the control limit.

Fig. 7. Disturbance IDV(7): comparison of monitoring results.  
（注：原文此处含图7，横轴为样本数（0-1600），纵轴为监测指标值，展示三种模型在IDV(7)扰动下的监测指标变化）

Fig. 8. Disturbance IDV(7): comparison of prediction results.  
（注：原文此处含图8，展示IDV(7)扰动下部分变量的实测值与三种模型预测值对比，横轴为样本数）

Fig. 9 shows the deviation scores calculated from the prediction errors of the CNN-GAT model. The scores indicate that fewer variables are affected by this disturbance compared to IDV(1). The proposed fault diagnosis procedure was then applied, and a directed graph shown in Fig. 6(b) is constructed for the fault-affected variables using the causal map. The node corresponding to V26 is the only one without incoming edges, suggesting that V26 is the root cause, which is consistent with the analysis based on engineering knowledge.

Fig. 9. Disturbance IDV(7): deviation scores calculated from prediction errors of the CNN-GAT model.  
（注：原文此处含图9，横轴为样本数（600-1000），纵轴为偏差分数，展示CNN-GAT模型预测误差的偏差分数变化）

### 3.2.3. Disturbance with persistent abnormal dynamics: IDV(10)
The disturbance IDV(10) introduces random variations in the temperature of the C feed, which affects the temperature of the gas mixture in stream 4. As a result, the influence of the disturbance should be first observed at the temperature in the stripper (V18). Since there is no temperature control on the stripper unit, the feedback control system cannot compensate for the disturbance. As a result, this disturbance should be detected as a fault, and V18 should be identified as the root cause.

Fig. 10 shows the monitoring results from all three models. The DiCCA and Seq-to-seq models can successfully detect the fault. In addition, unlike the results from disturbance IDV(1) and IDV(7), the monitoring index from the CNN-GAT model consistently shows abnormality, indicating a fault has occurred. This disturbance case demonstrates the capability of the proposed fault detection method in separating an actual fault from other disturbances that can be compensated for by controllers. After calculating the abnormality score \(A\) using Eq. (22) from the first 50 samples after detecting the fault, only V18 is determined as the fault-affected variable. This observation is also reflected in Fig. 11, which displays the deviation score obtained from the CNN-GAT model’s prediction results. Consequently, V18 is identified as the root cause of the fault, which aligns with the analysis from the disturbance description.

Fig. 10. Disturbance IDV(10): comparison of monitoring results.  
（注：原文此处含图10，横轴为样本数（0-1600），纵轴为监测指标值，展示三种模型在IDV(10)扰动下的监测指标变化）

Fig. 11. Disturbance IDV(10): deviation scores calculated from prediction errors of the CNN-GAT model.  
（注：原文此处含图11，横轴为样本数（600-1000），纵轴为偏差分数，展示CNN-GAT模型预测误差的偏差分数变化）

### 3.2.4. Disturbance with persistent abnormal dynamics: IDV(14)
The disturbance IDV(14) is the stiction of the reactor cooling water valve, which is clearly a fault. Despite the control system’s attempts to compensate, it will not achieve the same level of performance until the valve is repaired. Therefore, the disturbance will be observed in temperature-related measurements at the reactor.

Fig. 12 shows the monitoring results from the DiCCA, Seq-to-seq LSTM, and the CNN-GAT model. All three models can successfully detect the occurrence of the fault. However, the models differ in their prediction performances, as shown in Fig. 13. The DiCCA and Seq-to-seq LSTM models exhibit abnormal predictions for variables unrelated to the fault, such as ‘‘A Feed’’ (V1) and ‘‘purge valve’’ (V27) for the Seq-to-seq LSTM model and ‘‘A and C Flow’’ (V26) for the DiCCA model. In contrast, for the CNN-GAT model, only the fault-affected variable ‘‘Reactor CW out Temp (V21)’’ shows abnormal prediction errors among all the variables shown in this plot. As a result, the CNN-GAT can effectively reveal the fault-affected variables using the prediction errors.

Fig. 12. Disturbance IDV(14): comparison of monitoring results.  
（注：原文此处含图12，横轴为样本数（0-1600），纵轴为监测指标值，展示三种模型在IDV(14)扰动下的监测指标变化）

Since there are no significant shifts in data distribution in this disturbance, the differences in the prediction performance from the three models cannot be attributed to the discrepancies between the distribution of new data and fault-free data used to train the model. Instead, these differences arise from how the predictions are made in these three models. The DiCCA and Seq-to-seq LSTM models learn the correlation structure of the training data to make predictions. Consequently, if the model fails to learn the correct correlation structure, it may produce abnormal predictions for variables unrelated to the fault, even though they remain unaffected. In contrast, the CNN-GAT model uses the causal map to capture the interactions between nodes and make predictions. Hence, if a fault affects a variable, only the causally related variables will exhibit significant prediction errors, while the remaining variables will continue to produce normal predictions.

Fig. 13. Disturbance IDV(14): comparison of prediction results.  
（注：原文此处含图13，展示IDV(14)扰动下部分变量的实测值与三种模型预测值对比，横轴为样本数）

Fig. 14 shows the deviation score for this fault calculated from the CNN-GAT model. Unlike the disturbance cases IDV(1) and IDV(7), where multiple variables from different locations in the process are affected, only three variables display significant deviations. These variables are ‘‘Reactor Temperature’’ (V9), ‘‘Reactor CW out Temp’’(V21), and ‘‘Reactor Coolant Flow Valve’’ (V30). Therefore, the root cause of the fault is identified to be related to the cooling of the reactor.

Fig. 14. Disturbance IDV(14): deviation scores calculated from prediction errors of the CNN-GAT model.  
（注：原文此处含图14，横轴为样本数（600-1000），纵轴为偏差分数，展示CNN-GAT模型预测误差的偏差分数变化）

# 4. Conclusion
This study presents an unsupervised fault detection and root cause diagnosis method using predictions from a neural network model that consists of one-dimensional convolutional neural networks and a graph attention network (CNN-GAT). To address shifts in data distribution that are caused by normal adjustments by feedback controllers, reversible instance normalization is applied. Furthermore, using conditional Granger causality analysis, a causal map is derived from fault-free data and incorporated into the graph attention network as the adjacency matrix. This allows the CNN-GAT model to learn and use relationships that go beyond the correlation structure within the data. As a result, the prediction errors from a CNN-GAT model trained using fault-free data can be used to perform monitoring and to identify a set of fault-affected variables. Upon detecting faults, root cause diagnosis can be quickly performed using the learned causal map by constructing a directed graph for the fault-affected variables. The performance of the proposed framework is demonstrated using various disturbance cases in the Tennessee Eastman process. Compared to the DiCCA and Seq-to-seq LSTM models, the monitoring results of CNN-GAT represents the process operational conditions more accurately and is able to distinguish real faults from normal control adjustments. Furthermore, the proposed fault diagnosis procedure can be used to identify the root causes of disturbances and faults based on the CNN-GAT model.


## Appendix. Comparative analysis between GAT models and CNN models
To assess the effectiveness of the GAT model in our proposed framework, we conducted a comparative analysis between the GAT model and a CNN model. We trained a new model by replacing the GAT with a CNN model while keeping the other components of the proposed neural network unchanged. Specifically, we replaced the GAT model with two convolution layers, separated by a hyperbolic tangent activation: Conv1D(31,64, kernel=1) followed by Conv1D(64,31, kernel=1). After training the new model, we applied the same fault diagnosis procedure to its prediction results. For comparison, we used the same causal map constructed by the conditional Granger analysis to build a directed map for the fault-affected variables, enabling root cause diagnosis for the new model that was composed solely of CNNs. Unlike the GAT model, CNN layers lack a mechanism to ensure predictions are based on causal relationships. Instead, they learn to make predictions by discovering correlations between the hidden features encoded for different variables. Consequently, during the root cause diagnosis procedure, the fault-affected variables selected based on prediction errors could be misidentified, leading to inaccurate diagnosis results. Fig. A.15 displays the directed graph constructed for the fault-affected variables obtained from the prediction results of the model without GAT. For IDV(1), both variable 25 and variable 29 lack incoming edges, which should be identified as the root cause according to the rules proposed in this study. However, based on the analysis in Section 3.2.1, the root cause should only be pinpointed as V25. This inaccurate diagnosis result is due to the wrongly included fault-affected variables caused by the lack of causal relationship-based prediction in the CNN model. Similarly, for IDV(7), V28 is wrongly included as the fault-affected variable, leading to its misidentification as the root cause of this disturbance. The absence of causal relationship-based prediction in the CNN model results in these misleading diagnosis outcomes.

Fig. A.15. Directed graph of fault-affected variables constructed from CNN-only prediction results. The nodes marked in orange are the nodes without incoming edges, identified as the root causes.  
（注：原文此处含图A.15，(a)为IDV(1)的CNN-only模型故障影响变量有向图，(b)为IDV(7)的CNN-only模型故障影响变量有向图，橙色节点为误判的根因变量）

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