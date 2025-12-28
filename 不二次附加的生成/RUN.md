# The Thirty-Eighth AAAI Conference on Artificial Intelligence (AAAI-24)
## Root Cause Analysis in Microservice Using Neural Granger Causal Discovery
Cheng-Ming Lin, Ching Chang, Wei-Yao Wang, Kuang-Da Wang, Wen-Chih Peng  

## Abstract
In recent years, microservices have gained widespread adoption in IT operations due to their scalability, maintenance, and flexibility. However, it becomes challenging for site reliability engineers (SREs) to pinpoint the root cause due to the complex relationships in microservices when facing system malfunctions. Previous research employed structured learning methods (e.g., PC-algorithm) to establish causal relationships and derive root causes from causal graphs. Nevertheless, they ignored the temporal order of time series data and failed to leverage the rich information inherent in the temporal relationships. For instance, in cases where there is a sudden spike in CPU utilization, it can lead to an increase in latency for other microservices. However, in this scenario, the anomaly in CPU utilization occurs before the latency increase, rather than simultaneously. As a result, the PC-algorithm fails to capture such characteristics. To address these challenges, we propose RUN, a novel approach for root cause analysis using neural Granger causal discovery with contrastive learning. RUN enhances the backbone encoder by integrating contextual information from time series, and leverages a time series forecasting model to conduct neural Granger causal discovery. In addition, RUN incorporates Pagerank with a personalization vector to efficiently recommend the top-k root causes. Extensive experiments conducted on the synthetic and real-world microservice-based datasets demonstrate that RUN noticeably outperforms the state-of-the-art root cause analysis methods. Moreover, we provide an analysis scenario for the sock-shop case to showcase the practicality and efficacy of RUN in microservice-based applications. Our code is publicly available at https://github.com/zmlin1998/RUN.

# 1 Introduction
Root cause analysis plays a crucial role in numerous domains such as cloud system operations (Soldani, Forti, and Brogi 2022), manufacturing processes (Oliveira, Migu´eis, and de Moura Borges 2023), or telecommunications networks (Chen et al. 2022). For instance, during the manufacturing process of wafers, if the thickness of a wafer is found to deviate from the standard, root cause analysis can be employed to identify the specific manufacturing step that caused the abnormal thickness. By applying root cause analysis to sensor data with complex relationships, these situations can effectively pinpoint the underlying causes when a system malfunction occurs.

In recent years, as the companies experience continued growth, the system operations have scaled up and grown increasingly complex. Therefore, these organizations have opted to migrate from the so-called monolithic architecture to microservice architecture (Liu et al. 2021). Microservice architecture offers benefits such as better scalability, easier maintenance, and greater flexibility. Each service can be independently scaled based on demand, enabling efficient resource utilization. Developers can focus on individual services, making it simpler to debug, test, and deploy changes. Despite the numerous benefits of microservices, when an anomaly arises in one service, the interdependencies among services can create a domino effect, resulting in subsequent issues and ultimately leading to system failure (Zhang et al. 2022). In such scenarios, in-depth analysis becomes imperative to identify the culprit of the anomaly and mitigate the problem effectively.

However, in microservice monitoring systems, only the operational values of the system are recorded, without documenting the relationships between them. Hence, researchers have recently employed causal structure discovery-based techniques for Root Cause Analysis (RCA) in cloud applications (Wang et al. 2023), aiming to identify the underlying causes of anomalies. Figure 1 illustrates a flow of RCA using the causal structure discovery-based approach. When the anomaly detection alarm is triggered by an anomalous Key Performance Indicator (KPI), engineers initially designate that particular KPI as the trigger point. Subsequently, they aim to identify the underlying root cause of this trigger point. To achieve this, they construct a causal graph that establishes relationships between different KPIs, allowing them to precisely pinpoint the culprit of the anomaly using the insights provided by the causal graph.

*Figure 1: An example of causal structure discovery-based techniques for RCA. (Anomalous KPI (trigger point) → Derive the causal graph from multivariate time series → Identify the root cause from the causal graph → Root cause; Observe an anomalous KPI and identify the root cause)*

Copyright © 2024, Association for the Advancement of Artificial Intelligence (www.aaai.org). All rights reserved.  
206

On the other hand, the Granger causality (Granger 1969) analysis is another widely recognized approach used to assess whether a set of time series x is a causal factor for another set of time series y. Granger causality has gained attention and is widely acknowledged for its advantages of interpretability and compatibility with the emergence of deep learning (Tank et al. 2022). Previous works (Nauta, Bucur, and Seifert 2019) utilized time series forecasting models and interpreted model parameters as the relationships between variables to establish causal relationships. However, prior approaches in neural Granger causal discovery have not effectively leveraged the contextual information inherent in temporal data.

The previous approach (Yue et al. 2022) generated positive and negative samples at instance-wise and temporal dimensions for generating fine-grained representations for any granularity. However, we notice that real-world time series often exhibit multiple-periodicity. For instance, the temperature tends to reach its peak at noon every day, there is an influx of people in the city during weekends, and electricity consumption significantly increases during the summer every year. Therefore, this approach might inadvertently treat timestamps with the same periodicity as negative pairs, even though they actually hold similar significance.

To tackle these challenges, we propose a novel framework RUN, which employs a self-supervised neural Granger causal discovery approach for conducting root cause analysis. To capture contextual information in time series, we employ a self-supervised learning scheme that ensures timestamps with diverse contexts, but the same timestamps are learned to exhibit proximity, where we only treat the identical timestamps as positive pairs for contrastive learning. This way aims to prevent the inclusion of erroneous information stemming from negative pairs. After enhancing the backbone encoder to acquire improved representations, we utilize neural Granger causal discovery to explore the causal relationships among variables. Subsequently, we proceed to identify the root causes of the trigger point within the acquired causal graph using Pagerank with a personalized vector. Comprehensive experiments conducted on both synthetic and real-world microservice-based datasets conclusively demonstrate that our proposed framework outperforms state-of-the-art root cause analysis methods.

Our main contributions are summarized as follows:
- We propose a self-supervised neural Granger causal discovery-based root cause analysis framework RUN, which captures contextual information in temporal data, and then leverages the time series forecasting model to construct a causal graph between multivariate time series. RUN employs Pagerank on the derived causal graph to identify the root cause of the trigger point.
- We introduce an innovative self-supervised learning method for time series data that exclusively treats identical timestamps with distinct contextual information as positive pairs. This approach mitigates the problem of misidentifying timestamps with similar periodicity as negative pairs, thereby preventing the separation of representations for timestamps sharing the same periodicity.

*Figure 2: Illustrations of contextual information from the same timestamps but with different contexts. The red window and green window respectively represent two distinct types of contextual information. The same timestamp with different contexts should be close. (Positive pair)*

*Figure 3: An illustrated issue of negative pair selection. (181, 100, 125, 150, 175, 200; Negative pair?)*

- RUN outperforms existing state-of-the-art methods on synthetic datasets and data generated from a real-world application. We further conduct an ablation study to validate the effectiveness of our contrastive learning method.

# 2 Related Work
## 2.1 Root Cause Analysis in Microservices
Within large organizations, the adoption of microservices has become the prevailing architecture due to its advantages in terms of enhanced scalability, simplified maintenance, and increased flexibility. When the anomaly detection alarm is activated by an anomalous KPI, engineers often have to invest a significant amount of time to pinpoint the underlying cause behind this anomaly. Consequently, they engage in the development of automated root cause analysis systems to mitigate the time spent on the investigation. ϵ -diagnosis (Shan et al. 2019) considers the time series of KPIs and computes the similarity between them during normal periods and abnormal periods, which serves as an anomaly indicator. AutoMAP (Ma et al. 2020) utilizes the PC-algorithm to construct a causality graph based on the KPIs. It further conducts a random walk to determine the candidate’s root causes. RCD (Ikram et al. 2022) employs the hierarchical and localized learning algorithm. It deems the failures as an intervention, and adopts a divide-and-conquer scheme to divide the variables into multiple subsets for conducting Ψ-PC to find interventional targets from each subset. The candidate root causes from all subsets are then combined, and the same process is iteratively applied until further splitting of candidate root causes is not possible. Nonetheless, these methods rely on similarity or the PC-algorithm, both of which overlook the essential role of temporal dependency in root cause analysis. For instance, when a sudden spike in CPU utilization occurs, it can lead to increased latency in other microservices, effectively encompassing the temporal dimension of the information. Therefore, we aim to develop a neural Granger causal discovery method that can leverage the temporal dependency to identify the root causes more accurately.

207

## 2.2 Neural Granger Causal Discovery
As deep Neural Networks (NNs) continue to advance rapidly, researchers have started using Recurrent Neural Networks or other Temporal Convolutional Networks to infer nonlinear Granger causality. MSNGC (Fan et al. 2023) extracts diverse causal information from the data, considering various delay ranges, and effectively integrates them using learned attention weights. Tank et al. (2022) applies structured component-wise multilayer perceptrons (MLPs) combined with sparsity-inducing penalties on the weights. CUTS (Cheng et al. 2023) utilizes EM-Style joint causal graph learning and missing data imputation for irregular temporal data. Nevertheless, previous works have not effectively leveraged contextual information in time series data. As a result, we present an innovative approach for time series contrastive learning that enables to the capture of contextual information from identical timestamps but with different contexts, as depicted in Figure 2.

*Figure 4: Overview of our proposed framework, RUN, consisting of three stages: 1) Maximizing the positive pair to capture the contextual information; 2) Neural Granger causal discovery to derive the causal graph from multivariate time series; and 3) The diagnosis stage infers the root cause from the obtained causal graph. (Pre-training Stage: y1 → Encoder → Projector; y2 → Encoder → Projector; Share weight; Maximize Agreement; Positive Pair. Neural Granger Causal Discovery: xm → Encoder → Decoder → Next Timestamp; Causal Graph Construction. Diagnosis: a10ff, a11, a22, C13, C23 → PageRank → Top-K Root Cause)*

## 2.3 Contrastive Learning
Contrastive learning has been widely used in various domains, such as natural language processing (NLP) (Gao, Yao, and Chen 2021), computer vision (CV) (Chen and He 2021), and time series (Yue et al. 2022). TS2Vec (Yue et al. 2022) samples positive pairs which are the same timestamp with different contexts, and negative pairs which are different timestamps. However, we observe that real-world time series frequently demonstrate multiple-periodicity. With the advancement of contrastive learning, (Grill et al. 2020; Chen and He 2021) argue that it can perform well even without negative pairs because they aim to prevent the inclusion of incorrect negative pairs. Hence, we propose an innovative approach that exclusively leverages identical timestamps as positive pairs for self-supervised learning. This scheme is designed to prevent the incorporation of information from negative pairs. In Figure 3, we can observe that the time series data exhibits periodic patterns. Therefore, if we were to consider the two circled red points on the graph as negative pairs, it would lead to incorporating incorrect information from them.

# 3 Problem Formulation
The monitoring system will monitor the operational status of the microservice system through KPIs, and in typical scenarios, we pinpoint the root cause when an anomalous KPI triggers the anomaly detection system. We term the anomalous KPI as a trigger point and subsequently identify the underlying root causes behind the trigger point. These KPIs belong to multivariate time series data. In the microservice architecture, identifying the underlying causes for the anomaly can be formalized as follows. Multivariate time series X consists of N features, \(X=[X_{1}, X_{2}, ..., X_{N}]\). We collect the corresponding time series with a specified time period T, each time series can be denoted as \(X_{i}=[x_{i}^{1}, x_{i}^{2}, ..., x_{i}^{T}]\), \(X \in \mathbb{R}^{N ×T}\). We utilize the neural Granger causal discovery method to derive the causal graph \(\hat{G}={V, E}\), where nodes V denotes each feature \(X_{i}\) and edges E denotes that feature \(X_{i}\) Granger causes feature \(X_{j}\). Our goal is to identify the root cause \(X_{culprit }\) which leads to the trigger point within the causal graph \(\hat{G}\).

208

# 4 Methodology
Our proposed framework is shown in Figure 4, which consists of three stages: the pre-training stage, the neural Granger causal discovery stage, and the diagnosis stage. In the pre-training stage, we enhance the backbone encoder to generate informative time series representations that incorporate contextual information. This enhancement is achieved by maximizing the agreement among instances with the same timestamp but with different contexts. In the neural Granger causal discovery stage, we utilize the time series forecasting model to exploit the causal graph and prune the spurious edge to get the final Directed Acyclic Graphs (DAGs). In the diagnosis stage, we apply a random walk algorithm called Pagerank with a personalization vector which recommends the most likely root causes based on the causal graph.

*Figure 5: Overview of time series forecasting. There are N independent neural networks for each time series \(\dot{z}\) to predict their causal relationships. (Encoder 210rr. 11o → Decoder; 0319 → Encoder 9220 → Decoder; 0120m → X2; Xni → 2n → Decoder)*

## 4.1 Pre-training Stage
We utilize DLinear (Zeng et al. 2023) as our backbone encoder for time series forecasting. In order to enhance our backbone encoder, we design contrastive learning without relying on negative pairs. We consider that negative pairs are not suitable for time series because they exhibit periodic patterns as depicted in Figure 3. When selecting different timestamps as negative pairs, it is possible that they belong to the same periodicity. If we choose the incorrect negative pairs, it may lead to separating embeddings that should be similar. Therefore, we learn the context information by considering instances with the same timestamp but with different contexts as positive pairs.

First, we utilize random cropping following (Yue et al. 2022) by randomly sampling two overlapping time segments \(y_{1}\) and \(y_{2}\), 
\[y_{1}=\left[a_{1}, b_{1}\right], y_{2}=\left[a_{2}, b_{2}\right], 0<a_{1} \leq a_{2} \leq b_{1} \leq b_{2} \leq T .\]

The two views \(y_{1}\) and \(y_{2}\) are processed by our backbone encoder f and a projector g. To learn the contextual information without negative pairs, we utilize the same schema of SimSiam (Chen and He 2021). We denote the two representations as \(z_{1}=g(f(y_{1}))\) and \(p_{2}=f(y_{2})\), and maximize the similarity between both sides. Here, we define our loss function as follows: 
\[L_{con }=-\frac{1}{2}\left(cos \left(z_{1}, stopgrad\left(p_{2}\right)\right)+cos \left(stopgrad\left(p_{1}\right), z_{2}\right)\right) .\]

## 4.2 Neural Granger Causal Discovery Stage
RUN represents the causal graph as a Causal Attention Matrix \(G={0 ≤\alpha_{i j} ≤1}\), ∀i, \(j \in[1,2, ..., N]\), where the element \(\alpha_{i j}\) demonstrates the attention score from \(X_{i}\) to \(X_{j}\). Each element \(\alpha_{i j}\) serves as a trainable parameter, contributing to identifying causal relationships among time series. We define the final causal graph \(\tilde{G}={g_{i j} \in[0,1], \forall i, j \in[1,2,...,N]}\). If the attention score \(\alpha_{i j}\) is beyond a certain threshold, \(g_{i j}\) will be 1, indicating that time series \(X_{i}\) Granger causes \(X_{j}\). The proposed neural Granger causal discovery comprises two components: time series forecasting and causal graph discovery.

### Time Series Forecasting
In time series forecasting, we propose N independent neural network \(f_{\theta_{i}}\) for time series \(X_{i}\) to fit its data generation function (Cheng et al. 2023). We define the input for our model by applying a sliding window with a size of w across all the historical time series x and multiplying with corresponding attention score \(\alpha_{n i}\) and the forecast \(\hat{x}_{i}\) at timestamp t is the output of the neural network \(f_{\theta_{i}}\) 
\[\begin{array} {r}{\hat {x}_{i}^{t}=f_{\theta _{i}}(X\odot G)=f_{\theta _{i}}(x_{1}^{t-w:t-1}\odot \alpha _{1i},...,x_{N}^{t-w:t-1}\odot \alpha _{Ni}),}\\ {i=1,2,... ,N.}\end{array}\]

An overview of time series forecasting is illustrated in 5. Each independent neural network has the same architecture but a different target time series. For a neural network \(f_{\theta_{i}}\), the goal is to forecast corresponding time series \(X_{i}\) by minimizing the following loss function 
\[L_{M S E}=-\frac{1}{N-w} \sum_{t=w+1}^{T}\left(x_{i}^{t}-\hat{x}_{i}^{t}\right)^{2}\]

### Causal Graph Discovery
After training the networks, the learnable Causal Attention Matrix G can be used to interpret the causal relationships among time series. When \(\alpha_{i j}\) exceeds a certain threshold H, we can infer that time series \(X_{i}\) Granger causes \(X_{j}\) and add an edge from \(X_{i}\) to \(X_{j}\) in the causal graph \(\tilde{G}\), that is 
\[\tilde{G}_{i j}= \begin{cases}1, & if \alpha_{i j}>H \\ 0, & else \end{cases}\]

Based on the definition of a causal graph, cycles are not allowed in the graph. Therefore, we need to incorporate a pruning strategy to remove spurious edges. We calculate the similarity of each edge, which involves computing the Pearson correlation between two connected nodes. Subsequently, we eliminate the edge with the lowest similarity iteratively until \(\tilde{G}\) transforms into the final causal graph \(\hat{G}\)

## 4.3 Diagnosis Stage
In the diagnosis stage, we follow GrootRank (Wang et al. 2021) to apply PageRank with node weight personalization to calculate the root cause ranking. Wang et al. (2021) observes that dangling nodes are more likely to be the root cause. Hence, we customize the personalization vector as \(P_{d}\) and \(P_{n}\), where \(P_{d}\) is the personalization score for dangling nodes and \(P_{n}\) is for the remaining nodes. In the case of tied rankings, we calculate the access distance from the trigger point to resolve the tie. We calculate the access distance (AD) differently from GrootRank 
\[A D= \begin{cases}D, & distance from trigger point to the variable \\ 0, & if any "access" is not reachable \end{cases} (6)\]

In GrootRank, the authors set the distance of unreachable nodes as infinity and consider that shorter access distance will more likely be the root cause. However, this may contradict the observed phenomena which suggest that dangling nodes are more likely to be the root cause. Hence, we set the distance of the unreachable node as 0 and consider the bigger access distance will more likely be the root cause. Finally, RUN outputs the top k root causes based on the root cause ranking.

209

# 5 Experiments
## 5.1 Experiment Settings
### Dataset
As no publicly available real-world dataset for root cause analysis is accessible due to data confidentiality, we test on a synthetic dataset and a test bed utilizing an actual microservice-based application.
- **Synthetic data**: To generate synthetic data, we follow RCD Ikram et al. (2022) to randomly generate DAG and generate conditional probability tables (CPT) for the normal period dataset. Then, we inject failures by randomly choosing one node as the root cause and regenerating CPT for it. Hence, we can get the anomalous period dataset and combine them into one case. Finally, we also utilize an anomaly detection system to identify the trigger point. The data are generated with node counts of 10, 20, 30, 40, and 50, spanning over 2,000 timestamps.
- **Sock-shop (Daniel Holbach 2022)**: The framework of sock-shop encompasses a total of 13 microservices, each developed using distinct technologies. These microservices are deployed on individual virtual machines or containers. Communication among them occurs through HTTP-based API requests. Additionally, these microservices offer a substantial volume of statistical data in the form of various metrics such as CPU and memory utilization. Within the sock-shop dataset, ten distinct categories of root causes are present, each comprising five instances.

| Dataset | # of Time Series | # of Timestamps |
| --- | --- | --- |
| Synthetic data | 10 | 2000 |
| Synthetic data | 20 | 2000 |
| Synthetic data | 30 | 2000 |
| Synthetic data | 40 | 2000 |
| Synthetic data | 50 | 2000 |
| Sock-shop | 38 | 600 |

*Table 1: Statistics of the synthetic and sock-shop datasets.*

### Baselines
We compare our performance with the following baseline approaches:
- **ϵ-Diagnosis (Shan et al. 2019)**: ϵ -Diagnosis analyzes the time series of KPIs and calculates the similarity between them during both normal and abnormal periods, which serves as an indicator for anomalies. If the similarity of a particular KPI between normal and anomalous time periods falls below a certain confidence threshold, indicating significant changes in that KPI before and after the anomaly occurrence, it can be considered a candidate root cause.
- **AutoMAP (Ma et al. 2020)**: AutoMAP creates a weighted causal graph utilizing an adapted PC algorithm. In this graph, the weight of an edge between two microservices reflects the degree of dependence of a performance metric. The process concludes by navigating nodes through a random walk algorithm and identifying the root cause via the correlation metric from the weighted causal graph.
- **RCD (Ikram et al. 2022)**: RCD treats failures as interventions on the nodes representing root causes, and utilizes a localized hierarchical learning algorithm to identify these root causes of failure. It also employs a divide-and-conquer scheme to decrease the time required for inferring the root cause from the entire graph.
- **Ψ-PC**: Ψ-PC is a specific instance of RCD. Ψ -PC will acquire the entire causal graph, which might not be essential for root cause identification. Additionally, localizing learning would demand extra time.
- **CausalRCA (Xin, Chen, and Zhao 2023)**: CausalRCA uses a gradient-based causal structure learning method to generate weighted causal graphs and a root cause inference method to localize root cause metrics.

### Evaluation Metrics
We evaluate our solution by top-k hit ratio (HR@k) and mean reciprocal rank (MRR).
- **HR@k**: Represents the probability of getting the correct root cause from the top-k outputs.
- **MRR**: Sums up the reciprocal of the rank of the root cause. If the root cause is not included in the output, its rank can be deemed as infinity, resulting in a score of zero.

### Implementation Details
We implement our method on a machine with AMD EPYC 7302 16-Core CPU, NVIDIA RTX A5000 graphics cards. In the time series forecasting stage, the window size w is set to 32. We use the Adam (Kingma and Ba 2015) optimizer and set the learning rate as 0.001 and the batch size as 128. In the causal graph discovery stage, the threshold H is set to 0.5. The training epochs of the pre-training and fine-tuning stages are set to 50. In the diagnosis stage, we set the value of the personalization vector \(P_{d}\) as 1 and \(P_{n}\) as 0.5, similar to (Wang et al. 2021). The k in \(HR@k\) is set to 1, 3, and 5.

210

## 5.2 Overall Performance
### Sock-shop
Table 2 demonstrates the HR@k of root cause analysis methods between RUN and baselines, which demonstrates that our proposed model achieves at least a 63% improvement in CPU hog, and 80% improvement in Memory leak compared with the best-performing baseline. Considering baselines, ϵ-diagnosis outperforms other baselines because the root cause in the sock-shop data exhibits distinct behaviors during normal and anomaly periods. AutoMAP’s performance is suboptimal in some cases due to the fact that it constructs the causal graph utilizing PC-algorithm, which, however, overlooks the temporal dependency. Although we adhere to the settings used in RCD, Ψ-PC and RCD yield varying root causes in each run and perform worse on the sock-shop dataset. CausalRCA neglects temporal information within time series data, leading to suboptimal performance in sock-shop. The comparison of RUN and causal discovery-based approaches reveals the significance of temporal dependency. RUN leverages positive pairs which capture the contextual information, and applies neural Granger causal discovery to consider the temporal dimension. This underscores the importance of considering temporal dependency, particularly in time series data within microservice systems.

|  |  | **CPU hog** |  |  |  |  |  | **Memory leak** |  |  |  |  |  |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
|  |  | ϵ-Diag. | AMAP | Ψ-PC* | RCD* | CausalRCA | RUN | ϵ-Diag. | AMAP | Ψ-PC* | RCD* | CausalRCA | RUN |
| **HR@1** | Carts | 0.20 | 0.05 | 0.02 | 0.00 | 0.00 | 0.20 | 0.00 | 0.14 | 0.02 | 0.02 | 0.00 | 0.00 |
|  | Catalogue | 0.20 | 0.22 | 0.02 | 0.08 | 0.00 | 0.40 | 0.40 | 0.00 | 0.10 | 0.06 | 0.00 | 0.00 |
|  | Orders | 0.20 | 0.01 | 0.06 | 0.12 | 0.80 | 0.00 | 0.00 | 0.26 | 0.02 | 0.04 | 0.00 | 0.20 |
|  | Payment | 0.60 | 0.07 | 0.06 | 0.04 | 0.00 | 0.40 | 0.20 | 0.01 | 0.02 | 0.02 | 0.00 | 0.00 |
|  | User | 0.20 | 0.29 | 0.06 | 0.12 | 0.20 | 0.20 | 0.40 | 0.08 | 0.20 | 0.14 | 0.00 | 0.40 |
|  | Avg. | 0.28 | 0.13 | 0.04 | 0.07 | 0.04 | 0.40 | 0.20 | 0.10 | 0.07 | 0.06 | 0.00 | 0.12 |
| **HR@3** | Carts | 0.40 | 0.23 | 0.04 | 0.04 | 0.00 | 0.40 | 0.00 | 0.20 | 0.02 | 0.06 | 0.00 | 0.20 |
|  | Catalogue | 0.20 | 0.22 | 0.04 | 0.12 | 0.00 | 0.60 | 0.40 | 0.00 | 0.06 | 0.12 | 0.00 | 0.40 |
|  | Orders | 0.20 | 0.36 | 0.06 | 0.30 | 0.00 | 0.80 | 0.00 | 0.37 | 0.06 | 0.14 | 0.00 | 0.20 |
|  | Payment | 0.60 | 0.07 | 0.06 | 0.12 | 0.00 | 0.40 | 0.20 | 0.05 | 0.02 | 0.16 | 0.00 | 0.40 |
|  | User | 0.20 | 0.53 | 0.04 | 0.12 | 0.40 | 0.20 | 0.40 | 0.27 | 0.16 | 0.28 | 0.20 | 0.40 |
|  | Avg. | 0.32 | 0.28 | 0.05 | 0.16 | 0.08 | 0.48 | 0.20 | 0.14 | 0.06 | 0.15 | 0.04 | 0.32 |
| **HR@5** | Carts | 0.40 | 0.24 | 0.08 | 0.22 | 0.20 | 0.40 | 0.00 | 0.25 | 0.02 | 0.04 | 0.20 | 0.20 |
|  | Catalogue | 0.20 | 0.23 | 0.06 | 0.08 | 0.40 | 0.80 | 0.40 | 0.00 | 0.08 | 0.12 | 0.00 | 0.60 |
|  | Orders | 0.20 | 0.51 | 0.06 | 0.36 | 0.00 | 0.80 | 0.00 | 0.49 | 0.08 | 0.08 | 0.00 | 0.20 |
|  | Payment | 0.60 | 0.07 | 0.06 | 0.06 | 0.00 | 0.40 | 0.20 | 0.11 | 0.04 | 0.10 | 0.20 | 0.40 |
|  | User | 0.20 | 0.55 | 0.06 | 0.34 | 0.40 | 0.20 | 0.40 | 0.30 | 0.20 | 0.28 | 0.20 | 0.40 |
|  | Avg. | 0.32 | 0.32 | 0.06 | 0.21 | 0.20 | 0.52 | 0.20 | 0.18 | 0.08 | 0.12 | 0.12 | 0.36 |

*Table 2: HR@k on sock-shop data. Bold indicates the best performance and underline represents the second best performance. We note that \(\Psi-PC^{*}\) and \(RCD*\) indicate different results compared with the original paper, where we directly reran the experiments from the official codes.*

As Ψ-PC and RCD cannot output the rank of the root cause, they are omitted for comparing performance in terms of MRR. Table 3 illustrates the MRR of root cause analysis methods between RUN and ϵ -diagnosis. The table clearly illustrates that even though our performance in HR@1 for Memory leaks is the second best, it is still noticeable that the root cause maintains a relatively high ranking. Furthermore, we observe that RUN outperforms ϵ -diagnosis significantly, underscoring the impressive performance of RUN in identifying CPU hog incidents.

|  |  | **CPU hog** |  | **Memory leak** |  |
| --- | --- | --- | --- | --- | --- |
|  |  | ϵ-Diag. | RUN | ϵ-Diag. | RUN |
| **MRR** | Carts | 0.273 | 0.299 | 0.036 | 0.158 |
|  | Catalogue | 0.203 | 0.537 | 0.412 | 0.207 |
|  | Orders | 0.212 | 0.825 | 0.017 | 0.267 |
|  | Payment | 0.613 | 0.494 | 0.437 | 0.164 |
|  | User | 0.221 | 0.264 | 0.231 | 0.443 |
|  | Avg. | 0.304 | 0.484 | 0.227 | 0.248 |

*Table 3: MRR on sock-shop data.*

### Synthetic Data
Figure 6 shows the HR@k of root cause analysis methods between RUN and baselines. However, ϵ-diagnosis falls short due to the fact that synthetic data lack the distinctive behaviors during both normal and anomaly periods that are characteristic of microservice-based data when anomalies occur. Since the synthetic dataset is generated using the function of generateCPT in PyAgrum, it might not fully exhibit the characteristics of time series data. Both Ψ-PC and RCD, on the other hand, learn causal graphs using the PC-algorithm from these synthetic datasets. As a result, they exhibit better performance on synthetic data when compared to the sock-shop data. However, our model is specifically designed for performing root cause analysis within microservice systems consisting of abundant time series data, making it less suitable for application to the synthetic dataset. Nonetheless, our approach still demonstrates competitive performance with both RCD and Ψ -PC.

*Figure 6: HR@k on a synthetic dataset. (a) HR@1: ●ϵ-Diag, ▲Ψ-PC, ■RCD, ●RUN (Ours); x-axis: # of time series (10,20,30,40,50); y-axis: 0.0,0.2,0.4,0.6,0.8. (b) HR@3: ●ϵ-Diag, ▲Ψ-PC, ■RCD, ●RUN (Ours); x-axis: # of time series (10,20,30,40,50); y-axis: 0.0,0.2,0.4,0.6,0.8. (c) HR@5: ●ϵ-Diag, ▲Ψ-PC, ■RCD, ●RUN (Ours); x-axis: # of time series (10,20,30,40,50); y-axis: 0.00,0.25,0.50,0.75,1.00)*

## 5.3 Ablation Study
To dissect the contributions arising from different designs of RUN, we conducted an ablation study by omitting the pre-training stage and incorporating the consideration of negative pairs in contrastive learning on sock-shop data for its microservice-based architecture. The results are presented in Figure 7. As expected, removing the pre-training stage significantly results in a notable reduction in the performance of RUN. This indicates that when performing root cause analysis via neural Granger causal discovery, incorporating contextual information can effectively elevate performance. Nevertheless, excluding the incorporation of negative pairs in contrastive learning does not lead to a substantial decrease in performance. We theorize that this finding can be ascribed to the limited temporal extent of the sock-shop data, potentially constraining the capacity to identify the multi-periodicity within the temporal domain.

*Figure 7: Ablation study removing the pre-training stage and incorporating the negative pairs in contrastive learning. (x-axis: root causes (CPU hog, Memory leak); y-axis: 0.0,0.1,0.2,0.3,0.4,0.5; ■w/o pretraining, ■w/ negative pair, ■Full RUN)*

211

## 5.4 Case Study: Neural Granger Causal Discovery
In order to investigate the efficacy of neural Granger causal discovery, we sample a causal graph in which each node has a pathway to the root cause. In Figure 8, the yellow node represents the trigger point and the red node represents the root cause. Figure 8 represents causal relationships that are associated with temporal order based on Granger causality. To identify the root cause, each edge is reversed from the original causal graph for PageRank analysis. According to the observation from Wang et al. (2021), the root cause is a dangling node and impacts the trigger point. Our approach validates the observation and successfully identifies the root cause from the causal graph. It also illustrates the neural Granger causal discovery-based approach in explaining how to identify the root cause.

*Figure 8: Construct the causal graph from the multivariate time series. (Nodes: carts-db_mem, queue-master_mem, order-db_mem, payment-cpu, carts-cpu, catalogue_mem)*

# 6 Conclusion
In this paper, we propose RUN for identifying the root causes in microservices. Existing works apply PC-algorithm on time series data which leads to overlooking the temporal dimension of data. Distinct from these works, our proposed method is able to capture the temporal dependency. Based on neural Granger causal discovery architecture, our model learns the graph structure using a time series forecasting model. However, previous works on neural Granger causal discovery did not leverage the inherent contextual information in time series data. Hence, contrastive learning without negative pairs is proposed to leverage the context of time series to enhance representations of time series. The quantitative analysis carried out on both synthetic and sock-shop datasets showcases the effectiveness of our proposed approach compared to state-of-the-art baselines. For our future work, we intend to enhance the scalability of our model to accommodate datasets of varying sizes. This improvement is crucial as it will allow us to not only build upon the experiments conducted on the sock-shop dataset but also extend our research to larger-scale and more representative datasets. These larger datasets will provide a more comprehensive understanding of our model’s performance in real-world scenarios, further enriching the depth and applicability of our findings.

212

# References
Chen, B.; Yu, L.; Luo, W.; Wu, C.; Li, M.; Tan, H.; Huang, J.; and Wan, Z. 2022. Hybrid tree model for root cause analysis of wireless network fault localization. Web Intell., 20(3): 213–223.  
Chen, X.; and He, K. 2021. Exploring Simple Siamese Representation Learning. In CVPR, 15750–15758. Computer Vision Foundation / IEEE.  
Cheng, Y.; Yang, R.; Xiao, T.; Li, Z.; Suo, J.; He, K.; and Dai, Q. 2023. CUTS: Neural Causal Discovery from Irregular Time-Series Data. In ICLR. OpenReview.net.  
Daniel Holbach. 2022. Sock-shop, a microservice demo application. GitHub repository.  
Fan, C.; Wang, Y.; Zhang, Y.; and Ouyang, W. 2023. Interpretable Multi-Scale Neural Network for Granger Causality Discovery. In ICASSP 2023-2023 IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP), 1–5. IEEE.  
Gao, T.; Yao, X.; and Chen, D. 2021. SimCSE: Simple Contrastive Learning of Sentence Embeddings. In EMNLP (1), 6894–6910. Association for Computational Linguistics.  
Granger, C. W. 1969. Investigating causal relations by econometric models and cross-spectral methods. Econometrica: journal of the Econometric Society, 424–438.  
Grill, J.; Strub, F.; Altch´e, F.; Tallec, C.; Richemond, P. H.; Buchatskaya, E.; Doersch, C.; Pires, B. ´A.; Guo, Z.; Azar, M. G.; Piot, B.; Kavukcuoglu, K.; Munos, R.; and Valko, M. 2020. Bootstrap Your Own Latent - A New Approach to Self-Supervised Learning. In NeurIPS.  
Ikram, A.; Chakraborty, S.; Mitra, S.; Saini, S. K.; Bagchi, S.; and Kocaoglu, M. 2022. Root Cause Analysis of Failures in Microservices through Causal Discovery. In NeurIPS.  
Kingma, D. P.; and Ba, J. 2015. Adam: A Method for Stochastic Optimization. In ICLR (Poster).  
Liu, D.; He, C.; Peng, X.; Lin, F.; Zhang, C.; Gong, S.; Li, Z.; Ou, J.; and Wu, Z. 2021. MicroHECL: High-Efficient Root Cause Localization in Large-Scale Microservice Systems. In ICSE (SEIP), 338–347. IEEE.  
Ma, M.; Xu, J.; Wang, Y.; Chen, P.; Zhang, Z.; and Wang, P. 2020. AutoMAP: Diagnose Your Microservice-based Web Applications Automatically. In WWW, 246–258. ACM / IW3C2.  
Nauta, M.; Bucur, D.; and Seifert, C. 2019. Causal Discovery with Attention-Based Convolutional Neural Networks. Mach. Learn. Knowl. Extr., 1(1): 312–340.  
Oliveira, E. E.; Migu´eis, V. L.; and de Moura Borges, J. L. C. 2023. Automatic root cause analysis in manufacturing: an overview & conceptualization. J. Intell. Manuf., 34(5): 2061–2078.  
Shan, H.; Chen, Y.; Liu, H.; Zhang, Y.; Xiao, X.; He, X.; Li, M.; and Ding, W. 2019. ϵ-Diagnosis: Unsupervised and Real-time Diagnosis of Small-window Long-tail Latency in Large-scale Microservice Platforms. In WWW, 3215–3222. ACM.  
Soldani, J.; Forti, S.; and Brogi, A. 2022. Failure Root Cause Analysis for Microservices, Explained. In DAIS, volume 13272 of Lecture Notes in Computer Science, 74–91. Springer.  
Tank, A.; Covert, I.; Foti, N. J.; Shojaie, A.; and Fox, E. B. 2022. Neural Granger Causality. IEEE Trans. Pattern Anal. Mach. Intell., 44(8): 4267–4279.  
Wang, D.; Chen, Z.; Ni, J.; Tong, L.; Wang, Z.; Fu, Y.; and Chen, H. 2023. Hierarchical Graph Neural Networks for Causal Discovery and Root Cause Localization. CoRR, abs/2302.01987.  
Wang, H.; Wu, Z.; Jiang, H.; Huang, Y.; Wang, J.; K¨opr¨u, S.; and Xie, T. 2021. Groot: An Event-graph-based Approach for Root Cause Analysis in Industrial Settings. In ASE, 419– 429. IEEE.  
Xin, R.; Chen, P.; and Zhao, Z. 2023. CausalRCA: Causal inference based precise fine-grained root cause localization for microservice applications. J. Syst. Softw., 203: 111724.  
Yue, Z.; Wang, Y.; Duan, J.; Yang, T.; Huang, C.; Tong, Y.; and Xu, B. 2022. TS2Vec: Towards Universal Representation of Time Series. In AAAI, 8980–8987. AAAI Press.  
Zeng, A.; Chen, M.; Zhang, L.; and Xu, Q. 2023. Are Transformers Effective for Time Series Forecasting? In AAAI, 11121–11128. AAAI Press.  
Zhang, C.; Peng, X.; Sha, C.; Zhang, K.; Fu, Z.; Wu, X.; Lin, Q.; and Zhang, D. 2022. DeepTraLog: TraceLog Combined Microservice Anomaly Detection through Graph-based Deep Learning. In ICSE, 623–634. ACM.  

213