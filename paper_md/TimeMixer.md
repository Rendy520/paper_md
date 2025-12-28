# TIMEMIXER: DECOMPOSABLE MULTISCALE MIXING FOR TIME SERIES FORECASTING
Shiyu Wang¹∗, Haixu Wu²∗, Xiaoming Shi¹, Tengge Hu², Huakun Luo², Lintao Ma¹, James Y. Zhang¹, Jun Zhou¹  
Published as a conference paper at ICLR 2024

## ABSTRACT
Time series forecasting is widely used in extensive applications, such as traffic planning and weather forecasting. However, real-world time series usually present intricate temporal variations, making forecasting extremely challenging. Going beyond the mainstream paradigms of plain decomposition and multiperiodicity analysis, we analyze temporal variations in a novel view of multiscale-mixing, which is based on an intuitive but important observation that time series present distinct patterns in different sampling scales. The microscopic and the macroscopic information are reflected in fine and coarse scales respectively, and thereby complex variations can be inherently disentangled. Based on this observation, we propose TimeMixer as a fully MLP-based architecture with Past-Decomposable-Mixing (PDM) and Future-Multipredictor-Mixing (FMM) blocks to take full advantage of disentangled multiscale series in both past extraction and future prediction phases. Concretely, PDM applies the decomposition to multiscale series and further mixes the decomposed seasonal and trend components in fine-to-coarse and coarse-to-fine directions separately, which successively aggregates the microscopic seasonal and macroscopic trend information. FMM further ensembles multiple predictors to utilize complementary forecasting capabilities in multiscale observations. Consequently, TimeMixer is able to achieve consistent state-of-the-art performances in both long-term and short-term forecasting tasks with favorable run-time efficiency.

## 1 INTRODUCTION
Time series forecasting has been studied with immense interest in extensive applications, such as economics (Granger & Newbold, 2014), energy (Martín et al., 2010; Qian et al., 2019), traffic planning (Chen et al., 2001; Yin et al., 2021) and weather prediction (Wu et al., 2023b), which is to predict future temporal variations based on past observations of time series (Wu et al., 2023a). However, due to the complex and non-stationary nature of the real world or systems, the observed series usually present intricate temporal patterns, where the multitudinous variations, such as increasing, decreasing, and fluctuating, are deeply mixed, bringing severe challenges to the forecasting task.

Recently, deep models have achieved promising progress in time series forecasting. The representative models capture temporal variations with well-designed architectures, which span a wide range of foundation backbones, including CNN (Wang et al., 2023; Wu et al., 2023a; Hewage et al., 2020), RNN (Lai et al., 2018; Qin et al., 2017; Salinas et al., 2020), Transformer (Vaswani et al., 2017; Zhou et al., 2021; Wu et al., 2021; Zhou et al., 2022b; Nie et al., 2023) and MLP (Zeng et al., 2023; Zhang et al., 2022; Oreshkin et al., 2019; Challu et al., 2023). In the development of elaborative model architectures, to tackle intricate temporal patterns, some special designs are also involved in these deep models. The widely-acknowledged paradigms primarily include series decomposition and multiperiodicity analysis. As a classical time series analysis technology, decomposition is introduced to deep models as a basic module by (Wu et al., 2021), which decomposes the complex temporal patterns into more predictable components, such as seasonal and trend, and thereby benefiting the forecasting process (Zeng et al., 2023; Zhou et al., 2022b; Wang et al., 2023). Furthermore, multiperiodicity analysis is also involved in time series forecasting (Wu et al., 2023a; Zhou et al., 2022a) to disentangle mixed temporal variations into multiple components with different period lengths. Empowered with these designs, deep models are able to highlight inherent properties of time series from tanglesome variations and further boost the forecasting performance.

Going beyond the above mentioned designs, we further observe that time series present distinct temporal variations in different sampling scales, e.g., the hourly recorded traffic flow presents traffic changes at different times of the day, while for the daily sampled series, these fine-grained variations disappear but fluctuations associated with holidays emerge. On the other hand, the trend of macroeconomics dominates the yearly averaged patterns. These observations naturally call for a multiscale analysis paradigm to disentangle complex temporal variations, where fine and coarse scales can reflect the micro- and the macro-scopic information respectively. Especially for the time series forecasting task, it is also notable that the future variation is jointly determined by the variations in multiple scales. Therefore, in this paper, we attempt to design the forecasting model from a novel view of multiscale-mixing, which is able to take advantage of both disentangled variations and complementary forecasting capabilities from multiscale series simultaneously.

Technically, we propose TimeMixer with a multiscale mixing architecture that is able to extract essential information from past variations by Past-Decomposable-Mixing (PDM) blocks and then predicts the future series by the Future-Multipredictor-Mixing (FMM) block. Concretely, TimeMixer first generates multiscale observations through average downsampling. Next, PDM adopts a decomposable design to better cope with distinct properties of seasonal and trend variations, by mixing decomposed multiscale seasonal and trend components in fine-to-coarse and coarse-to-fine directions separately. With our novel design, PDM is able to successfully aggregate the detailed seasonal information starting from the finest series and dive into macroscopic trend components along with the knowledge from coarser scales. In the forecasting phase, FMM ensembles multiple predictors to utilize complementary forecasting capabilities from multiscale observations. With our meticulous architecture, TimeMixer achieves the consistent state-of-the-art performances in both long-term and short-term forecasting tasks with superior efficiency across all of our experiments, covering extensive well-established benchmarks. Our contributions are summarized as follows:
- Going beyond previous methods, we tackle intricate temporal variations in series forecasting from a novel view of multiscale mixing, taking advantage of disentangled variations and complementary forecasting capabilities from multiscale series simultaneously.
- We propose TimeMixer as a simple but effective forecasting model, which enables the combination of the multiscale information in both history extraction and future prediction phases, empowered by our tailored decomposable and multiple-predictor mixing technique.
- TimeMixer achieves consistent state-of-the-art in performances in both long-term and short-term forecasting tasks with superior efficiency on a wide range of benchmarks.

## 2 RELATED WORK
### 2.1 TEMPORAL MODELING IN DEEP TIME SERIES FORECASTING
As the key problem in time series analysis (Wu et al., 2023a), temporal modeling has been widely explored. According to foundation backbones, deep models can be roughly categorized into the following four paradigms: RNN-, CNN-, Transformer- and MLP-based methods. Typically, CNN-based models employ the convolution kernels along the time dimension to capture temporal patterns (Wang et al., 2023; Hewage et al., 2020). And RNN-based methods adopt the recurrent structure to model the temporal state transition (Lai et al., 2018; Zhao et al., 2017). However, both RNN- and CNN-based methods suffer from the limited receptive field, limiting the long-term forecasting capability. Recently, benefiting from the global modeling capacity, Transformer-based models have been widely-acknowledged in long-term series forecasting (Zhou et al., 2021; Wu et al., 2021; Liu et al., 2022b; Kitaev et al., 2020; Nie et al., 2023), which can capture the long-term temporal dependencies adaptively with attention mechanism. Furthermore, multiple layer projection (MLP) is also introduced to time series forecasting (Oreshkin et al., 2019; Challu et al., 2023; Zeng et al., 2023), which achieves favourable performance in both forecasting performance and efficiency.

Additionally, several specific designs are proposed to better capture intricate temporal patterns, including series decomposition and multi-periodicity analysis. Firstly, for the series decomposition, Autoformer (Wu et al., 2021) presents the series decomposition block based on moving average to decompose complex temporal variations into seasonal and trend components. Afterwards, FEDformer (Zhou et al., 2022b) enhances the series decomposition block with multiple kernels moving average. DLinear (Zeng et al., 2023) utilizes the series decomposition as the pre-processing before linear regression. MICN (Wang et al., 2023) also decomposes input series into seasonal and trend terms, and then integrates the global and local context for forecasting. As for the multi-periodicity analysis, N-BEATS (Oreshkin et al., 2019) fits the time series with multiple trigonometric basis functions. FiLM (Zhou et al., 2022a) projects time series into Legendre Polynomials space, where different basis functions correspond to different period components in the original series. Recently, TimesNet (Wu et al., 2023a) adopts Fourier Transform to map time series into multiple components with different period lengths and presents a modular architecture to process decomposed components.

Unlike the designs mentioned above, this paper explores the multiscale mixing architecture in time series forecasting. Although there exist some models with temporal multiscale designs, such as Pyraformer (Liu et al., 2021) with pyramidal attention and SCINet (Liu et al., 2022a) with a bifurcate downsampling tree, their future predictions do not make use of the information at different scales extracted from the past observations simultaneously. In TimeMixer, we present a new multiscale mixing architecture with Past-Decomposable-Mixing to utilize the disentangled series for multiscale representation learning and Future-Multipredictor-Mixing to ensemble the complementary forecasting skills of multiscale series for better prediction.

### 2.2 MIXING NETWORKS
Mixing is an effective way of information integration and has been applied to computer vision and natural language processing. For instance, MLP-Mixer (Tolstikhin et al., 2021) designs a two-stage mixing structure for image recognition, which mixes the channel information and patch information successively with linear layers. FNet (Lee-Thorp et al., 2022) replaces attention layers in Transformer with simple Fourier Transform, achieving the efficient token mixing of a sentence. In this paper, we further explore the mixing structure in time series forecasting. Unlike previous designs, TimeMixer presents a decomposable multi-scale mixing architecture and distinguishes the mixing methods in both past information extraction and future prediction phases.

## 3 TIMEMIXER
Given a series \(x\) with one or multiple observed variates, the main objective of time series forecasting is to utilize past observations (length- \(P\)) to obtain the most probable future prediction (length- \(F\)). As mentioned above, the key challenge of accurate forecasting is to tackle intricate temporal variations. In this paper, we propose TimeMixer of multiscale-mixing, benefiting from disentangled variations and complementary forecasting capabilities from multiscale series. Technically, TimeMixer consists of a multiscale mixing architecture with Past-Decomposable-Mixing and Future-Multipredictor-Mixing for past information extraction and future prediction respectively.

### 3.1 MULTISCALE MIXING ARCHITECTURE
Time series of different scales naturally exhibit distinct properties, where fine scales mainly depict detailed patterns and coarse scales highlight macroscopic variations (Mozer, 1991). This multiscale view can inherently disentangle intricate variations in multiple components, thereby benefiting temporal variation modeling. It is also notable that, especially for the forecasting task, multiscale time series present different forecasting capabilities, due to their distinct dominating temporal patterns (Ferreira et al., 2006). Therefore, we present TimeMixer in a multiscale mixing architecture to utilize multiscale series with distinguishing designs for past extraction and future prediction phases.

As shown in Figure 1, to disentangle complex variations, we first downsample the past observations \(x \in \mathbb{R}^{P ×C}\) into \(M\) scales by average pooling and finally obtain a set of multiscale time series, where \(x_{m} \in \mathbb{R}^{\left\lfloor\frac{P}{2^{m}}\right\rfloor ×C}\), \(m \in\{0, \cdots, M\}\), \(C\) denotes the variate number. The lowest level series \(x_{0}=x\) is the input series, which contains the finest temporal variations, while the highest-level series is for the macroscopic variations. Then we project these multiscale series into deep features \(x^{0}\) by the embedding layer, which can be formalized as \(x^{0}=Embed(X)\). With the above designs, we obtain the multiscale representations of input series.

Next, we utilize stacked Past-Decomposable-Mixing (PDM) blocks to mix past information across different scales. For the \(l\)-th layer, the input is \(x^{l-1}\) and the process of PDM can be formalized as: 
\[x^{l}=PDM\left(X^{l-1}\right), l \in\{0, \cdots, L\}, \quad(1)\]
where \(L\) is the total layer and \(x^{l}=\{x_{0}^{l}, \cdots, x_{M}^{l}\}\), \(x_{m}^{l} \in \mathbb{R}^{\left\lfloor\frac{P}{2^{m}}\right\rfloor ×d_{model }}\) denotes the mixed past representations with \(d_{model }\) channels. More details of PDM are described in the next section.

As for the future prediction phase, we adopt the Future-Multipredictor-Mixing (FMM) block to ensemble extracted multiscale past information \(x^{L}\) and generate future predictions, which is: 
\[
\hat{x}=FMM\left(\mathcal{X}^{L}\right), \quad(2)
\]
where \(\widehat{x} \in \mathbb{R}^{F ×C}\) represents the final prediction. With the above designs, TimeMixer can successfully capture essential past information from disentangled multiscale observations and predict the future with benefits from multiscale past information.

### 3.2 PAST DECOMPOSABLE MIXING
We observe that for past observations, due to the complex nature of real-world series, even the coarsest scale series present mixed variations. As shown in Figure 1, the series in the top layer still present clear seasonality and trend simultaneously. It is notable that the seasonal and trend components hold distinct properties in time series analysis (Cleveland et al., 1990), which corresponds to short-term and long-term variations or stationary and non-stationary dynamics respectively. Therefore, instead of directly mixing multiscale series as a whole, we propose the Past-Decomposable-Mixing (PDM) block to mix the decomposed seasonal and trend components in multiple scales separately.

Concretely, for the \(l\)-th PDM block, we first decompose the multiscale time series \(x_{i}\) into seasonal parts \(s^{l}=\{s_{0}^{l}, \cdots, s_{M}^{l}\}\) and trend parts \(\mathscr{T}^{l}=\{t_{0}^{l}, \cdots, t_{M}^{l}\}\) by series decomposition block from Autoformer (Wu et al., 2021). As the above analyzed, taking the distinct properties of seasonal-trend parts into account, we apply the mixing operation to seasonal and trend terms separately to interact information from multiple scales. Overall, the \(l\)-th PDM block can be formalized as: 
\[
s_{m}^{l}, t_{m}^{l} = \text{SeriesDecomp}(x_{m}^{l-1}), m \in\{0, \cdots, M\},
\]
\[
x^{l}=x^{l-1}+ \text{FeedForward} \left(S\text{-Mix}\left(\{s_{m}^{l}\}_{m=0}^{M}\right)+T\text{-Mix}\left(\{t_{m}^{l}\}_{m=0}^{M}\right)\right),
\]
where \(\text{FeedForward}(\cdot)\) contains two linear layers with intermediate GELU activation function for information interaction among channels, \(S\text{-Mix}(\cdot)\), \(T\text{-Mix}(\cdot)\) denote seasonal and trend mixing.

#### Seasonal Mixing
In seasonality analysis (Box & Jenkins, 1970), larger periods can be seen as the aggregation of smaller periods, such as the weekly period of traffic flow formed by seven daily changes, addressing the importance of detailed information in predicting future seasonal variations. Therefore, in seasonal mixing, we adopt the bottom-up approach to incorporate information from the lower-level fine-scale time series upwards, which can supplement detailed information to the seasonality modeling of coarser scales. Technically, for the set of multiscale seasonal parts \(s^{l}=\{s_{0}^{l}, \cdots, s_{M}^{l}\}\), we use the Bottom-Up-Mixing layer for the \(m\)-th scale in a residual way to achieve bottom-up seasonal information interaction, which can be formalized as: 
\[
\text{for } m: 1 \to M \text{ do: } s_{m}^{l}=s_{m}^{l}+ \text{Bottom-Up-Mixing} \left(s_{m-1}^{l}\right).
\]
where Bottom-Up-Mixing(·) is instantiated as two linear layers with an intermediate GELU activation function along the temporal dimension, whose input dimension is \(\left\lfloor\frac{P}{2^{m-1}}\right\rfloor\) and output dimension is \(\left\lfloor\frac{P}{2^{m}}\right\rfloor\). See Figure 2 for an intuitive understanding.

#### Trend Mixing
Contrary to seasonal parts, for trend items, the detailed variations can introduce noise in capturing macroscopic trend. Note that the upper coarse scale time series can easily provide clear macro information than the lower level. Therefore, we adopt a top-down mixing method to utilize the macro knowledge from coarser scales to guide the trend modeling of finer scales. Technically, for multiscale trend components \(\mathscr{T}^{l}=\{t_{0}^{l}, \cdots, t_{M}^{l}\}\), we adopt the Top-Down-Mixing layer for the \(m\)-th scale in a residual way to achieve top-down trend information interaction: 
\[
\text{for } m:(M-1) \to 0 \text{ do: } t_{m}^{l}=t_{m}^{l}+ \text{Top-Down-Mixing} \left(t_{m+1}^{l}\right), \quad(5)
\]
where Top-Down-Mixing(·) is two linear layers with an intermediate GELU activation function, whose input dimension is \(\left\lfloor\frac{P}{2^{m+1}}\right\rfloor\) and output dimension is \(\left\lfloor\frac{P}{2^{m}}\right\rfloor\) as shown in Figure 2.

Empowered by seasonal and trend mixing, PDM progressively aggregates the detailed seasonal information from fine to coarse and dive into the macroscopic trend information with prior knowledge from coarser scales, eventually achieving the multiscale mixing in past information extraction.

### 3.3 FUTURE MULTIPREDICTOR MIXING
After \(L\) PDM blocks, we obtain the multiscale past information as \(x^{L}=\{x_{0}^{L}, \cdots, x_{M}^{L}\}\), \(x_{m}^{L} \in \mathbb{R}^{\left\lfloor\frac{P}{2^{m}}\right\rfloor ×d_{model }}\). Since the series in different scales presents different dominating variations, their predictions also present different capabilities. To fully utilize the multiscale information, we propose to aggregate predictions from multiscale series and present Future-Multipredictor-Mixing block as: 
\[
\hat{x}_{m}=\text{Predictor}_{m}\left(x_{m}^{L}\right), m \in\{0, \cdots, M\}, \hat{x}=\sum_{m=0}^{M} \hat{x}_{m},
\]
where \(\widehat{x}_{m} \in \mathbb{R}^{F ×C}\) represents the future prediction from the \(m\)-th scale series and the final output is \(\widehat{x} \in \mathbb{R}^{F ×C}\). \(\text{Predictor }_{m}(\cdot)\) denotes the predictor of the \(m\)-th scale series, which firstly adopts one single linear layer to directly regress length-\(F\) future from length- \(\left\lfloor\frac{P}{2^{m}}\right\rfloor\) extracted past information (Figure 2) and then projects deep representations into \(C\) variates. Note that FMM is an ensemble of multiple predictors, where different predictors are based on past information from different scales, enabling FMM to integrate complementary forecasting capabilities of mixed multiscale series.

## 4 EXPERIMENTS
We conduct extensive experiments to evaluate the performance and efficiency of TimeMixer, covering long-term and short-term forecasting, including 18 real-world benchmarks and 15 baselines. The detailed model and experiment configurations are summarized in Appendix A.

### Benchmarks
For long-term forecasting, we experiment on 8 well-established benchmarks: ETT datasets (including 4 subsets: ETTh1, ETTh2, ETTm1, ETTm2), Weather, Solar-Energy, Electricity, and Traffic following (Zhou et al., 2021; Wu et al., 2021; Liu et al., 2022a). For short-term forecasting, we adopt the PeMS (Chen et al., 2001) which contains four public traffic network datasets (PEMS03, PEMS04, PEMS07, PEMS08), and M4 dataset which involves 100,000 different time series collected in different frequencies. Furthermore, we measure the forecastability (Goerg, 2013) of all datasets. It is observed that ETT, M4, and Solar-Energy exhibit relatively low forecastability, indicating the challenges in these benchmarks. More information is summarized in Table 1.

**Table 1: Summary of benchmarks. Forecastability is one minus the entropy of Fourier domain.**

| Tasks | Dataset | Variate | Predict Length | Frequency | Forecastability | Information |
| --- | --- | --- | --- | --- | --- | --- |
| Long-term forecasting | ETT (4 subsets) | 7 | 96 ∼ 720 | 15 mins | 0.46 | Temperature |
| | Weather | 21 | 96 ∼ 720 | 10 mins | 0.75 | Weather |
| | Solar-Energy | 137 | 96 ∼ 720 | 10min | 0.33 | Electricity |
| | Electricity | 321 | 96 ∼ 720 | Hourly | 0.77 | Electricity |
| | Traffic | 862 | 96 ∼ 720 | Hourly | 0.68 | Transportation |
| Short-term forecasting | PEMS (4 subsets) | 170 ∼ 883 | 12 | 5min | 0.55 | Traffic network |
| | M4 (6 subsets) | 1 | 6 ∼ 48 | Hourly ∼ Yearly | 0.47 | Database |

### Baselines
We compare TimeMixer with 15 baselines, which comprise the state-of-the-art long-term forecasting model PatchTST (2023) and advanced short-term forecasting models TimesNet (2023a) and SCINet (2022a), as well as other competitive models including Crossformer (2023), MICN (2023), FiLM (2022a), DLinear (2023), LightTS (2022) ,FEDformer (2022b), Stationary (2022b), Pyraformer (2021), Autoformer (2021), Informer (2021), N-HiTS (2023) and N-BEATS (2019).

### Unified experiment settings
Note that experimental results reported by the above mentioned baselines cannot be compared directly due to different choices of input length and hyper-parameter searching strategy. For fairness, we make a great effort to provide two types of experiments. In the main text, we align the input length of all baselines and report results averaged from three repeats (see Appendix C for error bars). In Appendix, to compare the upper bound of models, we also conduct a comprehensive hyperparameter searching and report the best results in Table 14 of Appendix.

**Table 2: Long-term forecasting results. All the results are averaged from 4 different prediction lengths, that is {96, 192, 336, 720}. A lower MSE or MAE indicates a better prediction. We fix the input length as 96 for all experiments. See Table 13 in Appendix for the full results.**

| Models | Metric | TimeMixer (Ours) | PatchTST (2023) | TimesNet (2023a) | Crossformer (2023) | MICN (2023) | FiLM (2022a) | DLinear (2023) | FEDformer (2022b) | Stationary (2022b) | Autoformer (2021) | Informer (2021) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| | MSE | 0.240 | 0.265 | 0.251 | 0.264 | 0.268 | 0.271 | 0.265 | 0.309 | 0.288 | 0.338 | 0.634 |
| Weather | MAE | 0.271 | 0.285 | 0.294 | 0.320 | 0.321 | 0.291 | 0.315 | 0.360 | 0.314 | 0.382 | 0.548 |
| | MSE | 0.216 | 0.287 | 0.403 | 0.406 | 0.283 | - | 0.358 | 0.371 | 0.328 | 0.350 | 0.586 |
| Solar-Energy | MAE | 0.280 | 0.333 | 0.374 | 0.442 | - | - | 0.380 | 0.330 | 0.383 | 0.390 | 0.557 |
| | MSE | 0.182 | 0.216 | 0.193 | 0.244 | 0.196 | 0.223 | 0.225 | 0.214 | 0.193 | 0.227 | 0.311 |
| Electricity | MAE | 0.272 | 0.318 | 0.304 | 0.334 | 0.309 | 0.302 | 0.319 | 0.327 | 0.296 | 0.338 | 0.397 |
| | MSE | 0.484 | 0.529 | 0.620 | 0.667 | 0.593 | 0.637 | 0.625 | 0.610 | 0.624 | 0.628 | 0.764 |
| Traffic | MAE | 0.297 | 0.341 | 0.336 | 0.426 | 0.356 | 0.384 | 0.383 | 0.376 | 0.340 | 0.379 | 0.416 |
| | MSE | 0.447 | 0.516 | 0.495 | 0.529 | 0.475 | 0.516 | 0.461 | 0.498 | 0.570 | 0.496 | 1.040 |
| ETTh1 | MAE | 0.440 | 0.484 | 0.450 | 0.522 | 0.480 | 0.483 | 0.457 | 0.484 | 0.537 | 0.487 | 0.795 |
| | MSE | 0.364 | 0.391 | 0.414 | 0.942 | 0.574 | 0.402 | 0.563 | 0.437 | 0.526 | 0.450 | 4.431 |
| ETTh2 | MAE | 0.395 | 0.411 | 0.427 | 0.684 | 0.531 | 0.420 | 0.519 | 0.449 | 0.516 | 0.459 | 1.729 |
| | MSE | 0.381 | 0.406 | 0.400 | 0.513 | 0.423 | 0.411 | 0.402 | 0.404 | 0.448 | 0.481 | 0.961 |
| ETTm1 | MAE | 0.395 | 0.407 | 0.406 | 0.495 | 0.422 | 0.402 | 0.408 | 0.408 | 0.452 | 0.456 | 0.734 |
| | MSE | 0.275 | 0.290 | 0.291 | 0.757 | 0.353 | 0.287 | 0.354 | 0.305 | 0.306 | 0.327 | 1.410 |
| ETTm2 | MAE | 0.323 | 0.334 | 0.333 | 0.610 | 0.402 | 0.329 | 0.402 | 0.349 | 0.347 | 0.371 | 0.810 |

### Implementation details
All the experiments are implemented in PyTorch (Paszke et al., 2019) and conducted on a single NVIDIA A100 80GB GPU. We utilize the L2 loss for model training. The number of scales \(M\) is set according to the time series length to trade off performance and efficiency.

#### 4.1 MAIN RESULTS
##### Long-term forecasting
As shown in Table 2, TimeMixer achieves consistent state-of-the-art performance in all benchmarks, covering a large variety of series with different frequencies, variate numbers and real-world scenarios. Especially, TimeMixer outperforms PatchTST by a considerable margin, with a 9.4% MSE reduction in Weather and a 24.7% MSE reduction in Solar-Energy. It is worth noting that TimeMixer exhibits good performance even for datasets with low forecastability, such as Solar-Energy and ETT, further proving the generality and effectiveness of TimeMixer.

**Table 3: Short-term forecasting results in the PEMS datasets with multiple variates. All input lengths are 96 and prediction lengths are 12. A lower MAE, MAPE or RMSE indicates a better prediction.**

| Models | Metric | TimeMixer (Ours) | SCINet (2022a) | Crossformer (2023) | PatchTST (2023) | TimesNet (2023a) | MICN (2023) | FiLM (2022a) | DLinear (2023) | FEDformer (2022b) | Stationary (2022b) | Autoformer (2021) | Informer (2021) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| | MAE | 14.63 | 15.97 | 15.64 | 15.74 | 18.95 | 17.29 | 16.41 | 15.17 | 19.00 | 17.64 | 18.08 | 19.19 |
| PEMS03 | MAPE | 14.54 | 15.89 | 15.67 | 18.35 | 18.35 | 18.57 | 19.58 | - | - | 17.56 | 18.75 | - |
| | RMSE | 23.28 | 25.20 | 25.56 | 30.15 | 26.72 | 24.55 | - | - | 35.07 | 32.35 | 30.05 | 32.70 |
| | MAE | 19.21 | 20.35 | 20.38 | 24.86 | 21.63 | 21.62 | - | 26.74 | 24.62 | 26.51 | 22.34 | 25.00 |
| PEMS04 | MAPE | 12.53 | 12.84 | 12.84 | 16.65 | 13.15 | 13.53 | - | 16.46 | 16.12 | 16.76 | 14.85 | 16.70 |
| | RMSE | 30.92 | 32.31 | 32.41 | 40.46 | 34.90 | 34.39 | - | 42.86 | 39.51 | 41.81 | 35.47 | 38.02 |
| | MAE | 20.57 | 22.79 | 22.54 | 27.87 | 25.12 | 22.28 | - | 28.76 | 28.65 | 27.92 | 26.02 | 26.92 |
| PEMS07 | MAPE | 8.62 | 9.41 | 9.38 | 12.69 | 10.60 | 9.57 | 11.21 | 12.15 | 12.29 | 11.75 | 11.83 | 11.63 |
| | RMSE | 33.59 | 35.61 | 35.49 | 42.56 | 40.71 | 35.40 | - | 45.85 | 45.02 | 42.29 | 42.34 | 40.60 |
| | MAE | 15.22 | 17.38 | 17.56 | 20.35 | 19.01 | 17.76 | - | 22.11 | 20.26 | 20.56 | 19.29 | 20.47 |
| PEMS08 | MAPE | 9.67 | 10.80 | 10.92 | 13.15 | 11.83 | 10.76 | 12.81 | 12.09 | 12.41 | 12.21 | 12.27 | 13.20 |
| | RMSE | 24.26 | 27.34 | 27.21 | 31.04 | 30.65 | 27.26 | - | 35.13 | 32.38 | 32.97 | 38.62 | 31.52 |

##### Short-term forecasting
TimeMixer also shows great performance in short-term forecasting under both multivariate and univariate settings (Table 3-4). For PeMS benchmarks that record multiple time series of citywide traffic networks, due to the complex spatiotemporal correlations among multiple variates, many advanced models degenerate a lot in this task, such as PatchTST (2023) and DLinear (2023), which adopt the channel independence design. In contrast, TimeMixer still performs favourablely in this challenging problem, verifying its effectiveness in handling complex multivariate time series forecasting. As for the M4 dataset for univariate forecasting, it contains various temporal variations under different sampling frequencies, including hourly, daily, weekly, monthly, quarterly, and yearly, which exhibits low predictability and distinctive characteristics across different frequencies. Remarkably, Timemixer consistently performs best across all frequencies, affirming the multiscale mixing architecture’s capacity in modeling complex temporal variations.

**Table 4: Short-term forecasting results in the M4 dataset with a single variate. All prediction lengths are in [6, 48]. A lower SMAPE, MASE or OWA indicates a better prediction. ∗ in the Transformers indicates the name of ∗former. Stationary means the Non-stationary Transformer.**

| Models | Metric | TimeMixer (Ours) | TimesNet (2023a) | N-HiTS (2023) | N-BEATS (2019) | SCINet (2022a) | PatchTST (2023) | MICN (2023) | FiLM (2022a) | LightTS (2022) | DLinear (2023) | FEDformer (2022b) | Stationary (2022b) | Autoformer (2021) | Pyraformer (2021) | Informer (2021) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| | SMAPE | 13.206 | 13.387 | 13.418 | 13.436 | - | 13.717 | 13.974 | 15.530 | 14.727 | 18.605 | 16.463 | 25.022 | 17.431 | 14.247 | 16.965 |
| Yearly | MASE | 2.916 | 2.996 | 3.045 | 3.043 | - | - | - | - | - | 3.967 | - | - | - | - | - |
| | OWA | 0.776 | 0.786 | 0.793 | 0.794 | - | 0.827 | - | - | - | - | - | - | - | - | - |
| | SMAPE | 9.996 | 10.100 | 10.202 | 10.124 | 14.871 | 10.644 | - | 15.214 | 12.925 | 11.364 | 12.145 | 10.792 | - | 10.958 | 11.338 |
| Quarterly | MASE | 1.166 | 1.182 | 1.194 | 1.169 | 2.054 | 1.278 | - | 1.963 | 1.664 | 1.328 | 1.520 | 1.283 | 1.325 | 1.365 | 2.350 |
| | OWA | 0.825 | 0.890 | 0.899 | 0.886 | 1.424 | 0.949 | - | 1.407 | 1.193 | 1.000 | 1.106 | 0.958 | 0.981 | 1.012 | 1.558 |
| | SMAPE | 12.605 | 12.670 | 12.791 | 12.677 | 14.925 | 13.399 | - | 16.943 | 15.407 | 14.014 | 13.514 | 14.260 | - | 13.917 | 13.958 |
| Monthly | MASE | 0.919 | 0.933 | 0.969 | 0.937 | 1.131 | 1.031 | - | 1.442 | 1.298 | 1.053 | 1.037 | 1.102 | 1.097 | 1.103 | 1.913 |
| | OWA | 0.869 | 0.878 | 0.899 | 0.880 | 1.027 | 0.949 | - | 1.265 | 1.144 | 0.981 | 0.956 | 1.012 | 0.998 | 1.002 | 1.511 |
| | SMAPE | 4.564 | 4.891 | 5.061 | 4.925 | 16.655 | 6.558 | - | 41.985 | 7.134 | 15.880 | 6.709 | 4.954 | 6.302 | 5.485 | 24.786 |
| Others | MASE | 3.115 | 3.302 | 3.216 | 3.391 | 15.034 | 4.511 | - | 62.734 | 5.090 | 11.434 | 4.953 | 3.264 | 4.064 | 3.865 | 18.581 |
| | OWA | 0.982 | 1.035 | 1.040 | 1.053 | 4.123 | 1.401 | - | 14.313 | 1.553 | 3.474 | 1.487 | 1.036 | 1.304 | 1.187 | 5.538 |
| | SMAPE | 11.723 | 11.829 | 11.927 | 11.851 | - | 12.780 | 12.909 | 16.987 | 14.863 | 13.525 | 13.639 | 12.840 | - | - | 24.460 |
| Weighted Average | MASE | 1.559 | 1.585 | 1.613 | 1.559 | 2.816 | 1.945 | - | 5.947 | 2.207 | 2.111 | 2.095 | 1.701 | 1.756 | 1.771 | 3.265 |
| | OWA | 0.840 | 0.851 | 0.861 | 0.855 | 1.309 | 0.998 | - | 2.279 | 1.125 | 1.051 | 1.051 | 0.918 | 0.930 | 0.939 | 1.480 |

The original paper of N-BEATS (2019) adopts a special ensemble method to promote the performance. For fair comparisons, we remove the ensemble and only compare the pure forecasting models.

#### 4.2 MODEL ANALYSIS
##### Ablations
To verify the effectiveness of each component of TimeMixer, we provide detailed ablation study on every possible design in both Past-Decomposable-Mixing and Future-Multipredictor-Mixing blocks on all 18 experiment benchmarks. From Table 5, we have the following observations.

The exclusion of Future-Multipredictor-Mixing in ablation ② results in a significant decrease in the model’s forecasting accuracy for both short and long-term predictions. This demonstrates that mixing future predictions from multiscale series can effectively boost the model performance.

For the past mixing, we verify the effectiveness by removing or replacing components gradually. In ablations ③ and ④ that remove seasonal mixing and trend mixing respectively, also cause a decline of performance. This illustrates that solely relying on seasonal or trend information interaction is insufficient for accurate predictions. Furthermore, in both ablations ⑤ and ⑥, we employed the same mixing approach for both seasons and trends. However, it cannot bring better predictive performance. Similar situation occurs in ⑦ that adopts opposite mixing strategies to our design. These results demonstrate the effectiveness of our design in both bottom-up seasonal mixing and top-down trend mixing. Concurrently, in ablations ⑧ and ⑨, we opted to eliminate the decomposition architecture and mix the multiscale series directly. However, without decomposition, neither bottom-up nor top-down mixing method can achieve a good performance, indicating the necessity of season-trend separate mixing. Furthermore, in ablations ⑩, eliminating the entire Past-Decomposable-Mixing block causes a serious drop in the model’s predictive performance. The above findings highlight the substantial influence of an appropriate past mixing method on the final performance of the model. Starting from the insights in time series, TimeMixer presents the best mixing method in past information extraction.

**Table 5: Ablations on both PDM (Decompose, Season Mixing, Trend Mixing) and FMM blocks in M4, PEMS04 and predict-336 setting of ETTm1. ↗ indicates the bottom-up mixing while ↙ indicates top-down. A check mark ✓ and a wrong mark × indicate with and without certain components respectively. ① is the official design in TimeMixer (See Appendix F for complete ablation results).**

| Case | Decompose | Past mixing | Future mixing Multipredictor | M4 | | | PEMS04 | | | ETTm1 | |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| | Seasonal | Trend | | SMAPE | MASE | OWA | MAE | MAPE | RMSE | MSE | MAE |
| ① | ✓ | ↗ | ↙ | ✓ | 11.723 | 1.559 | 0.840 | 19.21 | 12.53 | 30.92 | 0.390 | 0.404 |
| ② | ✓ | ↗ | ↙ | × | 12.503 | 1.634 | 0.925 | 21.67 | 13.45 | 34.89 | 0.402 | 0.415 |
| ③ | ✓ | × | ↙ | ✓ | 13.051 | 1.676 | 0.962 | 24.49 | 16.28 | 38.79 | 0.411 | 0.427 |
| ④ | ✓ | ↗ | × | ✓ | 12.911 | 1.655 | 0.941 | 22.91 | 15.02 | 37.04 | 0.405 | 0.414 |
| ⑤ | ✓ | ↙ | ↙ | ✓ | 12.008 | 1.628 | 0.871 | 20.78 | 13.02 | 32.47 | 0.392 | 0.413 |
| ⑥ | ✓ | ↗ | ↗ | ✓ | 11.978 | 1.626 | 0.859 | 21.09 | 13.78 | 33.11 | 0.396 | 0.415 |
| ⑦ | ✓ | ↙ | ↗ | ✓ | 13.012 | 1.657 | 0.954 | 22.27 | 15.14 | 34.67 | 0.412 | 0.429 |
| ⑧ | × | ↗ | - | ✓ | 11.975 | 1.617 | 0.851 | 21.51 | 13.47 | 34.81 | 0.395 | 0.408 |
| ⑨ | × | ↙ | - | ✓ | 11.973 | 1.622 | 0.850 | 21.79 | 14.03 | 35.23 | 0.393 | 0.406 |
| ⑩ | × | × | - | ✓ | 12.468 | 1.671 | 0.916 | 24.87 | 16.66 | 39.48 | 0.405 | 0.412 |

##### Seasonal and trend mixing visualization
To provide an intuitive understanding of PDM, we visualize temporal linear weights for seasonal mixing and trend mixing in Figure 3(a)∼(b). We find that the seasonal and trend items present distinct mixing properties, where the seasonal mixing layer presents periodic changes (repeated blue lines in (a)) and the trend mixing layer is dominated by local aggregations (the dominating diagonal yellow line in (b)). This also verifies the necessity of adopting separate mixing techniques for seasonal and trend terms. Furthermore, Figure 3(c) shows the predictions of season and trend terms in fine (scale 0) and coarse (scale 3) scales. We can observe that the seasonal terms of fine-scale and trend parts of coarse-scale are crucial for accurate predictions. This observation provides insights for our design in utilizing bottom-up mixing for seasonal terms and top-down mixing for trend components.

##### Multipredictor visualization
To provide an intuitive understanding of the forecasting skills of multiscale series, we plot the forecasting results from different scales for qualitative comparison. Figure 4(a) presents the overall prediction of our model with Future-Multipredictor-Mixing, which indicates accurate prediction according to the future variations using mixed scales. To study the component of each individual scale, we demonstrate the prediction results for each scale in Figure 4(b)∼(e). Specifically, prediction results from fine-scale time series concentrate more on the detailed variations of time series and capture seasonal patterns with greater precision. In contrast, as shown in Figure 4(c)∼(e), with multiple downsampling, the predictions from coarse-scale series focus more on macro trends. The above results also highlight the benefits of Future-Multipredictor-Mixing in utilizing complementary forecasting skills from multiscale series.

##### Efficiency analysis
We compare the running memory and time against the latest state-of-the-art models in Figure 5 under the training phase, where TimeMixer consistently demonstrates favorable efficiency, in terms of both GPU memory and running time, for various series lengths (ranging from 192 to 3072), in addition to the consistent state-of-the-art performances for both long-term and short-term forecasting tasks.

##### Analysis on number of scales
We explore the impact from the number of scales \(M\) in Figure 6 under different series lengths. Specifically, when \(M\) increases, the performance gain declines for shorter prediction lengths. In contrast, for longer prediction lengths, the performance improves more as \(M\) increases. Therefore, we set \(M\) as 3 for long-term forecast and 1 for short-term forecast to trade off performance and efficiency.

## 5 CONCLUSION
We presented TimeMixer with a multiscale mixing architecture to tackle the intricate temporal variations in time series forecasting. Empowered by Past-Decomposable-Mixing and Future-Multipredictor-Mixing blocks, TimeMixer took advantage of both disentangled variations and complementary forecasting capabilities. In all of our experiments, TimeMixer achieved consistent state-of-the-art performances in both long-term and short-term forecasting tasks. Moreover, benefiting from the fully MLP-based architecture, TimeMixer demonstrated favorable run-time efficiency. Detailed visualizations and ablations are included to provide insights for our design.

### Metric details
Regarding metrics, we utilize the mean square error (MSE) and mean absolute error (MAE) for long-term forecasting. In the case of short-term forecasting, we follow the metrics of SCINet (Liu et al., 2022a) on the PeMS datasets, including mean absolute error (MAE), mean absolute percentage error (MAPE), root mean squared error (RMSE). As for the M4 datasets, we follow the methodology of N-BEATS (Oreshkin et al., 2019) and implement the symmetric mean absolute percentage error (SMAPE), mean absolute scaled error (MASE), and overall weighted average (OWA) as metrics. It is worth noting that OWA is a specific metric utilized in the M4 competition. The calculations of these metrics are: 
\[
RMSE=\left(\sum_{i=1}^{F}\left(X_{i}-\hat{X}_{i}\right)^{2}\right)^{\frac{1}{2}}, MAE=\sum_{i=1}^{F}\left|X_{i}-\hat{X}_{i}\right|,
\]

\[
SMAPE=\frac{200}{F} \sum_{i=1}^{F} \frac{\left|X_{i}-\hat{X}_{i}\right|}{\left|X_{i}\right|+\left|\hat{X}_{i}\right|}, MAPE=\frac{100}{F} \sum_{i=1}^{F} \frac{\left|X_{i}-\hat{X}_{i}\right|}{\left|X_{i}\right|},
\]

\[
MASE=\frac{1}{F} \sum_{i=1}^{F} \frac{\left|X_{i}-\hat{X}_{i}\}{\frac{1}{F-s} \sum_{j=s+1}^{F}\left|X_{j}-X_{j-s}\right|}, \quad OWA =\frac{1}{2}\left[\frac{SMAPE}{SMAPE_{Naive2 }}+\frac{ MASE }{MASE_{Naive2 }}\right],
\]
where \(s\) is the periodicity of the data. \(X\), \(\widehat{X} \in \mathbb{R}^{F ×C}\) are the ground truth and prediction results of the future with \(F\) time points and \(C\) dimensions. \(X_{i}\) means the \(i\)-th future time point.

### Experiment details
All experiments were run three times, implemented in Pytorch (Paszke et al., 2019), and conducted on a single NVIDIA A100 80GB GPU. We set the initial learning rate as \(10^{-2}\) or \(10^{-3}\) and used the ADAM optimizer (Kingma & Ba, 2015) with L2 loss for model optimization. And the batch size was set to be between 8 and 128. By default, TimeMixer contains 2 Past Decomposable Mixing blocks. We choose the number of scales \(M\) according to the length of the time series to achieve a balance between performance and efficiency. To handle longer series in long-term forecasting, we set \(M\) to 3. As for short-term forecasting with limited series length, we set \(M\) to 1. Detailed model configuration information is presented in Table 7.

