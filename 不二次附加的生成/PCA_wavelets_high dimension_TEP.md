# Improved anomaly detection based on integrated multi-scale principal component analysis using wavelets: An application to high dimensional processes
K Ramakrishna Kini\*; Muddu Madakyaru\*\*  

© 2020, IFAC (International Federation of Automatic Control) Hosting by Elsevier Ltd. All rights reserved.  
Peer review under responsibility of International Federation of Automatic Control.  
Available online at www.sciencedirect.com  
DOI: 10.1016/j.ifacol.2020.06.067  

## Abstract
Monitoring processes is becoming extremely crucial to maintain reliable and safe plant operation. Anomaly detection has proven to be easier through use of data driven methods that rely on historical data available from a process. Principal Component Analysis (PCA), a data-driven method, has been applied for detecting anomalies in industrial processes over last few decades. Since most processes are subjected to harsh environment, data collected is inherited with large amount of noise. Multi-scale filtering using wavelets has been well established for handling noisy data. In this paper, a new anomaly detection strategy which integrates multi-scale PCA(MS-PCA) and generalized likelihood ratio (GLR) test is proposed. To enhance MS-PCA efficacy, a novel method for computing optimum decomposition depth is proposed which is based on developing PCA model at each decomposition depth. The performance of the proposed strategy is demonstrated on high dimensional processes such as benchmark Tennessee Eastman process and an experimental quadruple tank process. The results shows that proposed strategy is having advantages in terms of better detection of faults and fewer false alarms.

### Keywords
Multi-scale Principal Component Analysis (MS-PCA), Wavelets, Generalized Likelihood Ratio (GLR), Tennessee Eastman process, Quadruple tank process

## 1. INTRODUCTION
To ensure safety of processes and the associated on-field working human operators, importance of having a good process monitoring-anomaly detection (PM-AD) strategy is crucial in present day process plants (Kini and Madakyaru (2019)). Increasing attention for having good PM-AD has led to development of various monitoring strategies that are broadly classified into model based and historical data based techniques. The model based techniques involve usage of residuals generated from the system’s mathematical model as a indicator of anomaly (Harrou et al. (2018)). Since modern processes involve large number of variables, developing an accurate model is a challenging as well as time consuming task. The data-driven PM-AD methods have received more attention due to their ability in extracting information by computing relationship between the variables. Principal component analysis (PCA), Partial least squares (PLS) and Principal component regression(PCR) are commonly used data driven PM-AD multi-variate methods for monitoring correlated variables. A very popular technique in the field of image processing and visualization, PCA has been extensively applied in anomaly detection problems (Liang and Zhang (2012); Li et al. (2018)). In PCA technique, the data is reduced from an original large dimension \(m\) (m defines input variables) to a newer lesser dimension subspace \(l\) (l defines latent variables) which retains original data information.

A big challenge which PM-AD schemes usually undergo is presence of noise in the data which may be due to external disturbances, failure of any instrument, general fluctuations and human errors. The usual chemical process data consists of features and noise occupying different regions in time-frequency scale making them multi-scale in nature. Most conventional anomaly detection techniques perform data analysis without considering multi-scale features present in the data. The multi-scale data representation of data is possible by the use of wavelets that can provide compact information of the signal at different regions in time-frequency scale (Madakyaru et al. (2017)). The commonly used conventional anomaly detection indices of PCA such as \(T^2\) and Q statistics have few shortcomings. The \(T^2\) statistics has high chances of missed detection while the Q statistics fails in detecting additive anomalies. In this work, the PCA modeling is combined with generalized likelihood test(GLR) test to improve detection performance. GLR is a hypothesis testing technique used to compare goodness of fit of two data sets. In the last few years, GLR technique has been applied for detecting anomalies with the use of model based AD methods and more recently, it has been incorporated with data history based methods too (Harrou et al. (2013)).

The present work proposes an integrated multi-scale PCA (MS-PCA) and GLR based anomaly detection strategy. Comparative studies are carried out between PCA and MS-PCA techniques involving \(T^2\) statistics as well as GLR statistics. The remainder of the paper is organized as following: Section 2 reviews PCA modeling method with the fault indicators. In section 3, multi-scale representation of the data using wavelets is discussed. Then, hypothesis decision making along with GLR technique is described in Section 4. Next, the integrated MS-PCA and GLR anomaly detection strategy is presented in Section 5. In section 6, two high dimensional processes, a benchmark Tennessee Eastman process (TEP) and experimental quadruple tank process are presented for evaluating performance of the developed method. Finally, concluding remarks about the work is presented in section 7.

## 2. PRINCIPAL COMPONENT ANALYSIS
Principal Component Analysis (PCA) is a dimensionality reduction technique which aims in eliminating cross correlation in process variables. Consider data \(X \in R^{n \times m}\) with \(n\) observations and \(m\) variables, \(X=[x_{1}^{T}, ..., x_{n}^{T}]\) where \(x_{i} \in \Re^{m}\). After data pre-processing, principal components(PCs) are estimated from scaled data set, by singular value decomposition represented as (Detroja et al. (2007)):  
\(X_{sc} = T P^T + F\)  
where \(T=[t_{1}, t_{2}, ..., t_{m}]\) is a matrix of principal components (PC’s) and \(P=[p_{1}, p_{2}, ..., p_{m}]\) is a matrix of loading vectors. Both these are associated with the covariance matrix of \(X_{sc}\) given by:  
\[\sum=\frac{X_{s c}^{T} X_{s c}}{n-1}=P \Lambda P^{T}\]  
where \(\Lambda=diag(\lambda_{1}, \lambda_{2}, ..., \lambda_{m})\) constitutes a matrix comprising of eigen values of \(\sum\) arranged diagonally in descending order. The most crucial aspect in PCA model development is to choose optimal number of PCs. In the present study, the cumulative percentage variance(CPV) method has been used which is represented as:  
\(CPV = \frac{\sum_{i=1}^{p}\lambda_{i}}{\sum_{i=1}^{m}\lambda_{i}} \times 100\)  

Once optimum PC’s \(p\) are determined, PCA model can be represented as a sum of approximated matrix \(\hat{X_{sc}}\) and a residual matrix \(F\):  
\(X_{sc} = \hat{X_{sc}} + F\)  

The approximated matrix \(\hat{X_{sc}}\) consists of score matrix \(\hat{T}\) and loading vector matrix \(\hat{P}\) associated with the \(p\) retained PC’s. The residual matrix \(F\) consists of score and loading matrices \(\tilde{T}\) and \(\overline{P}\) associated with \(m-p\) ignored PC’s.

Next, the two commonly used fault indices of PCA strategy are presented. The \(T^2\) statistics is an useful fault indicator used to capture information from the modeled part of PCA. For an available data \(X_{new}\), this fault indicator is represented as:  
\(T^2 = X_{new} \hat{P} \hat{\Lambda}^{-1} \hat{P}^T X_{new}^T\)  
The matrix \(\hat{\Lambda}=diag(\lambda_{1}, \lambda_{2}, ..., \lambda_{p})\) is a matrix with diagonal eigen values of the retained PC’s and matrix of eigen vectors corresponding to modeled part of PCA is \(\hat{P}\).

The Q statistics is a fault indicator that captures necessary information from residual part of PCA and is represented mathematically as:  
\(Q = \|X_{new} - \hat{X_{new}}\|^2 = X_{new} (I - \hat{P} \hat{P}^T) X_{new}^T\)  

For a new data \(X_{new}\), the fault indices are compared with threshold limits \(T_{\alpha}^{2}\) and \(Q_{\alpha}\) respectively. An anomaly is decided if value of \(T^2\) and Q fault detection indices exceed the threshold limits (C.Zhang et al. (2018)).

## 3. MULTI-SCALE PCA MODELING
Since data available from most industrial processes is correlated in time, noise effect has to be nullified for extracting useful information. This is possible by use of wavelets which provides multi-scale filtering of data. Wavelets are special functions with an ability to separate stochastic features with deterministic features and they are represented as (Bakshi (1998)):  
\(\Psi_{ϵ,d}(t) = \frac{1}{\sqrt{ϵ}} \Psi\left(\frac{t - d}{ϵ}\right)\)  
\(\Psi(t)\) is the mother wavelet having simultaneous time and frequency localization, while \(ϵ\) and \(d\) represent the dilation and translation parameters respectively. Usually, any signal space can be decomposed into two sub-spaces: a scaled subspace \(S_{s}\) and detailed subspace \(S_{d}\). The scale function \(\phi_{e,d}(t)=\sqrt{2^{-e}} \phi(2^{e} t - d)\) and the wavelet function \(\Psi_{e,d}(t)=\sqrt{2^{-e}} \Psi(2^{-e} t - d)\), \(e=1,2,...,L\), \(d \in Z\) span both scaled and detailed subspaces respectively. The multi-scale signal can be represented as a summation of scaled as well as detailed signals given by:  
\(S(t) = S_L(t) + \sum_{e=1}^{L} D_e(t)\)  
where \(S_L(t) = \sum_{d} a_{L,d} \phi_{L,d}(t)\), \(D_e(t) = \sum_{d} s_{e,d} \Psi_{e,d}(t)\), \(a_{e,d}\) and \(s_{e,d}\) represent scaling coefficient and wavelet coefficient respectively. The scaled signal \(S_{L}(t)\) at each scale \(L\) is generated by passing original signal and next scaled signals at scale \(L-1\) through a low pass filter. The detailed signal \(D_{L}(t)\) which captures details between signal at scale \(L\) and next scale \(L-1\), is generated by passing the scaled signal and scaled signals at scale \(L+1\) through a high pass filter.

Wavelet based denoising algorithm is performed based on the three steps:
1. Decomposition of raw data is carried at multiple scales using orthogonal wavelet transforms to yield wavelet coefficients at individual scale.
2. Thresholds are calculated at each scale and wavelet coefficients smaller than threshold are eliminated.
3. The wavelet transform on the retained coefficients at each scale is inverted to obtain de-noised or filtered data.

The selection of rectification threshold is a critical step in wavelet denoising and visu-shrink method has been used in this work (Bakshi (1999)).

### 3.1 Multi-scale PCA modeling algorithm
The success of multi-scale filtering using wavelets is dependent mainly on proper selection of the optimum decomposition depth \(L\). Cross-validation technique has been most commonly applied for selection of optimum decomposition depth. In the present work, we propose a novel technique where PCA model is developed and prediction is performed at individual scales. The algorithm of the newly proposed method is expressed in Fig. 1. After performing normalization to have zero mean and unity variance, data \(X\) is split into odd training data group \(X_{tr}\) and even testing data group \(X_{ts}\). The data is decomposed at multiple scales and PCA model is estimated. The optimum decomposition depth is determined by solving following optimization problem:  
\(\min_{L} \text{MSE}(L) = \frac{1}{n_{ts}} \sum_{i=1}^{n_{ts}} \|X_{ts,i} - \hat{X}_{ts,i}(L)\|^2\)  
subject to \(L \in \{1,2,...,L_{max}\}\)  

*Fig. 1. A schematic of MS-PCA modeling algorithm (RAW DATA → MULTI-SCALE DECOMPOSITION (Scale1, Scale2, Scale3, ..., Scale L) → MULTI-SCALE PCA MODELING (PCA1, PCA2, PCA3, ..., PCAL) → MODEL SELECTION CRITERIA → INTEGRATED MULTI-SCALE PCA)*

The solution of the above optimization problem can be solved using standard numerical optimization algorithm. The proposed method involves development of model at each depth and using prediction capability of the developed model at each depth which leads to better denoising and extraction of features.

## 4. GLR TEST (GLRT)
GLR is a statistical test which has been generally employed for comparing goodness of fit of two different distributions (Fillatre, L.; Nikiforov, I. (2007)). It is employed for solving problems related to composite hypothesis through likelihood ratio function maximization. Consider an anomaly detection problem with \(Y \in R^{n}\) being generated by one among these distributions: \(N(0, \sigma^{2})\) or \(N(\mu ≠ 0, \sigma^{2})\). The hypothesis of the problem could be defined as given below:  
\(H_0: Y \sim N(0, \sigma^{2})\) (no anomaly)  
\(H_A: Y \sim N(\Omega, \sigma^{2})\), \(\Omega ≠ 0\) (anomaly present)  

GLR test uses a ratio of anomaly-free and data with anomaly where both distributions are assumed to be adhering to gaussian distribution. In GLR test, the unknown parameter \(\Omega\), a possible anomaly, is replaced by the maximum likelihood estimate which is available by maximizing likelihood ratio as follows:  
\[G(\Lambda) = 2\log \frac{\sup_{\Omega \in R^{n}} f_{\Omega}(Y)}{f_{\Omega=0}(Y)}\]  
where \(f_{\Omega}(Y)=\frac{1}{(2 \pi)^{\frac{n}{2}} \sigma^{n}} \exp\left(-\frac{\|Y - \Omega\|_{2}^{2}}{2 \sigma^{2}}\right)\) is the probability density function of \(Y\) and \(\|·\|\) is the Euclidean norm. The above equation could be re-written to have:  
\[G(\Lambda) = 2\log \left\{ \frac{\sup_{\Omega} \exp\left(-\frac{\|Y - \Omega\|_{2}^{2}}{2 \sigma^{2}}\right)}{\exp\left(-\frac{\|Y\|_{2}^{2}}{2 \sigma^{2}}\right)} \right\}\]  

Simplifying the equation, we get:  
\[G(\Lambda) = \frac{1}{\sigma^{2}} \left( \min_{\Omega} \|Y - \Omega\|_{2}^{2} + \|Y\|_{2}^{2} \right)\]  

In the equation, the maximum estimate of \(\Omega\) is obtained as \(\hat{\Omega}=\arg \min_{\Omega} \|Y - \Omega\|_{2}^{2} = \bar{Y}\) (sample mean of \(Y\)). Substituting it in the equation, the following simplified expression is obtained:  
\[G(\Lambda) = \frac{n \bar{Y}^2}{\sigma^{2}}\]  

The two hypothesis \(H_0\) and \(H_A\) are evaluated by the GLR test to take a decision given by:  
\[
\begin{cases} 
\text{Accept } H_0, & G(\Lambda) \leq v(\alpha) \\
\text{Reject } H_0, & G(\Lambda) > v(\alpha)
\end{cases}
\]  

Since \(Y\) is adhering to gaussianity, the distribution of the GLR statistic \(G(\Lambda)\) follows a chi-square \(\chi^{2}\) having 1 degree of freedom. When GLR statistic \(G(\Lambda)\) is within the limits \(v(\alpha)\) (critical value corresponding to significance level \(\alpha\)), null hypothesis is accepted indicating that the process is operating normally. However, if GLR statistic \(G(\Lambda)\) exceeds \(v(\alpha)\), null hypothesis is rejected which indicates the presence of an anomaly and the process needs to be investigated.

*Fig. 2. A schematic of residue evaluation using GLR*

## 5. ANOMALY DETECTION USING INTEGRATED MS-PCA AND GLR TEST
A good anomaly detection technique captures departure event of a variable from the usual behavior with use of fault indicators. In the present work, multi-scale PCA(MS-PCA) is combined with GLR hypothesis test to have an improved detection strategy. When a data under normal operation conditions is available, it is normalized to have a mean of zero and variance of one. Next, multi-scale decomposition of the data using wavelet functions and data reconstruction is performed to achieve de-noised data. The filtered data is utilized to build a reference PCA model. From the developed model, residuals are generated and evaluated using GLR test.

The proposed multi-scale PCA-GLR scheme aims in evaluating the residuals with maximum probability of anomaly detection with minimum probability of false alarms. Firstly, using the normal process operation data, a reference MS-PCA model is developed from which the scores \(T\) and loading vectors \(P\) are extracted. For a data \(X\), the residue is computed which is difference between the observed value and it’s predicted value, \(\hat{X}\) as shown in Fig. 2. Mathematical representation of residual generation is as per the following expression:  
\(Y = X - \hat{X} = X (I - P P^T)\)  

When a new data is exhibiting normal process operation, residuals will be minimum and in presence of an anomaly, residuals show a large value. If the GLR test statistic is lesser than the threshold it suggests that the data has no anomalies. However, if GLR test statistic value exceeds the threshold, an anomaly is declared.

## 6. CASE STUDIES
Here, we present two case studies for demonstrating the performance of MS-PCA based GLR monitoring strategy. Comparative studies between PCA and MS-PCA with the conventional \(T^2\) statistics and GLR statistics are being presented here. Firstly, a benchmark Tennessee Eastman Process and next, a laboratory quadruple tank system are considered. The performance of each strategy is being evaluated by two factors: Fault Detection Rate (FDR) and False Alarm Rate (FAR). For the proposed MS-PCA strategy, daubechies-10 (db10) wavelet has been employed for filtering using multi-scale decomposition.

### 6.1 Tennessee Eastman Process
Tennessee Eastman (TE) problem is a simulator of a chemical process which is treated as benchmark problem in process engineering domain. This problem was framed and developed by Downs and Vogel of the Eastman Chemical Company at Tennessee, U.S.A. The TE process utilizes four reactants which are then used for producing two major products and one by-product, via irreversible exothermic reactions (Mustapha.A et al. (2018); Yin et al. (2012)). The reactor, product condenser, vapor liquid separator, product stripper and recycle compressor comprising of 22 continuous process measurements, 19 composition measurements and 12 manipulated variables are the five important operations of the TE process. The process also comprises of 21 fault scenarios with training and testing data available independently for each scenario.

In this study, 19 composite measurements are excluded owing to the complexity in measuring them in real time. Three scenarios i.e. IDV(3), IDV(9) and IDV(5) give poor FDR for all the techniques and hence they have been excluded (Yin et al. (2012)). The CPV method set to 85% is used to determine optimum PC’s, which results in selection of 20 PC’s for PCA technique and 18 PC’s for MS-PCA technique respectively. The optimum decomposition depth for the MS-PCA technique is found to be three. To give clarity to the reader, one result is presented which involves monitoring IDV(11) anomaly. The Fig. 3 demonstrates the performance of PCA as well as MS-PCA methods using the \(T^2\) anomaly detection index while Fig. 4 shows the performance of PCA as well as MS-PCA techniques using GLR test. With respect to FAR, the proposed strategy did not have advantage over the other strategies. The FDR values for different fault scenarios of TE process is presented in Table 1. The results clearly indicate that the performance of integrated MS-PCA based GLR strategy is superior in handling different anomalies.

*Fig.3. \(T^2\) statistics time evolution for IDV(11) anomaly (x-axis: Observation Number; y-axis: \(T^2\) Value; Horizontal line: \(T^2\) THRESHOLD)*

*Fig. 4. GLR statistic time evolution for IDV(11) anomaly (x-axis: Observation Number; y-axis: GLR Value; Horizontal line: GLR THRESHOLD; Vertical line: 100)*

| Cases | PCA \(T^2\) | MS-PCA \(T^2\) | PCA GLR | MS-PCA GLR |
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

*Table 1. FDR(in percentage) for TE process*

### 6.2 Experimental Quadruple tank process
The major component in this laboratory set up are four transparent process tanks that store liquids and tanks are equipped with level transmitters as well as flow dampers. Two variable speed positive displacement pumps are connected to a supply water tank that are used to circulate liquid or water through the pipes and tanks in the process set-up. The process signals from level transmitters(LT) are connected to a serial controller which in turn is connected to computer through USB port communication. A data acquisition module ADAM-4561 was used to acquire data from tank set-up. The software would control process parameters and the output is fed to variable frequency device used to drive pumps. The pictorial view of laboratory quadruple process used in this work can be seen in Fig. 5. In this process, the possible manipulated variables are chosen as voltage inputs to the pumps i.e. \(v_{1}\) and \(v_{2}\) and measured outputs are liquid levels in the two tanks i.e., \(X_{1}\) and \(X_{2}\).

*Fig. 5. Quadruple tank laboratory set-up (RESERVOIR TANK → PUMP-1, PUMP-2 → TANK-1 (LT-1), TANK-2 (LT-2); TANK-1 → TANK-3 (LT-3); TANK-2 → TANK-4 (LT-4))*

The experiment is carried out to collect data on quadruple tank process by perturbing the inputs. The inputs are changed in sequence of steps with the magnitude varying between 40 to 60 percentage of the full throttle valve. The corresponding changes in the liquid levels in four tanks are measured with sampling time of 5 seconds. In this experiment only two levels were measured i.e., levels in Tank-1 and Tank-2. A total of 2300 samples were collected from the process. After data pre-processing, MS-PCA model is developed using the training data set. The optimal PCs for PCA and MS-PCA strategies are found to be two. The optimal decomposition depth for wavelet decomposition is five and it is presented in Fig. 6. Due to large step change in the inputs, spikes are present in three instances of the testing data. The different anomaly scenarios are:

*Fig. 6. Optimum decomposition depth for Quadruple tank process (x-axis: Decomposition Depth; y-axis: MSE; y-axis range: 9.8×10⁻³ to 10×10⁻³)*

#### (1) Sensor bias anomaly
In this case, detection of a bias anomaly on tank 1 level (\(X_{1}\)) is investigated. A bias which is equal to 1.5 times the standard deviation of \(X_{1}\) is incorporated after sample 500 in the testing data. The performance of PCA and MS-PCA techniques with \(T^2\) and GLR statistics is presented in Fig. 7 and Fig. 8 respectively. It is observed that PCA and MS-PCA strategies are unable to detect the anomaly when employed with \(T^2\) statistics. The PCA based GLR technique detects the anomaly partially with many missed detections. However, the integrated MS-PCA based GLR strategy ensures that the anomaly is detected successfully after sample 500 without missed detections, thus proving the superiority of the proposed technique.

*Fig.7. \(T^2\) statistic time evolution for bias anomaly (x-axis: Observation Number; y-axis: \(T^2\) Value; Horizontal line: \(T^2\) THRESHOLD; Vertical line: 600)*

*Fig. 8. GLR statistic time evolution for bias anomaly (x-axis: Observation Number; y-axis: GLR Value; Horizontal line: GLR THRESHOLD)*

#### (2) Sensor Intermittent anomaly
This case involves detecting of suddenly appearing intermittent anomalies in the measured variables of the quadruple tank process. Intermittent anomalies with a magnitude 1.5 times the standard deviation of \(X_{1}\) are incorporated between samples 470 to 530 and 1020 to 1080 respectively. For this case, the proposed integrated MS-PCA based GLR technique succeeds in monitoring the anomaly which was better in comparison with other three FD strategies.

#### (3) Drift sensor anomaly
Here, the focus lies in checking the performance of the proposed technique in monitoring slow drift anomaly. This case is investigated on the tank 2 level (\(X_{2}\)) height variable where a slow drift is introduced between samples 400 and end of the testing data. It is observed from Fig. 9 that when PCA and MS-PCA techniques are employed along with \(T^2\) anomaly indicator, they detect the anomaly very slowly after sample no. 1000. The detection of PCA and MS-PCA techniques with the GLR test is presented in Fig. 10. The figures clearly indicate that the integrated MS-PCA based PCA strategy is able to detect the anomaly much faster and more precisely.

*Fig.9. \(T^2\) statistic time evolution for drift anomaly (x-axis: Observation Number; y-axis: \(T^2\) Value; Horizontal line: \(T^2\) THRESHOLD)*

*Fig. 10. GLR statistic time evolution for drift anomaly (x-axis: Observation Number; y-axis: GLR Value; Horizontal line: GLR THRESHOLD)*

The performance measures from the Table 2 and Table 3 gives an indication that the integrated MS-PCA based GLR strategy outperforms other strategies in terms of FDR and FAR.

| Anomaly | PCA \(T^2\) | MS-PCA \(T^2\) | PCA GLR | MS-PCA GLR |
| --- | --- | --- | --- | --- |
| Bias | 0.9 | 1.8 | 1.2 | 0.8 |
| Intermittent | 29.12 | 1.75 | 14.57 | 1.75 |
| Drift | 0.97 | 1.36 | 1.36 | 0.93 |

*Table 2. FAR(in percentage) for Quadruple tank process*

| Anomaly | PCA \(T^2\) | MS-PCA \(T^2\) | PCA GLR | MS-PCA GLR |
| --- | --- | --- | --- | --- |
| Bias | 5.69 | 6.62 | 87.23 | 100 |
| Intermittent | 52.67 | 62.50 | 93.33 | 100 |
| Drift | 24 | 24.93 | 75.60 | 87.07 |

*Table 3. FDR(in percentage) for Quadruple tank process*

## 7. CONCLUSION
Timely detection and diagnosis of anomalies is crucial before they deteriorate the process. The data observed from industrial chemical processes are usually correlated with heavy noise which effects the efficiency of the developed anomaly detection strategy. The multi-scale nature data is handled by use of wavelets which eliminates auto-correlation present in the data by de-noising. In the current work, the MS-PCA is used as modeling reference framework and the statistical hypothesis based GLR test is used as an anomaly indicator. Application of the GLR test is done on the residuals obtained from the MS-PCA model. The optimum decomposition level is decided by considering the model parameter estimation at each scale and selecting the depth that gives minimum mean square error is proposed in this study. The performance of developed anomaly detection strategy is illustrated through two high dimensional processes: Benchmark Tennessee Eastman process and experimental quadruple tank process. The simulation results reveals that the proposed anomaly detection strategy exhibits high fault detection rate and minimum false alarms, which satisfies the desired properties for a anomaly detection algorithm.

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