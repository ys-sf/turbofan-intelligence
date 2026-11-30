# Turbofan Intelligence

## Autoencoders for Clustering and Anomaly Detection — Predictive Maintenance

![Python 3.9](https://img.shields.io/badge/Python-3.9-blue) ![PyTorch 2.8](https://img.shields.io/badge/PyTorch-2.8.0-EE4C2C) ![scikit-learn 1.6](https://img.shields.io/badge/scikit--learn-1.6.1-F7931E) ![Streamlit](https://img.shields.io/badge/Interface-Streamlit-FF4B4B) ![NASA C-MAPSS](https://img.shields.io/badge/Benchmark-NASA%20FD001-2455A4)

An end-to-end engineering research project for monitoring turbofan engines using multivariate sensor time series. The project investigates whether autoencoder representations can identify abnormal behavior and distinguish degradation states more effectively than conventional machine learning baselines. It covers data understanding, exploratory analysis, preprocessing, training, validation, independent testing, explainability, artifact persistence and an interactive Streamlit dashboard.

**Scope:** NASA C-MAPSS FD001; offline benchmark research and local inference deployment. The current application uses frozen models, not online learning or automatic retraining. It is not a certified aviation maintenance system.

### Highlights

| Key result | Value |
| --- | ---: |
| Training / validation engines | 80 / 20 |
| Independent test engines covered | 93 / 100 |
| Test sequences | 8,255 |
| Anomaly scoring configurations | 16 |
| Valid three-state clustering configurations | 11 |
| LSTM V1 latent — test window ROC-AUC | **0.9864** |
| LSTM V1 latent — last-window engine F1 | **0.9412** |
| LSTM V1 latent — critical engine recall | **96%** |
| VAE + Fuzzy C-Means — test window silhouette | **0.5563** |
| Methodological audit checks passed | 36 / 36 |

## Table of contents

1. [Problem and objectives](#1-problem-and-objectives)
2. [Dataset](#2-dataset)
3. [End-to-end workflow](#3-end-to-end-workflow)
4. [Data understanding, cleaning and EDA](#4-data-understanding-cleaning-and-eda)
5. [Preprocessing and split strategy](#5-preprocessing-and-split-strategy)
6. [Anomaly detection models and mathematics](#6-anomaly-detection-models-and-mathematics)
7. [Training and model selection](#7-training-and-model-selection)
8. [Clustering and health-state interpretation](#8-clustering-and-health-state-interpretation)
9. [Independent evaluation and results](#9-independent-evaluation-and-results)
10. [Explainable AI](#10-explainable-ai)
11. [Streamlit dashboard](#11-streamlit-dashboard)
12. [Repository structure](#12-repository-structure)
13. [Installation and deployment](#13-installation-and-deployment)
14. [Reproducibility and verification](#14-reproducibility-and-verification)
15. [Limitations and future work](#15-limitations-and-future-work)
16. [References](#16-references)

## 1. Problem and objectives

Predictive maintenance seeks to identify degradation before failure, rather than rely exclusively on fixed maintenance schedules or react to breakdowns. Engine telemetry is noisy, multivariate and temporal; a single sensor threshold cannot capture all interactions. Fault labels are also scarce in practice.

The project addresses two related but distinct tasks:

- **Anomaly detection:** learn a reference distribution from healthy sequences and assign an anomaly score to each new window. A frozen threshold converts the score into an alert.
- **Health-state clustering:** group windows into patterns, then interpret clusters as Healthy, Transition or Critical using training-set RUL statistics.

The scientific question is not simply whether an autoencoder reconstructs well, but whether its learned representation separates healthy and critical behavior and generalizes to independently observed engines. Classical baselines are essential to test whether added neural complexity is justified. RUL is used to construct reference states and evaluate results; the current system does **not** train a numerical RUL regressor.

## 2. Dataset

The NASA Commercial Modular Aero-Propulsion System Simulation (C-MAPSS) benchmark contains simulated run-to-failure turbofan engine trajectories with sensor noise and initial wear variability. FD001 has one operating condition and one degradation mode (high-pressure compressor degradation). The final archive contains the three FD001 text files and NASA's dataset description.

| File | Contents | Role |
| --- | --- | --- |
| `CMAPSSData/train_FD001.txt` | 20,631 rows, 100 complete trajectories | Development data (training and validation) |
| `CMAPSSData/test_FD001.txt` | 13,096 rows, 100 truncated trajectories | Independent test |
| `CMAPSSData/RUL_FD001.txt` | 100 terminal RUL values, one per test engine | Test reference labels |
| `CMAPSSData/readme.txt` | NASA dataset description and reference | Provenance |

Each raw observation has 26 columns: engine identifier (`id`), time (`cycle`), three operational settings (`setting1`–`setting3`) and 21 sensors (`s1`–`s21`). Each row is one cycle, not an independent engine. Train and test engine IDs reuse the same integers but refer to separate fleets.

The broader C-MAPSS collection includes FD002, FD003 and FD004, with different conditions and/or fault modes. **They are not included in this archive and the current models have not been validated on them.**

## 3. End-to-end workflow

```mermaid
flowchart TD
    A[NASA raw FD001 files] --> B[Data checks and exploratory analysis]
    B --> C[Reload raw data and split by engine]
    C --> D[Training-only MinMax scaling]
    D --> E[50-cycle windows, 19 sensors]
    E --> F[Healthy training windows]
    F --> G[Classical baselines and autoencoders]
    G --> H[Reconstruction, latent, KL and hybrid scores]
    E --> I[Training representations and clustering]
    G --> I
    H --> J[Validation selection and threshold calibration]
    I --> J
    J --> K[Frozen independent test evaluation]
    J --> L[Validation explainability study]
    K --> M[Saved models and results]
    L --> M
    M --> N[Streamlit inference dashboard]
```

The [research notebook](notebooks/1-%20EDA_and_Cleaning.ipynb) records Phases 01–10, including plots and experimental outputs. Phase 11 is implemented as a separate modular Python application.

| Phase | Work |
| --- | --- |
| 01 | Dataset understanding, schema, engine life distribution and sensor trends |
| 02 | Data quality checks, IQR flagging and exploratory cleaned table |
| 03 | Univariate, bivariate, multivariate analysis, RUL, VIF and exploratory PCA |
| 04 | Engine-level split, feature selection, MinMax scaling, RUL and sequence construction |
| 05 | LSTM autoencoder V1, training, validation and threshold experiments |
| 06 | PCA reconstruction and Isolation Forest baselines |
| 07 | Dense AE, LSTM V2, VAE, latent distances, hybrid scores and frozen artifacts |
| 08 | K-Means, Fuzzy C-Means, cluster geometry and health interpretation |
| 09 | Methodology audit, independent test inference and saved comparisons |
| 10 | Reconstruction diagnostics and grouped permutation importance |
| 11 | Modular inference, dashboard, automated tests and local deployment |

## 4. Data understanding, cleaning and EDA

### Phase 01 — Understanding the data

The notebook inspects the dataset shape, random records, data types, descriptive statistics, unique values, engine counts and maximum observed cycles. The mean lifetime in the complete FD001 development data is 206.31 cycles. Histograms and sensor trajectories illustrate heterogeneous engine lifetimes and sensor behavior. Trends motivate the use of temporal models rather than single-cycle classification.

### Phase 02 — Cleaning

The recorded development-data checks found zero duplicate rows, zero missing values and zero negative cycles. Column names are standardized and IDs/cycles are cast to integers. The IQR procedure flags observations outside $[Q_1-1.5\,IQR, Q_3+1.5\,IQR]$, where $IQR=Q_3-Q_1$. Outliers are **flagged, not deleted**, because unusual sensor readings may be the very degradation signals the system should detect.

The exploratory `df_clean` drops constant columns (`setting3`, `s1`, `s5`, `s10`, `s16`, `s18`, `s19`) and temporary flag columns; it has 20,631 rows and 19 columns. This table is for exploratory analysis. The final modeling pipeline reloads the original raw files in Phase 04 and does not use this exploratory table as model input.

### Phase 03 — Exploratory visualization and feature analysis

- Univariate histograms and distributions show sensor scale, spread and variation.
- RUL distributions and bivariate scatter, box and bar plots illustrate degradation-related behavior.
- Pearson correlations and heatmaps help identify relationships between sensors and RUL.
- VIF (variance inflation factor) examines multicollinearity: $VIF_j=1/(1-R_j^2)$, with $R_j^2$ from regression of feature $j$ on the others.
- Exploratory PCA, 2D plots and 3D visualizations examine data geometry and degradation trajectories.

The notebook uses a VIF analysis to motivate excluding `s8` and `s13`. This is an exploratory choice, not a proven optimal subset: VIF was calculated before the train/validation split and without an explicit intercept, and the notebook's printed pairwise-correlation interpretation is inconsistent with its own list. A future study should repeat feature selection on training data only. No test-driven feature changes were made in the final evaluation.

## 5. Preprocessing and split strategy

### Engine-level partition

The original FD001 training file is split using `train_test_split` over unique engine IDs, with `test_size=0.20` and seed 42. The official NASA test set is retained separately. All rows of a given development engine remain in the same partition; overlapping windows never cross partition boundaries. The split IDs are stored in `models/validation_bundle/config.json`.

| Partition | Engines | Raw rows | 50-cycle windows |
| --- | ---: | ---: | ---: |
| Train | 80 | 16,561 | 12,641 |
| Validation | 20 | 4,070 | 3,090 |
| Independent test | 100 (93 covered) | 13,096 | 8,255 |

### Final features and scaling

The 19 input sensors are kept in the following exact order:

```text
s1, s2, s3, s4, s5, s6, s7, s9, s10, s11, s12,
s14, s15, s16, s17, s18, s19, s20, s21
```

`id`, `cycle`, operating settings and RUL are not neural-network inputs. Unlike exploratory `df_clean`, the final model input retains six constant sensors. The saved sensor scaler is **MinMaxScaler**, fitted on all 16,561 training rows (not just healthy rows). Validation, test and uploaded data are transformed without refitting:

$$x'_{tj}=\frac{x_{tj}-\min_{train}(x_j)}{\max_{train}(x_j)-\min_{train}(x_j)}$$

The equation describes nonconstant features; scikit-learn handles zero training ranges separately. Values outside the training range may fall outside [0, 1]; they are not clipped. StandardScaler is used separately for exploratory PCA and for certain latent/clustering transformations, not as the primary sensor scaler.

### Reference Remaining Useful Life (RUL)

For run-to-failure training or validation engines, $RUL_{i,t}=T_i-t$, where $T_i$ is the engine's final failure cycle. For truncated test engines, the official terminal RUL offset $r_i$ must be included: $RUL_{i,t}=T_i^{obs}-t+r_i$. Using only the observed maximum for the test would incorrectly label its last observation as failure.

| Reference state | RUL (cycles) | Train/validation use |
| --- | --- | --- |
| Healthy | ≥ 100 | Healthy learning reference; negative binary class |
| Transition | 30 < RUL < 100 | Separate intermediate state |
| Critical | ≤ 30 | Positive binary class |

These thresholds are operational proxies for degradation, not known physical fault-onset times.

### Sliding windows

Each sample $X_i\in\mathbb{R}^{50\times19}$ contains 50 cycles from one engine, sorted by cycle, with stride 1. Flattened models see 950 features; LSTMs preserve the sequence axes. The label is the RUL of the last cycle. Train contains 4,690 healthy windows; validation contains 1,104 healthy, 1,366 transition and 620 critical windows. Autoencoders and classical anomaly baselines learn from healthy training windows. The test excludes engines 1, 2, 14, 22, 25, 39 and 85 because their histories are shorter than 50 cycles.

The dashboard additionally splits data at missing cycles and rejects invalid observations rather than fabricate history.

## 6. Anomaly detection models and mathematics

### 6.1 Classical baselines

| Method | Implementation | Motivation |
| --- | --- | --- |
| Mean reconstruction | Mean healthy training window | Tests whether a simple reference already explains degradation |
| PCA reconstruction | 8 principal components, fit on healthy flattened windows | Linear low-dimensional compression baseline |
| Isolation Forest | 200 trees, 256 samples per tree, seed 42 | Nonlinear isolation-based baseline without reconstruction |

PCA reconstructs centered data via projection onto the leading orthogonal directions $W_k$: $\hat{x}=\mu+W_kW_k^T(x-\mu)$. The anomaly score is reconstruction MSE. Isolation Forest isolates unusual samples through random recursive splits; anomalous observations tend to have shorter path lengths. The implementation uses `-score_samples(X)` so larger values consistently mean more anomalous.

### 6.2 Autoencoder architectures

An autoencoder learns an encoder $z=f_\theta(X)$ and decoder $\hat X=g_\phi(z)$ using healthy data. The bottleneck encourages compression of normal behavior. A reconstruction score is

$$s_{MSE}(X)=\frac{1}{50\cdot19}\sum_{t=1}^{50}\sum_{j=1}^{19}(X_{tj}-\hat X_{tj})^2.$$

| Architecture | Encoder / decoder design | Parameters |
| --- | --- | ---: |
| LSTM V1 | LSTM 19→64, linear 64→8; expanded latent repeated across time; decoder LSTM to 19 channels | 29,316 |
| Dense AE | 950→128→32→8, mirrored decoder, ReLU hidden layers | 253,182 |
| LSTM V2 | LSTM encoder to 8; latent initializes decoder hidden/cell states; decoder LSTM with 64 hidden units and output projection | 43,611 |
| VAE | Dense encoder, 8-dimensional mean/log-variance, mirrored decoder | 253,446 |

LSTM is chosen to capture temporal dependencies: its input, forget and output gates control the recurrent memory. In compact form, $c_t=f_t\odot c_{t-1}+i_t\odot\tilde{c}_t$ and $h_t=o_t\odot\tanh(c_t)$. V1 and V2 test alternative decoding strategies; the dense model tests whether explicitly recurrent structure is useful.

The VAE learns a Gaussian approximate posterior $q(z|X)=\mathcal N(\mu,\operatorname{diag}(\sigma^2))$, uses $z=\mu+\sigma\odot\epsilon$ during training and the mean during deterministic inference. Its objective is

$$\mathcal L=\mathrm{MSE}+\beta D_{KL}(q(z|X)\,\|\,\mathcal N(0,I)),\qquad \beta=0.001,$$

$$D_{KL}=-\tfrac12\sum_j(1+\log\sigma_j^2-\mu_j^2-\sigma_j^2).$$

The KL term is also evaluated as a standalone anomaly score. Only one of eight VAE latent dimensions is active under the chosen training-variance rule; this indicates partial latent collapse, a limitation rather than proof of robust multidimensional compression.

### 6.3 Latent and hybrid scoring

Reconstruction quality alone can fail when an autoencoder also reconstructs degraded signals well. The project therefore measures distance in the encoded space. Active dimensions are retained and standardized using healthy training latent vectors. A Ledoit–Wolf shrinkage covariance estimator reduces covariance instability:

$$s_{latent}(X)=\sqrt{(z_s-\mu_s)^T\Sigma_s^{-1}(z_s-\mu_s)}.$$

The hybrid score averages standardized component scores, using MSE and latent distance (plus KL for VAE). Component scalers are fitted on healthy training scores. This makes heterogeneous score magnitudes comparable, but does not guarantee improvement.

Together, three classical scores, three strategies for each of four autoencoders, and one VAE KL score give **16 configurations**. There are not 16 independently trained neural networks.

## 7. Training and model selection

The notebook trains on healthy windows and monitors healthy validation loss. The four neural models use the following shared configuration (VAE adds its KL term):

| Hyperparameter | Value |
| --- | --- |
| Batch size | 64 |
| Maximum epochs | 50 |
| Optimizer / initial learning rate | Adam / 0.001 |
| Early stopping | Patience 10, minimum improvement 0.00001 |
| Scheduler | ReduceLROnPlateau, factor 0.5, patience 5, minimum LR 0.000001 |
| Gradient clipping | Norm 1.0 |
| Latent size | 8 |
| Split / shuffle seed | 42 |

Best validation checkpoints are restored. Learning curves, error distributions, ROC/PR analysis and threshold experiments are recorded in the notebook and CSV histories. For the final common comparison, the anomaly threshold is the 95th percentile of **healthy validation** scores for each configuration:

$$\tau_m=Q_{0.95}(s_m(X_{val,healthy})),\qquad \hat a=\mathbf1[s_m(X)>\tau_m].$$

Threshold experiments in earlier phases are exploratory; the final P95 values are frozen before independent testing. Anomaly detection is evaluated on Healthy vs Critical windows; Transition alerts are reported separately.

**Validation-selected overall model:** Isolation Forest. **Validation-selected autoencoder detector:** LSTM V1 with latent Mahalanobis scoring. The latter is the dashboard default because the research focuses on autoencoders. Test results are not used to change model selection or thresholds.

## 8. Clustering and health-state interpretation

Six representations are compared: raw flattened windows (650 nonconstant dimensions), PCA (8), Dense AE (8), LSTM V1 (8), LSTM V2 (8), and VAE (1 active dimension). The clustering PCA is a separate model from the anomaly reconstruction PCA. Representation scalers and masks are fitted/selected using training data. Clustering uses all training windows, not only healthy ones.

**K-Means** minimizes within-cluster squared distance:

$$J=\sum_i\|z_i-c_{a_i}\|^2.$$

The notebook searches $K=2,3,4,5,6$ using training silhouette, then also evaluates a fixed $K=3$ for health-state interpretation. Training-selected optimal K is 2 for all representations except LSTM V2 (5). K-Means uses 10 initializations and at most 300 iterations.

**Fuzzy C-Means (FCM)** minimizes

$$J_m=\sum_i\sum_{k=1}^{K}u_{ik}^{m}\|z_i-c_k\|^2,\qquad \sum_k u_{ik}=1.$$

Here $K=3$, fuzzifier $m=2$, three initializations, maximum 150 iterations and tolerance $10^{-5}$. FCM expresses graded membership; hard cluster assignment is the maximum-membership cluster. Membership degrees are **not calibrated probabilities**. PCA + FCM converged to an approximately uniform membership solution (FPC near 1/3), so it is excluded from the 11 valid three-state configurations.

Cluster centers are fitted without RUL as an input. Clusters are interpreted by sorting their **training-set median RUL**: lowest = Critical, middle = Transition, highest = Healthy. The mapping is frozen for validation, test and deployment. This is a label-assisted interpretation and the upstream autoencoders use healthy RUL selection; the complete pipeline should not be called strictly unsupervised.

Silhouette, Davies–Bouldin, Calinski–Harabasz and fuzzy partition coefficient measure geometry; ARI, NMI, accuracy, balanced accuracy, macro F1 and critical recall measure agreement with reference states. Good geometric separation need not imply good degradation-state agreement.

## 9. Independent evaluation and results

All numbers in this README are taken from the frozen Phase 09 CSV exports (rounded to four decimal places), not from the older hardcoded executive-summary plots at the end of the notebook.

### 9.1 Evaluation protocol

- The methodological audit recorded 36 passed checks covering engine separation, scaling, feature order, RUL alignment, window integrity and frozen artifacts. The earlier feature-selection limitation remains open.
- Test inference is performed without refitting, threshold recalibration or new hyperparameter selection.
- Test reference distribution: 5,150 Healthy, 2,773 Transition and 332 Critical windows. The binary test evaluation therefore contains 5,482 windows, and the validation binary evaluation contains 1,724.
- Last-window evaluation uses one final complete window per covered engine: 28 Healthy, 40 Transition and 25 Critical. The binary engine evaluation therefore uses 53 engines. Clustering includes all 93 covered engines.
- ROC-AUC measures ranking, AP summarizes precision–recall behavior, and F1 is $2PR/(P+R)$ at the frozen threshold. FPR is $FP/(FP+TN)$. Macro F1 averages the classwise F1 scores equally. Overlapping windows are correlated, so window metrics do not represent thousands of independent engines.

### 9.2 Anomaly detection — all 16 configurations

| Configuration | Val. AUC | Test window AUC | Test window AP | Test window F1 | Test engine AUC | Test engine F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Isolation Forest | 0.9953 | 0.9712 | 0.8289 | 0.6434 | 0.9771 | 0.9200 |
| LSTM V1 - Latent | 0.9937 | 0.9864 | 0.8567 | 0.7367 | 0.9843 | 0.9412 |
| LSTM V2 - Latent | 0.9904 | 0.9617 | 0.7894 | 0.6481 | 0.9600 | 0.9167 |
| VAE - KL | 0.9766 | 0.8919 | 0.7173 | 0.6725 | 0.8700 | 0.8095 |
| LSTM V1 - Hybrid | 0.9755 | 0.9650 | 0.6255 | 0.6463 | 0.9557 | 0.8261 |
| VAE - Latent | 0.9703 | 0.8739 | 0.7007 | 0.6686 | 0.8514 | 0.8095 |
| VAE - Hybrid | 0.9690 | 0.8963 | 0.6475 | 0.5736 | 0.9071 | 0.7143 |
| LSTM V2 - Hybrid | 0.9673 | 0.9299 | 0.5315 | 0.5400 | 0.9443 | 0.7727 |
| Mean Reconstruction | 0.9600 | 0.8919 | 0.5628 | 0.5067 | 0.9129 | 0.6829 |
| Dense AE - Latent | 0.9458 | 0.8767 | 0.4887 | 0.4530 | 0.9400 | 0.7500 |
| Dense AE - Hybrid | 0.9146 | 0.8381 | 0.3203 | 0.2984 | 0.9200 | 0.5946 |
| VAE - MSE | 0.8215 | 0.7408 | 0.1068 | 0.0396 | 0.8357 | 0.2000 |
| Dense AE - MSE | 0.8179 | 0.7233 | 0.1020 | 0.0499 | 0.8214 | 0.2581 |
| LSTM V1 - MSE | 0.7363 | 0.6569 | 0.0770 | 0.0000 | 0.7843 | 0.0000 |
| LSTM V2 - MSE | 0.6714 | 0.6026 | 0.0678 | 0.0000 | 0.7429 | 0.0000 |
| PCA Reconstruction | 0.5028 | 0.5347 | 0.0589 | 0.0000 | 0.6571 | 0.0000 |

**Interpretation:** Isolation Forest leads validation ROC-AUC (0.9953), while LSTM V1 latent has the highest observed independent test window ROC-AUC (0.9864), AP (0.8567) and F1 (0.7367). Its final-window engine F1 reaches 0.9412. These are different evaluation populations and must not be conflated. LSTM V1 latent detects 24 of 25 Critical engines and incorrectly alerts 2 of 28 Healthy engines (last-window binary evaluation). Its window confusion matrix is `[[4995,155],[48,284]]` and last-window matrix is `[[26,2],[1,24]]` (rows actual, columns predicted, order Healthy/Critical).

The strong mean-template and Isolation Forest baselines show why comparisons are necessary. MSE-based LSTMs miss all critical test windows at their frozen thresholds; lower reconstruction loss is not equivalent to better detection. Latent Mahalanobis scores capture useful departures that reconstruction errors may miss. Hybrid averaging does not consistently outperform latent-only scoring. Lower critical prevalence in test also affects AP and F1, so metric changes are not attributable only to model generalization.

### 9.3 Health-state clustering — all 11 configurations

| Configuration | Val. silhouette | Test silhouette | Val. macro F1 | Test window macro F1 | Test engine macro F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Raw - K-Means | 0.1920 | 0.1487 | 0.6659 | 0.5680 | 0.6002 |
| PCA - K-Means | 0.1791 | 0.1365 | 0.6441 | 0.5324 | 0.6478 |
| VAE - Fuzzy C-Means | 0.5823 | 0.5563 | 0.6260 | 0.5074 | 0.6146 |
| VAE - K-Means | 0.5820 | 0.5558 | 0.6229 | 0.5051 | 0.6146 |
| Dense AE - Fuzzy C-Means | 0.5075 | 0.4975 | 0.5939 | 0.4519 | 0.5531 |
| Dense AE - K-Means | 0.5082 | 0.4986 | 0.5878 | 0.4489 | 0.5430 |
| LSTM V2 - K-Means | 0.3861 | 0.3817 | 0.5857 | 0.4658 | 0.5327 |
| Raw - Fuzzy C-Means | 0.1331 | 0.1088 | 0.5709 | 0.4588 | 0.5500 |
| LSTM V2 - Fuzzy C-Means | 0.3887 | 0.3837 | 0.5700 | 0.4477 | 0.5095 |
| LSTM V1 - Fuzzy C-Means | 0.4301 | 0.4073 | 0.5619 | 0.4242 | 0.5345 |
| LSTM V1 - K-Means | 0.4278 | 0.4110 | 0.5560 | 0.4146 | 0.5219 |

**Interpretation:** VAE + FCM gives the strongest fixed-K=3 geometric separation on validation and test, but Raw + K-Means is the validation-selected model for health-state agreement (macro F1 0.6659) and remains the strongest observed test window macro F1 (0.5680). PCA + K-Means achieves the best observed last-window macro F1 (0.6478) and detects all 25 Critical last-window engines under its three-class mapping. These observations do not trigger test-based model reselection. The results demonstrate that cleanly separated clusters may not align with the RUL-defined health states.

### 9.4 Saved results

The [`results/independent_test/`](results/independent_test/) directory contains 13 files:

- `final_anomaly_comparison.csv` and `final_clustering_comparison.csv`: validation vs test window vs test engine comparisons.
- `anomaly_window_results.csv`, `anomaly_engine_results.csv`, `clustering_window_results.csv`, `clustering_engine_results.csv`: detailed metrics.
- `test_predictions.csv`: 8,255 individual window scores, alerts and cluster-state predictions.
- `confusion_matrices.json`: binary and three-class confusion matrices at both levels.
- `clustering_rul_profiles.csv`, `optimal_kmeans_results.csv`, `test_health_distribution.csv`: supplementary analysis.
- `methodology_audit.csv` and `experiment_summary.json`: audit, frozen thresholds, selected configurations and experiment metadata.

## 10. Explainable AI

The validation study focuses on the LSTM V1 latent detector. Two complementary explanations are implemented:

**Reconstruction diagnostics.** The squared residual $e_{tj}=(x_{tj}-\hat{x}_{tj})^2$ is analyzed by sensor and time. Averaging along the time axis gives a per-sensor reconstruction error. Healthy, Transition and Critical distributions are compared, and four representative cases (true negative, true positive, false positive, false negative) are visualized. `s9`, `s11` and `s14` show the largest increases in critical-state reconstruction error, while `s6` has a much larger healthy-state error. Residuals do not directly attribute the latent Mahalanobis score.

**Grouped temporal Permutation Feature Importance (PFI).** Each sensor's complete 50-cycle trajectory is shuffled across validation windows while preserving its internal time order. Other sensors are unchanged. The frozen latent detector is evaluated on 1,724 Healthy/Critical windows, with five repeats per sensor (95 experiments):

$$I_j=\mathrm{AUC}_{original}-\mathbb E_{\pi}[\mathrm{AUC}_{permuted,j}].$$

| Sensor | Mean AUC drop | Repeat SD | Permuted AUC | Mean AP drop |
| --- | ---: | ---: | ---: | ---: |
| s20 | 0.0266 | 0.0022 | 0.9670 | 0.0647 |
| s14 | 0.0197 | 0.0016 | 0.9740 | 0.0779 |
| s9 | 0.0171 | 0.0025 | 0.9765 | 0.0507 |
| s7 | 0.0101 | 0.0014 | 0.9835 | 0.0220 |
| s12 | 0.0086 | 0.0010 | 0.9851 | 0.0102 |

Baseline validation ROC-AUC is 0.993659. `s20` has the highest AUC importance, `s14` the highest AP importance, and the six constant sensors have zero permutation importance. Permuting `s6` slightly improves AUC; this suggests a sensitivity worth investigating, not evidence that removal or retraining would improve deployment. PFI can break physical correlations and is not a causal or individual attribution. Repeat SD describes permutation variability, not independent-engine confidence intervals.

All eight XAI artifacts are in [`results/explainable_ai/`](results/explainable_ai/): `sensor_reconstruction_errors.csv`, `representative_sequences.csv`, `permutation_importance.csv`, `permutation_repeats.csv`, `sensor_importance_comparison.csv`, `reconstruction_errors.npz`, `representative_examples.npz`, `xai_summary.json`. SHAP was deliberately deferred and is not implemented.

## 11. Streamlit dashboard

The current [application](app.py), **Turbofan Intelligence**, replaces the original dashboard's on-the-fly PCA fitting with deployment of the exact trained artifacts. It offers six pages with a dark visual theme:

![Fleet overview showing 93 of 100 test engines covered, 33 latest-window alerts and 8,255 analyzed windows](docs/screenshots/fleet-overview.png)

| Page | Functionality | Screenshot |
| --- | --- | --- |
| Overview | Fleet coverage, last-window alerts, predicted health-state counts and CSV export | [Fleet overview](docs/screenshots/fleet-overview.png) |
| Anomaly Detection | Select any of 16 frozen scores, engine and window; view history, score, threshold and alert | [Engine score and threshold](docs/screenshots/anomaly-detection.png) |
| Clustering | Select any of 11 three-state configurations, visualize representations, cluster assignments and FCM memberships | [Health-state clusters](docs/screenshots/health-state-clustering.png) |
| Explainable AI | Saved global PFI and validation case heatmaps; live LSTM V1 reconstruction diagnostics for selected window | [Sensor importance](docs/screenshots/sensor-importance.png) · [Live diagnostics](docs/screenshots/live-reconstruction.png) · [Sensor reconstruction](docs/screenshots/sensor-reconstruction.png) |
| Model Performance | Saved validation/test comparisons, metric selectors, confusion matrices and evaluation export | [Benchmark results and confusion matrix](docs/screenshots/model-performance.png) |
| Data Explorer | Uploaded or built-in data quality, summary statistics and sensor trends | [Data quality and sensor trends](docs/screenshots/data-explorer.png) |

### Input modes

The sidebar supports `NASA test FD001` (default), `NASA validation FD001`, `NASA train FD001`, and `Upload FD001-like file`. Built-in validation is filtered to saved validation IDs. For arbitrary uploads, the app does not assume ground-truth RUL.

Input requirements: headerless whitespace-separated TXT or comma-separated numeric CSV (optional canonical 26-column header), same sensor definitions and units, positive integer ID/cycle, no duplicate ID/cycle pairs or nonfinite values, at least 50 contiguous cycles per eligible engine, and at most 30,000 rows per analysis. The parser sorts rows by engine and cycle. It cannot establish physical compatibility from numeric schema alone.

### What happens on upload?

```mermaid
flowchart LR
    A[Upload TXT or CSV] --> B[Validate and sort]
    B --> C[Frozen scaler and windows]
    C --> D[Frozen anomaly models]
    C --> E[Frozen cluster models]
    D --> F[New alerts and scores]
    E --> G[New health-state estimates]
    F --> H[Dashboard and CSV download]
    G --> H
```

`src/model_loader.py` loads trusted local artifacts once through Streamlit resource caching. `src/preprocessing.py` prepares contiguous windows; `src/inference.py` generates scores and clustering outputs in batches; `src/explainability.py` computes reconstruction diagnostics. Streamlit caches data-dependent inference separately. The alert threshold uses the selected model's original score scale; cluster health is a separate output and can disagree with an alert. No-alert status is not proof of normal operation.

New uploads generate new predictions but **do not train, overwrite or persist new models**. Results can be downloaded as CSV; benchmark metrics and global PFI are saved historical results, not newly calculated upload performance. The uploaded file is not automatically saved as a permanent training dataset. Automatic retraining, new evaluation labels, versioned model storage and a training interface are future extensions, not current features.

## 12. Repository structure

```text
project-root/
├── app.py                         # Streamlit entry point
├── README.md                      # This documentation
├── requirements.txt               # Deployment dependencies
├── check_models.py                 # Artifact loading and reference-window test
├── verify_phase11.py              # Full FD001 backend regression test
├── test_dashboard.py              # Streamlit AppTest smoke tests
├── VERIFICATION.txt               # Recorded backend verification output
├── .streamlit/
│   └── config.toml                 # Dashboard theme
├── CMAPSSData/
│   ├── train_FD001.txt
│   ├── test_FD001.txt
│   ├── RUL_FD001.txt
│   └── readme.txt
├── notebooks/
│   └── 1- EDA_and_Cleaning.ipynb    # Research Phases 01–10
├── src/
│   ├── __init__.py
│   ├── architectures.py           # Four PyTorch network definitions
│   ├── model_loader.py             # Frozen artifact loading and consistency checks
│   ├── preprocessing.py           # Input validation, scaling and windows
│   ├── inference.py               # 16 anomaly scores and 11 clustering predictions
│   └── explainability.py          # LSTM reconstruction residuals
├── models/
│   ├── validation_bundle/          # Final network weights, baselines, scaler, thresholds
│   ├── clustering_bundle/          # Cluster centers, transformations, mappings, results
│   ├── lstm_autoencoder_v1/         # Earlier Phase 05 artifacts
│   └── baselines/                  # Earlier Phase 06 artifacts
└── results/
    ├── independent_test/           # Phase 09: metrics, predictions and audit
    └── explainable_ai/              # Phase 10: PFI, residuals and example windows
```

The final bundles, not the earlier experimental checkpoints, are used by the application. PyTorch `.pth` files hold model state dictionaries; `.pkl` files hold trusted scikit-learn/NumPy objects; `.json` holds configuration and thresholds; `.csv` and `.npz` store tabular and numerical results. Never deserialize untrusted uploaded pickle/joblib files.

## 13. Installation and deployment

### 13.1 Prerequisites

Python 3.9 was used for the original experiments. The recorded core library versions are PyTorch 2.8.0, NumPy 2.0.2, pandas 2.3.3 and scikit-learn 1.6.1; these are pinned in `requirements.txt`. Other runtime dependencies are Streamlit, SciPy, Matplotlib, Seaborn and joblib. For a new installation, check wheel availability for your platform/Python architecture; reusing the original tested environment is preferable.

Extract the complete archive to a folder and open a terminal in the directory containing `app.py`, `models/`, `results/` and `CMAPSSData/`. Preserve the nested structure. If using GitHub, clone the actual repository once it has been published, then enter its root.

```bash
# macOS / Linux, using an available Python 3.9 interpreter
python3.9 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows, create the environment with `py -3.9 -m venv .venv` and activate with `.venv\Scripts\activate` in Command Prompt (or `.venv\Scripts\Activate.ps1` in PowerShell). On the original Mac, the previously working virtual environment can be activated instead of creating another one.

### 13.2 Verify before running

```bash
python check_models.py
python verify_phase11.py
python test_dashboard.py
```

Expected final lines:

```text
PHASE 11.1 MODEL LOADING CHECKS PASSED
ALL BACKEND REGRESSION CHECKS PASSED
ALL STREAMLIT PAGE CHECKS PASSED
```

### 13.3 Start the application

```bash
python -m streamlit run app.py
```

Open the localhost URL printed in the terminal (normally `http://localhost:8501`). Use `Ctrl+C` to stop the server. For another port:

```bash
python -m streamlit run app.py --server.port 8502
```

Select the built-in NASA test source first. The expected overview is 93/100 eligible engines and 8,255 complete windows. Seven short engines are correctly excluded. Try switching models, selecting a window, comparing clustering configurations and exporting a report. The Streamlit theme is defined in `.streamlit/config.toml`.

### 13.4 Deployment beyond localhost (optional)

The project is designed for local deployment and has not been demonstrated as a public production service. To deploy on a Streamlit-compatible host, upload the repository including required local artifacts and FD001 data (subject to dataset redistribution terms), select `app.py` as the entry point, configure a compatible Python environment, install requirements, and rerun smoke tests. Check storage, CPU/memory limits and file-upload policy. Do not expose a research prototype as a validated aircraft-maintenance system. No public deployment URL is claimed.

## 14. Reproducibility and verification

### 14.1 Rerunning the notebook

Use the original environment or install the notebook-only dependencies, which are **not listed in the deployment requirements**:

```bash
python -m pip install "statsmodels==0.14.4" "notebook>=7,<8" ipykernel
cd notebooks
python -m jupyter notebook
```

Open `1- EDA_and_Cleaning.ipynb` using the correct kernel. Before executing Phase 04 or running all cells, add this initialization at the top of the notebook:

```python
from pathlib import Path
DATA_DIR = (Path.cwd().parent / 'CMAPSSData').resolve()
assert (DATA_DIR / 'train_FD001.txt').is_file(), DATA_DIR
```

This assumes the notebook kernel starts in `notebooks/`, which also makes its existing `../CMAPSSData/...` paths valid. The delivered notebook references `DATA_DIR` but has no saved assignment to it. Without this fix, a fresh kernel may raise `NameError`. Run cells in order on a separate working copy if you want to retrain: cells write model and result artifacts. The notebook has saved outputs; deployment does not require retraining or fixing the notebook to run.

For a fresh scientific rerun, record library versions and hardware, retain engine split IDs and verify frozen results. Numerical differences may arise across hardware or package versions. The last notebook executive-summary plots still contain old hardcoded numbers (including ROC-AUC 0.6915 and sensor ranking s14/s9/s11); replace or remove those visualizations before a committee presentation. This README and the live performance page use final CSV artifacts instead. The supplied notebook has not been edited by this README.

### 14.2 Verification scripts

| Script | What it verifies |
| --- | --- |
| `check_models.py` | Strict loading of all four architectures, feature order, score consistency and four saved XAI reference windows |
| `verify_phase11.py` | All 16 score arrays against saved test predictions (numerical tolerance); exact binary alerts and 11 clustering-state arrays; XAI reconstruction; malformed, short and gapped input |
| `test_dashboard.py` | Six Streamlit pages, anomaly-model switch, fuzzy-clustering switch and default coverage |

The included `VERIFICATION.txt` records the backend checks passing on all 8,255 test windows and syntax compilation. The build log explicitly marks UI runtime untested in that build environment; the project owner later reported all eight local Streamlit checks passed on their Mac. This does not certify every browser, uploaded dataset, library version or production environment.

Score comparison uses `rtol=2e-4`, `atol=2e-5` (hybrid `atol=2e-4`) to allow small platform-dependent floating-point differences. Alerts and cluster-state assignments are tested for exact agreement. If a compatibility warning appears, use the recorded training versions rather than blindly updating packages.

### 14.3 Troubleshooting

| Symptom | Action |
| --- | --- |
| Missing `models/validation_bundle/config.json` | Check you extracted the entire archive and that `models/` is alongside `app.py`. |
| `No module named streamlit` | Activate the correct environment and install requirements. |
| Seven engines have no complete window | Expected on official test FD001; do not pad or shorten the model input. |
| `use_container_width` deprecation warning | Current code uses the older API for some tables; on a modern compatible Streamlit release migrate these table calls to `width="stretch"` and rerun AppTest. |
| Notebook `DATA_DIR` undefined | Add the initialization above and check kernel working directory. |
| Uploaded file gives no predictions | Check 26-column schema, finite values and at least 50 contiguous cycles for an engine. |

## 15. Limitations and future work

- FD001 is a simulated, single-condition benchmark. Generalization to FD002–FD004, other equipment, changing environments and actual aircraft requires new evidence.
- The RUL reference states are heuristic proxies, not physical diagnoses; no calibrated confidence, numerical RUL forecasting or maintenance deadlines are implemented.
- The 50-cycle requirement excludes seven short test trajectories. Sliding windows are highly dependent. Future uncertainty estimation should resample by engine rather than by window.
- Initial exploratory feature selection precedes the split. A stricter ablation should perform feature selection on the training partition only and examine s6, constant features and alternative window lengths.
- PCA + FCM degeneracy and VAE partial latent collapse limit the representational conclusions. Explore alternative latent regularization and clustering methods.
- Thresholds calibrated on healthy validation data may drift under new operating conditions. Calibration and model selection should remain separate from independent testing.
- Residuals and global permutation importance describe model behavior, not physical causes. Local grouped SHAP, uncertainty estimates and robustness checks are future work.
- A future Model Training Studio could accept matched train/test/RUL files, split by engine, fit preprocessing and models, calibrate thresholds, generate evaluation/XAI results and save new versioned bundles without overwriting FD001. The current dashboard does not do this.

## 16. References

**Dataset source**: NASA C-MAPSS Turbofan Engine Degradation Simulation Data Set. The included [`CMAPSSData/readme.txt`](CMAPSSData/readme.txt) cites A. Saxena, K. Goebel, D. Simon and N. Eklund, “Damage Propagation Modeling for Aircraft Engine Run-to-Failure Simulation,” Proceedings of the International Conference on Prognostics and Health Management (PHM08), Denver, 2008.

**Methodological background** (standard references for the methods implemented):

- Hochreiter, S. and Schmidhuber, J. (1997). *Long Short-Term Memory*. Neural Computation, 9(8), 1735–1780.
- Liu, F. T., Ting, K. M. and Zhou, Z.-H. (2008). *Isolation Forest*. IEEE ICDM.
- Kingma, D. P. and Welling, M. (2014). *Auto-Encoding Variational Bayes*. ICLR.
- Ledoit, O. and Wolf, M. (2004). *A well-conditioned estimator for large-dimensional covariance matrices*. Journal of Multivariate Analysis, 88(2), 365–411.
- Bezdek, J. C. (1981). *Pattern Recognition with Fuzzy Objective Function Algorithms*. Plenum Press.
- Rousseeuw, P. J. (1987). *Silhouettes: A graphical aid to the interpretation and validation of cluster analysis*. Journal of Computational and Applied Mathematics, 20, 53–65.

**Project evidence:** notebook and the saved configuration, experiment and verification files linked throughout this README.

## License

The original project code and its documentation are licensed under the [MIT License](LICENSE). This includes the Streamlit app, Python modules, verification scripts and original notebook code.

The NASA C-MAPSS data in [`CMAPSSData/`](CMAPSSData/) are not covered by this license; see the [dataset description and citation](CMAPSSData/readme.txt). Third-party libraries retain their own licenses.

---

**Project status:** research pipeline completed through independent evaluation, explainability and local dashboard deployment; further cross-dataset validation and automated retraining are proposed extensions.
