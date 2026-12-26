# SECOM Semiconductor Yield Prediction

A PyTorch implementation of supervised metric learning for semiconductor manufacturing fault detection using the SECOM dataset. The model learns an embedding in which passing chips are close to passing reference samples, while failing chips are encouraged to lie farther away.

## Methodology

1. **Preprocessing:** Remove constant sensors and sensors with more than 25% missing training values. Apply mean imputation and standardization. The network scaler is fitted on passing training samples only.
2. **Feature selection:** Apply pivoted QR decomposition to remove redundant sensors, followed by greedy joint mutual information (JMI) selection using quartile-discretized sensor values. All preprocessing and feature selection are fitted within each training fold.
3. **Metric learning:** Train a shared residual gated linear unit (GLU) encoder using passing and failing queries against passing training references.
4. **Anomaly scoring:** Compute the mean Euclidean distance to the closest 10% of passing reference embeddings. Exclude the matching reference when scoring a passing training query.
5. **Classification:** Classify a sample as failing when its anomaly score exceeds the 80th percentile of passing validation scores.

## Model architecture

| Layer | Output dimension |
| --- | ---: |
| Input | 20 (configurable) |
| Linear | 64 |
| GLU | 32 |
| Residual GLU block | 32 |
| Linear | 8 |
| Tanh | 8 |

The residual block contains two linear projections from 32 to 64 dimensions, each followed by a GLU that reduces the representation to 32 dimensions. The original input is added to the block output.

The same encoder is used for queries and references. The network produces an eight-dimensional embedding rather than a direct classification probability.

## Training and evaluation

The class-balanced margin loss is defined as:

$$
\mathcal{L}=\frac{1}{2}\left[\mathop{\text{mean}}(s_{pass}^2)+[\mathop{\text{mean}}(\max(0,m-s_{fail})^2)\right]
$$

Here, $s$ is the anomaly score and $m=1.0$ is the margin. Passing samples are encouraged to remain close to their references, while failing samples are penalized when their scores fall below the margin. Reference embeddings are recomputed at every optimizer update.

Evaluation uses shuffled, stratified 10-fold cross-validation, with 20% of each outer training partition reserved for validation. A fresh model is trained for each fold. Early stopping and threshold selection use the validation partition; the outer test partition is reserved for evaluation.

Reported metrics include balanced error rate (BER), ROC AUC, and the pooled out-of-fold confusion matrix. BER is expressed as a percentage and equals the mean of the false positive and false negative rates.

## Default configuration

| Parameter | Value |
| --- | ---: |
| Selected sensors | 20 |
| Batch size | 64 |
| Updates per epoch | 20 |
| Maximum epochs | 500 |
| Early stopping patience | 35 |
| Optimizer | AdamW |
| Learning rate | 0.001 |
| Weight decay | 0.01 |
| Margin | 1.0 |
| QR tolerance | 0.1 |
| Closest reference fraction | 10% |
| Validation threshold percentile | 80 |
| Random seed (data splitting) | 42 |
| Device | CPU |

The default configuration metrics are:

| Metric | BER | AUC | TN | TP | FN | TP |
| --- | --- | --- | --- | --- | --- | ---: |
| Value | 0.294 | 0.740 | 1164 | 299 | 40 | 64 |

The proposed Siamese Residual GLU network, using 20 QR-JMI-selected features, achieved a balanced error rate of 29.4% ± 7.16% under stratified 10-fold cross-validation, with a pooled ROC AUC of 0.7398.
All metrics are for out of fold predictions.

## Installation and usage

Core dependencies:

```bash
python -m pip install numpy pandas torch scipy scikit-learn threadpoolctl ipykernel
```

Download the [SECOM dataset from the UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/179/secom) and place `secom.data` and `secom_labels.data` in a `data` directory. 

Set `RUN_SWEEP = True` to evaluate sensor counts from 10 to 50 in increments of 5.

## Outputs

Results are saved under `secom_results/glu_jmi/<feature_count>/`:

| File | Contents |
| --- | --- |
| `predictions.csv` | Out-of-fold labels, anomaly scores, thresholds and predictions |
| `history.csv` | Training and validation loss per fold and epoch |
| `sensors.csv` | Selected sensor indices for each fold |
| `metrics.csv` | BER, AUC and confusion matrix counts |

A feature-count sweep additionally writes `summary.csv` to `secom_results/glu_jmi/`.

## Dataset reference

[SECOM, UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/179/secom).
