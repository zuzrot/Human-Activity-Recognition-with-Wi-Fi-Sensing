# CARE-BED: Wi-Fi CSI-Based Bedside Activity Recognition

## Overview

CARE-BED (**CSI-based Activity Recognition for Elderly–Bedside Event Detection**) is a low-cost, privacy-preserving system for real-time bedside activity recognition using Wi-Fi Channel State Information (CSI) acquired with ESP32 devices. The evaluation is a target-specific, single-participant, single-room feasibility study. Nighttime monitoring of older adults is the intended application; recognition performance in older-adult populations, during uninterrupted overnight operation, or across unseen users and rooms has not been established.

This repository accompanies the manuscript:

**“A Low-Cost Wireless Channel State Information System for Real-Time Bedside Activity Recognition: A Feasibility Study”**

The system integrates:

- ESP32-based CSI acquisition and frame validation;
- amplitude extraction, Hampel filtering and Savitzky–Golay smoothing;
- subcarrier selection, temporal segmentation and feature standardization;
- bidirectional long short-term memory (BiLSTM) classification;
- recording-disjoint offline evaluation, controlled ablation studies and comparative classifier evaluation;
- continuous real-time activity recognition.

CARE-BED classifies four predefined conditions within the monitored bedside area:

- `inactivity` — the monitored TX–RX sensing region is unoccupied;
- `lying down` — a maintained lying posture in bed, not the movement of lying down;
- `sitting up` — a maintained upright seated posture in bed, not the movement of sitting up;
- `fidgeting` — irregular low-amplitude body movements while lying in bed.

Walking, complete bed-exit events, falls and room-scale mobility are outside the current classification scope. The live evaluation assessed separately established conditions rather than uninterrupted activity transitions. The current classifier does not reliably distinguish maintained lying and seated postures. Occupancy recognition results do not establish the reliability of bed-exit detection or caregiver alerting.

---

## Repository Structure

```text
Human-Activity-Recognition-with-Wi-Fi-Sensing/
│
├── README.md
├── data_collection/
│   ├── check_csi_serial.py
│   └── collecting_data_sessions.py
├── datasets/
│   ├── ConfigurationA_dataset.zip
│   └── ConfigurationB_dataset.zip
├── notebooks/
│   ├── Models_analysis.ipynb
│   ├── CARE_BED_FINAL_A13_B12_W20_HSG_25fold_LORO.ipynb
│   ├── CARE_BED_A13_B12_filter_ablation_W20_recording_disjoint_5fold.ipynb
│   ├── CARE_BED_A13_B12_window_ablation_W10_W20_W40_HSG_5fold.ipynb
│   ├── CARE_BED_A13_B12_W20_HSG_architecture_comparison_final_version.ipynb
│   ├── CARE_BED_architecture_results_isolated.zip
│   ├── CARE_BED_ConfigurationA_timestamp_audit.py
│   └── CARE_BED_ConfigurationA_timing_by_unit.csv
└── realtime/
    ├── CARE_BED_W20_HSG_single_recording_disjoint_live_model.ipynb
    └── carebed_continuous_live_github.py
```

### File Description

#### `data_collection/`

- **`check_csi_serial.py`** — performs a short serial-stream test before data collection and displays the first received CSI lines.
- **`collecting_data_sessions.py`** — collects separate CSI recording sessions and stores raw CSI data, host-side timing information and recording metadata.

#### `datasets/`

- **`ConfigurationA_dataset.zip`** — archival Configuration A CSI data, including four activity-specific CSV files.
- **`ConfigurationB_dataset.zip`** — published Configuration B CSI dataset. The evaluation uses sessions `s01`–`s03` per activity.

#### `notebooks/`

- **`Models_analysis.ipynb`** — historical exploratory model-family experiments on a different dataset and under a different evaluation protocol; retained for development provenance, not used for the reported classifier comparison.
- **`CARE_BED_FINAL_A13_B12_W20_HSG_25fold_LORO.ipynb`** — principal offline evaluation using 25-fold recording-disjoint leave-one-recording-out validation.
- **`CARE_BED_A13_B12_filter_ablation_W20_recording_disjoint_5fold.ipynb`** — fixed five-fold recording-disjoint preprocessing-filter ablation.
- **`CARE_BED_A13_B12_window_ablation_W10_W20_W40_HSG_5fold.ipynb`** — fixed five-fold recording-disjoint temporal-window ablation.
- **`CARE_BED_A13_B12_W20_HSG_architecture_comparison_final_version.ipynb`** — comparative evaluation of 11 classifiers on the CARE-BED dataset, corresponding to Appendix A of the manuscript.
- **`CARE_BED_architecture_results_isolated.zip`** — exported results of the classifier comparison, including per-fit metrics, predictions, recording and fold manifests, summary tables, timing data, plots and result checkpoints.
- **`CARE_BED_ConfigurationA_timestamp_audit.py`** — reproduces the archival Configuration A frame-rate and 20-frame elapsed-time calculations from ESP32 timestamps, including 32-bit timestamp wraparound.
- **`CARE_BED_ConfigurationA_timing_by_unit.csv`** — unit-level timing statistics produced by the timestamp audit.

#### `realtime/`

- **`CARE_BED_W20_HSG_single_recording_disjoint_live_model.ipynb`** — trains and evaluates the single recording-disjoint deployment model subsequently used for real-time inference.
- **`carebed_continuous_live_github.py`** — continuous CARE-BED real-time inference pipeline using the frozen deployment model.

---

## Dataset

The CARE-BED dataset comprises:

- **25 recording-level evaluation units** (13 reconstructed from Configuration A and 12 separately recorded Configuration B units);
- **27,883 valid CSI frames**;
- **4 activity classes**;
- **2 measurement configurations in one residential room**;
- **one adult participant who was not an older adult**, performing the occupied activity conditions.

### Configuration A

Configuration A contains **13 reconstructed recording-level units and 12,026 valid CSI frames**: four units of `inactivity` and three each of `lying down`, `sitting up` and `fidgeting`.

The archival CSI data were preserved in four activity-specific merged CSV files. The 13 recording-level units were reconstructed using discontinuities in the preserved ESP32 timestamps; explicit row-index boundaries are provided in the 25-fold LORO notebook. Preprocessing and window extraction are performed separately for each reconstructed unit, with no classifier input crossing a unit boundary.

Acquisition used Windows Subsystem for Linux 2 (WSL2) running Ubuntu, with the ESP32 USB interface forwarded using `usbipd-win`. The serial rate was **115200 bps**.

Retrospective analysis of local ESP32 timestamps yielded an effective rate of approximately **1.92 valid CSI frames/s**, computed from 12,026 frames divided by the sum of first-to-last-frame elapsed intervals across the 13 reconstructed units. Frame arrivals were nonuniform, including short bursts separated by multi-second gaps.

For the generated 20-frame windows (stride 5), the **median elapsed time from the first to the twentieth frame was approximately 10.47 s**. These values describe the archived recordings rather than a controlled measurement of sustained receiver throughput. The available data do not establish the technical cause of the gaps. The calculation is reproducible using `notebooks/CARE_BED_ConfigurationA_timestamp_audit.py`.

### Configuration B

Configuration B contributes **12 recordings and 15,857 valid CSI frames**, comprising three sessions per activity (`s01`, `s02`, `s03`), selected from the original session archive.

The acquisition order was rotated across these three series:

- **s01:** `inactivity` → `lying down` → `sitting up` → `fidgeting`
- **s02:** `lying down` → `sitting up` → `fidgeting` → `inactivity`
- **s03:** `sitting up` → `fidgeting` → `inactivity` → `lying down`

This ordering does not establish independence from session-specific CSI drift, acquisition-order effects or other label-correlated conditions.

Acquisition was performed directly under Windows 11 using `pySerial` at **921600 bps**. The effective accepted-frame rate was approximately **10.95 Hz**, estimated from the number of accepted CSI frames and host-measured recording duration. The ESP32 packet transmission rate was configured to 100 Hz.

At this effective rate, collecting 20 valid frames corresponds to a **nominal buffer-filling time of approximately 1.83 s**; this is a rate-based estimate, not a directly measured first-to-last-frame interval.

**Only Configuration B was used for the 80-trial real-time evaluation.** Reproducing the geometry of the archival Configuration A setup would not guarantee equivalent CSI propagation conditions. Both configurations are included in the offline evaluation.

---

## Hardware Setup

CARE-BED uses two ESP32 nodes forming a Wi-Fi sensing link:

- one ESP32 operates as the transmitter (TX) and access point;
- one ESP32 operates as the receiver (RX) collecting CSI;
- the RX node is connected to the host computer through USB.

In both measurement configurations, the TX–RX distance was approximately **3 m**, device height was approximately **0.35 m** above the floor, the devices operated with line-of-sight (LoS), and the monitored bed area was positioned within the TX–RX sensing path. The overall TX–RX and bed geometry was preserved between configurations, while the surrounding furniture arrangement differed.

Lighting and bedding arrangements were not systematically varied as independent experimental factors. The experiments were not a comparison of daytime and nighttime operation.

---

## CSI Preprocessing

The CSI processing pipeline validates incoming `CSI_DATA` frames from the designated transmitter during live operation, uses the first 128 CSI I/Q values and converts them into 64 amplitude values. Temporal filtering applies Hampel filtering followed by Savitzky–Golay smoothing. Ten predefined unreliable amplitude-feature positions are removed, leaving 54 features:

```python
[2, 3, 4, 5, 32, 59, 60, 61, 62, 63]
```

The deployed classifier input is **20 frames × 54 features**. Standardization uses parameters fitted on training windows only.

The processing order differs between the offline and online stages:

- **Offline:** split the raw development recordings into chronological training and validation partitions before filtering; preprocess each partition separately, remove unreliable features, extract temporal windows and apply feature standardization. Test recordings are processed separately. The window stride is five frames for the 20-frame experiments.
- **Online:** validate frames, extract amplitudes, buffer 20 new valid frames, apply filtering within the complete buffered segment, remove unreliable features, apply the saved standardization parameters and perform inference. Consecutive live inference windows do not overlap.

Windows are defined by accepted-frame count rather than fixed elapsed duration. Neither timestamp-based resampling nor rejection of segments containing long inter-frame gaps is implemented. The same frame-count input may therefore represent different observation times under different acquisition conditions.

### Filtering Parameters

| Filter | Configuration |
|---|---|
| Hampel | Window size 10 |
| Savitzky–Golay | Window length 10, polynomial order 3 |

---

## Deployed BiLSTM Classifier

```text
Input: 20 × 54
        │
        ▼
Bidirectional LSTM
64 units in each direction
128-dimensional output
        │
        ▼
Dropout (rate = 0.5)
        │
        ▼
Dense Softmax (4 classes)
```

### Training Configuration

- optimizer: `Adam`;
- learning rate: `0.0005`;
- loss: sparse categorical cross-entropy;
- batch size: `8`;
- maximum epochs: `50`;
- early stopping patience: `5`;
- best validation-loss weights restored.

The output consists of four class probabilities. The predicted label is obtained from the largest softmax probability, which should not be interpreted as calibrated prediction confidence.

---

## Evaluation Protocols

CARE-BED uses three distinct **offline evaluation protocols**, each with recording-level separation between development and testing. The protocols serve different purposes and should not be interpreted as interchangeable estimates of performance.

### 1. 25-Fold Leave-One-Recording-Out Evaluation

This is the principal offline performance estimate. For each of the 25 folds:

- one complete recording-level unit is held out for testing;
- the other 24 units form the development set;
- within every development recording, the first 80% of raw frames are assigned to training and the final 20% to validation;
- splitting precedes preprocessing and segmentation;
- no segment crosses a recording or training–validation boundary;
- feature standardization is fitted exclusively on training windows;
- a new BiLSTM model is trained independently in each fold.

Implementation: [25-fold LORO notebook](notebooks/CARE_BED_FINAL_A13_B12_W20_HSG_25fold_LORO.ipynb).

### 2. Fixed Five-Fold Recording-Disjoint Evaluation

The fixed five-fold protocol is used for controlled temporal-window, preprocessing-filter and classifier comparisons. In each fold, five complete recording-level units are held out for testing and 20 are used for development. The same fixed recording partitions are reused across the evaluated variants.

Implementation:

- [Filter ablation](notebooks/CARE_BED_A13_B12_filter_ablation_W20_recording_disjoint_5fold.ipynb)
- [Window ablation](notebooks/CARE_BED_A13_B12_window_ablation_W10_W20_W40_HSG_5fold.ipynb)
- [Classifier comparison](notebooks/CARE_BED_A13_B12_W20_HSG_architecture_comparison_final_version.ipynb)

The classifier comparison is a separate set of training runs from the ablation studies and averages neural-network results over three training seeds.

### 3. Deployment Split

A separate recording-disjoint split is used to obtain one fixed model for real-time deployment:

```text
20 recording-level units → development
5 recording-level units  → held-out test set
```

Within each development unit, the first 80% of raw frames are used for training and the final 20% for validation. The five test units were selected using a class-stratified random recording-level split (`StratifiedShuffleSplit`, `test_size=5`, `random_state=42`), stratifying by activity rather than configuration. The test set contains two inactivity units and one of each other class (four from Configuration B and one from Configuration A). The 20 development units contain five units per class.

The five test units were excluded from deployment-model training, validation, feature-standardization fitting and weight selection. However, they were included in the separate five-fold ablation studies and classifier comparison on all 25 units, so the deployment test set was not completely independent of the broader comparative analyses. The resulting deployment model was frozen for the live experiment.

Implementation: [Deployment model notebook](realtime/CARE_BED_W20_HSG_single_recording_disjoint_live_model.ipynb).

---

## Offline Results

### Principal 25-Fold Evaluation

| Metric | Result |
|---|---:|
| Pooled accuracy | **77.51%** |
| Macro F1-score | **77.06%** |
| Weighted F1-score | 77.19% |
| Unweighted mean recording-level accuracy | 76.96% |
| Recording-level sample standard deviation | 27.03 percentage points |

The recording-level statistics give equal weight to each held-out unit, unlike the pooled accuracy calculated across all test windows. The standard deviation indicates substantial recording-to-recording variability.

Configuration-specific pooled accuracies from the same LORO predictions were 77.47% (A) and 77.54% (B). These results come from models trained on recordings from both configurations; they do not measure cross-configuration transfer or isolate the effects of frame-arrival patterns.

| Activity | Precision | Recall | F1-score |
|---|---:|---:|---:|
| Inactivity | 0.892 | 0.948 | 0.919 |
| Lying down | 0.709 | 0.611 | 0.656 |
| Sitting up | 0.772 | 0.720 | 0.745 |
| Fidgeting | 0.715 | 0.815 | 0.762 |

---

## Ablation Studies

Scores are percentages; standard deviations and paired differences are expressed in percentage points.

### Temporal-Window Ablation

Hampel filtering followed by Savitzky–Golay smoothing was kept fixed while the temporal-window length was varied.

| Window size | Pooled accuracy | Pooled macro F1 | Fold accuracy (mean ± SD) | Fold macro F1 (mean ± SD) |
|---|---:|---:|---:|---:|
| 10 frames | 74.90 | 74.47 | 75.07 ± 14.08 | 73.82 ± 14.89 |
| 20 frames | **79.60** | **79.09** | 79.47 ± 12.20 | 77.61 ± 14.97 |
| 40 frames | 77.83 | 77.37 | 78.24 ± 12.05 | 76.80 ± 13.61 |

The 20-frame variant achieved the highest pooled scores, but fold-wise variability was substantial. Its paired accuracy difference relative to 10 frames was 4.41 ± 3.57 percentage points (better in four of five folds), and relative to 40 frames was 1.24 ± 4.19 percentage points (better in two of five folds). The deployed system uses 20 frames to balance temporal context and input-acquisition latency. The ablation characterizes this trade-off without establishing an optimal window length.

### Preprocessing-Filter Ablation

The temporal-window length was fixed to 20 frames.

| Preprocessing | Pooled accuracy | Pooled macro F1 | Fold accuracy (mean ± SD) | Fold macro F1 (mean ± SD) |
|---|---:|---:|---:|---:|
| No filtering | 78.44 | 77.73 | 78.61 ± 13.20 | 76.75 ± 15.23 |
| Hampel only | 79.18 | 78.63 | 79.15 ± 11.29 | 77.61 ± 12.98 |
| Savitzky–Golay only | 78.29 | 77.57 | 78.22 ± 12.17 | 76.08 ± 14.93 |
| Hampel + Savitzky–Golay | **79.60** | **79.09** | 79.47 ± 12.20 | 77.61 ± 14.97 |

The combined configuration achieved the highest pooled scores. However, its paired accuracy difference relative to Hampel-only filtering was 0.33 ± 2.01 percentage points and its paired macro F1 difference was 0.01 ± 2.74 percentage points. The combined configuration performed better in only two of five folds for both metrics. It remains the implemented preprocessing configuration, but the comparison does not establish a consistent performance advantage.

---

## Comparative Evaluation of Classifier Architectures

This experiment corresponds to Appendix A of the accompanying manuscript. It characterizes the implemented BiLSTM and alternative classifiers on the same four-class CARE-BED dataset, rather than establishing an optimal architecture.

### Experimental Protocol

All classifiers use the same five fixed recording-disjoint folds and the deployed 20 × 54 input representation, with combined Hampel and Savitzky–Golay filtering and a five-frame stride. Development recordings are split chronologically before preprocessing; the scaler is fitted on training windows only. Across the five held-out folds, 5,491 test windows are evaluated per classifier and training seed.

Nine neural architectures (LeNet, ResNet18, ResNet50, ResNet101, RNN, GRU, LSTM, BiLSTM and ViT) are evaluated with three training seeds (42, 43 and 44), giving 135 neural-network training runs. Logistic regression and the majority-class classifier are fitted once per fold, giving 10 reference-classifier fits.

Pooled accuracy and macro F1 are calculated for each seed and then averaged. For fold-wise statistics, neural-network results are averaged across seeds within each fold before calculating the mean and sample standard deviation across folds. Deterministic reference classifiers are not treated as having additional independent fits.

### Comparative Results

Scores are percentages; standard deviations are in percentage points.

| Model | Parameters | Pooled accuracy | Pooled macro F1 | Fold accuracy (mean ± SD) | Fold macro F1 (mean ± SD) |
|---|---:|---:|---:|---:|---:|
| LeNet | 135,524 | 77.99 | 77.51 | 77.83 ± 12.15 | 76.37 ± 13.38 |
| ResNet18 | 11,181,892 | 76.09 | 75.82 | 75.65 ± 13.20 | 74.53 ± 14.65 |
| ResNet50 | 23,563,076 | 74.48 | 74.01 | 74.54 ± 9.34 | 72.16 ± 10.57 |
| ResNet101 | 42,607,428 | 73.73 | 73.27 | 73.01 ± 8.05 | 70.88 ± 9.59 |
| RNN | 7,876 | 74.53 | 74.15 | 74.37 ± 14.03 | 72.87 ± 15.35 |
| GRU | 23,300 | 77.55 | 77.07 | 77.31 ± 12.01 | 75.39 ± 14.21 |
| LSTM | 30,724 | 77.94 | 77.59 | 77.67 ± 10.88 | 75.17 ± 14.35 |
| BiLSTM | 61,444 | **78.82** | **78.39** | **78.55** ± 11.21 | **76.88** ± 13.37 |
| ViT | 345,156 | 73.65 | 73.37 | 73.58 ± 10.31 | 71.31 ± 13.29 |
| Logistic regression | 4,324 | 60.61 | 60.55 | 60.79 ± 9.58 | 59.32 ± 9.63 |
| Majority classifier | — | 20.14 | 19.89 | 20.07 ± 1.87 | 8.35 ± 0.65 |

BiLSTM achieved the highest observed mean pooled scores. GRU, LSTM and LeNet remained competitive. The mean paired fold accuracy differences between BiLSTM and these alternatives were 1.24 ± 0.86, 0.88 ± 0.75 and 0.72 ± 1.44 percentage points, respectively. These results do not establish the superiority of BiLSTM over its closest alternatives. Its unweighted mean seed-averaged recording accuracy was 78.80%, with a standard deviation of 27.49 percentage points.

The experiment also reports classifier complexity and inference timing. Because training used multiple Colab runtime configurations, training times are not aggregated across incompatible hardware. Appendix A reports indicative timings from the fifth fold, evaluated within a common runtime session (Tesla T4 GPU for neural-network training and Intel Xeon CPU at 2.00 GHz for reference-classifier fitting and inference for all models). BiLSTM's median single-window inference latency was 2.07 ms, compared with 1.41 ms for GRU and 1.34 ms for LSTM. These timings exclude acquisition, filtering and feature standardization; they are not end-to-end deployment latency measurements.

### Notebook and Exported Results

- [Executed classifier comparison notebook](notebooks/CARE_BED_A13_B12_W20_HSG_architecture_comparison_final_version.ipynb)
- [Exported experimental results (ZIP)](notebooks/CARE_BED_architecture_results_isolated.zip)

The archive includes `appendix_model_summary.csv`, `seed_pooled_metrics.csv`, `fold_metrics.csv`, `predictions.csv`, `paired_fold_differences.csv`, `recording_accuracy.csv`, `configuration_metrics.csv`, `class_recall.csv`, `timing_by_session.csv`, the recording and partition manifests, `fold_plan.json`, plots and per-fit result checkpoints. These recording-level results belong to the five-fold classifier comparison, not to the separate 25-fold LORO evaluation. The archive is an output of the experiment, not an additional CSI dataset or a requirement for viewing the executed notebook.

Architecture-specific hyperparameter optimization was not performed. The comparison does not eliminate potential session-specific effects or establish generalization beyond the evaluated sensing conditions.

---

## Deployment Model

Performance on the five recording-level units held out from deployment-model fitting and validation:

| Metric | Result |
|---|---:|
| Pooled accuracy | **80.03%** |
| Macro precision | 80.09% |
| Macro recall | 78.31% |
| Macro F1-score | **77.35%** |
| Weighted F1-score | 79.49% |

| Activity | Precision | Recall | F1-score |
|---|---:|---:|---:|
| Inactivity | 1.000 | 0.941 | 0.970 |
| Lying down | 0.624 | 0.425 | 0.506 |
| Sitting up | 0.623 | 1.000 | 0.768 |
| Fidgeting | 0.957 | 0.766 | 0.851 |

The pooled accuracy was calculated across 1,172 held-out test windows. The unweighted mean accuracy across the five test units was 81.44%, with a sample standard deviation of 23.44 percentage points. Training comprised 3,440 windows and validation 811 windows from the 20 development units. The same trained model, scaler and label encoder were used unchanged in the live evaluation.

---

## Real-Time Pipeline

The continuous implementation is provided in [`realtime/carebed_continuous_live_github.py`](realtime/carebed_continuous_live_github.py).

```text
ESP32 CSI stream
        ↓
CSI frame validation
        ↓
64 CSI amplitude values
        ↓
Collect 20 valid frames
        ↓
Hampel filtering
        ↓
Savitzky–Golay smoothing
        ↓
Remove unreliable features (64 → 54)
        ↓
Saved StandardScaler
        ↓
BiLSTM inference
        ↓
Predicted label and activity probabilities
```

Each prediction uses a non-overlapping 20-frame segment. After a prediction is generated, the next 20 new valid frames are collected.

### Required Deployment Artifacts

The deployment notebook generates:

```text
carebed_W20_HSG_single_split_live_model.keras
carebed_W20_HSG_single_split_scaler.pkl
carebed_W20_HSG_single_split_label_encoder.pkl
carebed_W20_HSG_single_split_metadata.json
```

Place these files in the same directory as the real-time script before running it. These deployment artifacts are distinct from the classifier-comparison result checkpoints.

---

## Real-Time Evaluation

The live experiment used Configuration B and the frozen deployment model:

- 80 balanced trials organized into 20 repetitions, with all four conditions appearing once per repetition in randomized order;
- 20 trials per condition;
- readiness confirmed after preparation of the requested condition;
- serial input buffer cleared before acquiring 20 new valid CSI frames for one prediction;
- all valid predictions retained, including incorrect classifications;
- no retraining, parameter tuning or preprocessing changes based on live outcomes;
- no evaluation of uninterrupted transitions or temporal smoothing across trials.

### Results

| Metric | Result |
|---|---:|
| Correct predictions | 59 / 80 |
| Accuracy | **73.75%** |
| Macro precision | 74.89% |
| Macro recall | 73.75% |
| Macro F1-score | **73.71%** |
| Weighted F1-score | 73.71% |

The 95% Wilson confidence interval for accuracy was 63.18–82.14%. The 95% percentile bootstrap confidence interval for macro F1 was 64.69–82.34%, based on 100,000 class-stratified resamples (seed 42). These are nominal trial-level intervals based on independence assumptions; they do not account for potential dependence between repeated trials or variability across users and environments.

| Ground truth / predicted | Inactivity | Lying down | Sitting up | Fidgeting |
|---|---:|---:|---:|---:|
| Inactivity | 18 | 1 | 0 | 1 |
| Lying down | 0 | 9 | 10 | 1 |
| Sitting up | 0 | 5 | 14 | 1 |
| Fidgeting | 0 | 0 | 2 | 18 |

The classifier did not reliably distinguish maintained lying and seated postures. Ten of 20 lying-posture trials were classified as sitting up, and five of 20 seated-posture trials were classified as lying down. The unoccupied sensing region (`inactivity`) and `fidgeting` were each correctly identified in 18 of 20 trials.

None of the 60 occupied-condition trials was classified as inactivity. The observed inactivity precision of 1.00 was based on 18 predictions (95% Wilson interval 0.824–1.000); recall was 0.90 (18/20; 95% Wilson interval 0.699–0.972). These results characterize recognition of an unoccupied sensing region under the evaluated conditions, not a safety guarantee or validated bed-exit detection.

---

## Runtime Characteristics

The following stage-specific means were measured in Google Colab, not on the deployment host:

| Google Colab stage | Mean time |
|---|---:|
| Parsing | 0.05 ms per CSI frame |
| Preprocessing | 83.15 ms per 20-frame segment |
| Inference | 67.48 ms per 20-frame segment |

Illustrative Windows 11 deployment-host measurements in the manuscript's console examples ranged from approximately 185 to 267 ms for combined preprocessing and inference. They are individual observations rather than an average over all 80 trials; the Colab stage breakdown and combined Windows-host measurements are not directly equivalent benchmarks.

CSI acquisition is separate from computational processing. Configuration B's effective rate of 10.95 accepted frames/s corresponds to a nominal buffer-filling time of 1.83 s for 20 frames. The median first-to-last-frame elapsed time in archival Configuration A windows was instead 10.47 s. Equivalent real-time responsiveness under Configuration A was not evaluated.

---

## Installation

Install the required Python libraries:

```bash
pip install numpy pandas scipy scikit-learn matplotlib tensorflow joblib hampel pyserial jupyter
```

The real-time implementation was developed using Python 3.12.3. The classifier-comparison notebook includes its own Colab dependency setup (`hampel==1.0.2`).

---

## Data Collection

### 1. Check the CSI Serial Stream

```bash
python data_collection/check_csi_serial.py --port COM9 --baud 921600
```

For the Configuration A WSL2 setup, use the corresponding Linux serial device and baud rate, for example:

```bash
python data_collection/check_csi_serial.py --port /dev/ttyACM0 --baud 115200
```

### 2. Collect a Separate Recording

Example for Configuration B:

```bash
python data_collection/collecting_data_sessions.py --activity sitting_up --session 1 --environment envB --port COM9 --baud 921600 --mac YOUR_ESP32_MAC
```

The collector creates separate raw CSI, host-side timing and recording metadata files. Use different session numbers for separate recordings.

---

## Running the Offline Experiments

Start Jupyter from the repository root:

```bash
jupyter notebook
```

The published dataset archives are `datasets/ConfigurationA_dataset.zip` and `datasets/ConfigurationB_dataset.zip`. The LORO, filter-ablation, window-ablation and deployment-model notebooks were originally written to load these data under the local source-archive names `envA_dataset.zip` and `carebed_new_data.zip`. These are alternative input filenames, not additional datasets. Before reproducing those experiments, configure the notebooks to use the published archives and verify the expected internal directories (`envA_dataset/` and `carebed_new_data/`). The evaluation uses Configuration B sessions `s01`–`s03` per class.

To reproduce the archival timing verification from the repository root:

```bash
python notebooks/CARE_BED_ConfigurationA_timestamp_audit.py --input datasets/ConfigurationA_dataset.zip --output notebooks/CARE_BED_ConfigurationA_timing_by_unit.csv
```

### Principal Offline Evaluation

Open [CARE_BED_FINAL_A13_B12_W20_HSG_25fold_LORO.ipynb](notebooks/CARE_BED_FINAL_A13_B12_W20_HSG_25fold_LORO.ipynb).

### Filter Ablation

Open [CARE_BED_A13_B12_filter_ablation_W20_recording_disjoint_5fold.ipynb](notebooks/CARE_BED_A13_B12_filter_ablation_W20_recording_disjoint_5fold.ipynb).

### Window-Length Ablation

Open [CARE_BED_A13_B12_window_ablation_W10_W20_W40_HSG_5fold.ipynb](notebooks/CARE_BED_A13_B12_window_ablation_W10_W20_W40_HSG_5fold.ipynb).

### Classifier Comparison (Appendix A)

Open [CARE_BED_A13_B12_W20_HSG_architecture_comparison_final_version.ipynb](notebooks/CARE_BED_A13_B12_W20_HSG_architecture_comparison_final_version.ipynb). The executed notebook and exported results can be inspected without retraining.

To reproduce the experiment in Google Colab:

1. Open the notebook and select a GPU runtime for neural-network training.
2. Run the dependency setup and initialization cells. The notebook mounts Google Drive for persistent result checkpoints.
3. Upload the two original published CSI dataset ZIP archives when prompted, or make them available in the notebook's searched input directories. The notebook verifies the archives by their Git blob hashes; no renaming or additional dataset is required.
4. Keep `FULL_RUN = True` and training seeds `[42, 43, 44]` for the complete comparison. Execute the cells in order. Individual fits are isolated in subprocesses, and completed results are stored on persistent storage so an interrupted run can be resumed.
5. Inspect the generated classification summaries, recording-level results and timing data, and export the results archive using the final cell.

The persistent Colab output directory is `/content/drive/MyDrive/CARE_BED_architecture_comparison_results`. A new training run may differ numerically due to stochastic training and runtime hardware. The published archive preserves the results reported in the manuscript.

### Historical Model-Family Analysis

[`Models_analysis.ipynb`](notebooks/Models_analysis.ipynb) documents exploratory experiments on a different, seven-class dataset using 200-frame windows. The preserved ViT experiment used a stratified random 80/20 segment-level split, with standardization fitted before the split. These historical experiments are not recording-disjoint benchmarks and are not used as the classifier comparison reported in the manuscript. They are retained to document earlier model implementations. The current comparison uses the separate CARE-BED notebook linked above.

---

## Training the Deployment Model

Open [CARE_BED_W20_HSG_single_recording_disjoint_live_model.ipynb](realtime/CARE_BED_W20_HSG_single_recording_disjoint_live_model.ipynb).

The notebook loads both measurement configurations, constructs the fixed development/test split, performs the chronological training/validation split, applies preprocessing, trains BiLSTM, evaluates the five held-out units and saves the model and preprocessing artifacts required for continuous real-time inference.

---

## Running Continuous Real-Time Recognition

After generating the deployment artifacts and connecting the ESP32 receiver, run:

```bash
python realtime/carebed_continuous_live_github.py --port COM9 --mac YOUR_ESP32_MAC
```

The program continuously collects 20 valid frames, preprocesses the completed segment, performs BiLSTM inference, prints the predicted activity and class probabilities, and starts collecting the next non-overlapping segment. Press `Ctrl+C` to stop the program.

This script implements continuous inference. The controlled 80-trial evaluation described above used a trial-specific readiness and buffer-clearance procedure; continuous execution alone does not reproduce that protocol.

---

## Reproducibility Note and Scope

The three offline evaluation protocols and the controlled live experiment serve distinct purposes:

- **25-fold leave-one-recording-out:** principal offline performance estimate;
- **fixed five-fold recording-disjoint evaluation:** controlled comparisons of window length, filtering strategies and classifier architectures;
- **deployment split:** fitting and evaluating the fixed model used for real-time inference;
- **80-trial live evaluation:** testing the complete deployed sensing-to-inference pipeline under predefined conditions.

Training and validation use different chronological frame ranges within the same development units; only the outer test recordings are recording-disjoint from development. This separation does not rule out session-specific confounding. The limited dataset and substantial recording-level variability constrain interpretation of the results.

The studies do not establish an optimal classifier or preprocessing configuration, user-independent or cross-room generalization, recognition performance in an older-adult population, or reliable recognition of natural transitions during uninterrupted overnight operation. The system workflow can be used to collect representative CSI data and retrain the classifier for a target deployment, but performance under new conditions requires separate evaluation.

---

## Related Resources

The implementation was informed by:

- [ESP32-WiFi-Sensing](https://github.com/thu4n/ESP32-WiFi-Sensing)
- [WiFi-CSI-Sensing-Benchmark](https://github.com/xyanchen/WiFi-CSI-Sensing-Benchmark)

---

## Citation

The formal citation for the accompanying article will be added after publication.

Until then, this repository can be referenced as:

```bibtex
@misc{carebed2026,
  author       = {Zuzanna Rotarska},
  title        = {CARE-BED: Wi-Fi CSI-Based Bedside Activity Recognition},
  howpublished = {\url{https://github.com/zuzrot/Human-Activity-Recognition-with-Wi-Fi-Sensing}},
  year         = {2026}
}
```
