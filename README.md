<div align="center">
  <img src="https://readme-typing-svg.herokuapp.com/?font=Inter&weight=700&size=48&center=true&vCenter=true&width=700&height=80&duration=3000&lines=AeroRUL;Turbofan+Engine+Prognostics;Predictive+Maintenance+AI;&color=3B82F6" alt="AeroRUL Animated Title" />

  <p><b>Remaining Useful Life (RUL) prediction using LSTM deep learning on the NASA C-MAPSS FD001 dataset.</b></p>

  <img src="https://img.shields.io/badge/Python-3.8%2B-blue" alt="Python" />
  <img src="https://img.shields.io/badge/TensorFlow-2.13%2B-orange" alt="TensorFlow" />
  <img src="https://img.shields.io/badge/License-MIT-green" alt="License" />
</div>

---

## Overview

This project implements a **predictive maintenance** system that estimates the Remaining Useful Life (RUL) of turbofan engines. The model predicts how many operational cycles an engine has left before failure, enabling proactive maintenance scheduling and optimizing operational efficiency.

### Key Features
- **Temporal Modeling:** Employs an LSTM Neural Network with BatchNormalization and Dropout for robust time-series forecasting.
- **Degradation Modeling:** Utilizes a configurable piece-wise linear RUL degradation approach with customizable clipping thresholds.
- **Automated Feature Selection:** Automatically identifies and filters out constant sensor measurements to reduce noise.
- **Domain-Specific Evaluation:** Implements the official NASA asymmetric scoring function for true-to-industry performance measurement.
- **Professional Visualizations:** Generates comprehensive training curves, predictive performance metrics, and error analysis distributions.

## Dataset

This project utilizes the **NASA C-MAPSS** (Commercial Modular Aero-Propulsion System Simulation) — FD001 subset.

- **Scope:** 100 engines partitioned for training; 100 distinct engines for testing.
- **Features:** 21 sensor measurements alongside 3 operational settings recorded per cycle.
- **Characteristics:** Focused on a single fault mode (HPC degradation) operating under a single environmental condition.

## Project Structure

```text
RUL_Prediction/
├── config.py               # Centralized configuration and hyperparameters
├── main.py                 # Core CLI entry point for training and inference
├── requirements.txt        # Project dependencies
├── dashboard/              # Dashboard application and UI components
├── data/CMaps/             # NASA C-MAPSS dataset directory
├── models/                 # Serialized models and feature scalers
│   └── best_model.h5
├── outputs/plots/          # Auto-generated visualization artifacts
└── src/
    ├── data_loader.py      # Data ingestion and validation
    ├── evaluation.py       # Scoring metrics (RMSE, MAE, R², NASA Score)
    ├── generate_dashboard_data.py # Data pipeline for dashboard reports
    ├── model.py            # Neural network architecture definition
    ├── predict.py          # Inference routines
    ├── preprocessing.py    # Feature engineering and sequence generation
    ├── train.py            # Model training pipeline and callbacks
    └── visualize.py        # Visual analysis and plotting utilities
```

## Quick Start

### 1. Installation

Ensure your Python environment meets the requirements, then install the dependencies:

```bash
cd RUL_Prediction
pip install -r requirements.txt
```

### 2. Training the Model

To build the dataset sequences and train a new LSTM model:

```bash
python main.py train
```

During execution, the pipeline will:
1. Load and symmetrically preprocess the FD001 dataset.
2. Train the network utilizing `EarlyStopping` and `ReduceLROnPlateau` callbacks.
3. Evaluate the trained model on the withheld test set.
4. Serialize the optimal model state to `models/best_model.h5`.
5. Export analytical plots to the `outputs/plots/` directory.

### 3. Running Inference

To generate predictions utilizing the pre-trained model:

```bash
python main.py predict
```

## Model Architecture

The implementation leverages a sequential Deep Learning architecture specifically designed to capture the temporal dependencies inherent in sensor telemetry:

```text
Input: Sequence Window (30 timesteps × 14 features)
    │
    ├─► LSTM Layer (128 units)
    │   ├─► BatchNormalization
    │   └─► Dropout (0.3)
    │
    ├─► LSTM Layer (64 units)
    │   ├─► BatchNormalization
    │   └─► Dropout (0.3)
    │
    ├─► Dense Layer (32 units, ReLU)
    │
    └─► Dense Layer (1 unit, Linear) ─► [RUL Prediction]
```

## Performance Metrics

Evaluation on the FD001 test subset yields the following approximate results:

| Metric | Measured Value |
| :--- | :--- |
| **Root Mean Square Error (RMSE)** | ~16.09 |
| **Mean Absolute Error (MAE)** | ~12.48 |
| **NASA Asymmetric Score** | ~536 |

## System Configuration

All model hyperparameters and system paths are centralized in `config.py`.

| Parameter | Default Value | Description |
| :--- | :--- | :--- |
| `SEQUENCE_LENGTH` | `30` | Target sequence length for the sliding window |
| `RUL_CLIP` | `125` | Maximum threshold for piece-wise RUL clipping |
| `EPOCHS` | `50` | Total number of training iterations |
| `BATCH_SIZE` | `256` | Number of samples utilized per gradient update |
| `LEARNING_RATE` | `0.001` | Initial learning rate for the Adam optimizer |
| `DROPOUT_RATE` | `0.3` | Probability for dropout layers to prevent overfitting |

## References

- [NASA Prognostics Data Repository](https://data.nasa.gov/dataset/C-MAPSS-Aircraft-Engine-Simulator-Data/xaut-bemq)
- Saxena, A., Goebel, K., Simon, D., & Eklund, N. (2008). *Damage Propagation Modeling for Aircraft Engine Run-to-Failure Simulation*. International Conference on Prognostics and Health Management.
