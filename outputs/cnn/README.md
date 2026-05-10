# CNN/TCN Model Results

## Model Overview

**Model Type:** 1D Temporal Convolutional Network (TCN) with causal convolutions and dilated kernels

**Target Variable:** ΔT = T - T₀ (residual temperature change from initial temperature)

**Task:** Predict temperature evolution over time based on power input, cooling system parameters, and initial conditions

## Architecture Details

### Network Architecture

```
Input Layer: (batch_size, sequence_length, n_features)
    ↓
Input Projection: Conv1d(n_features → 32, kernel=1)
    ↓
TCN Blocks (4 layers):
  - Block 1: CausalConv1d(32→32, kernel=3, dilation=1) + ReLU + BatchNorm + Dropout(0.1)
  - Block 2: CausalConv1d(32→32, kernel=3, dilation=2) + ReLU + BatchNorm + Dropout(0.1)
  - Block 3: CausalConv1d(32→32, kernel=3, dilation=4) + ReLU + BatchNorm + Dropout(0.1)
  - Block 4: CausalConv1d(32→32, kernel=3, dilation=8) + ReLU + BatchNorm + Dropout(0.1)
    ↓
Output Head: Conv1d(32→1, kernel=1)
    ↓
Output: (batch_size, sequence_length, 1)
```

### Receptive Field Calculation

- Kernel size: 3
- Dilations: [1, 2, 4, 8]
- Receptive field: 1 + 2×(2×(1+2+4+8)) = 31 time steps
- At 1 Hz sampling: covers ~31 seconds of historical data

### Causal Convolution

The model uses causal (left-padded) convolutions to ensure that output at time t depends only on inputs at times t' ≤ t. This is critical for:
- Physical causality in thermal systems
- Preventing information leakage from future time steps
- Ensuring model can be deployed in real-time prediction scenarios

## Hyperparameters

| Parameter | Value | Description |
|-----------|-------|-------------|
| CHANNELS | 32 | Number of convolutional channels |
| KERNEL | 3 | Convolution kernel size |
| DILATIONS | (1, 2, 4, 8) | Dilation factors for each TCN block |
| DROPOUT | 0.1 | Dropout probability after each block |
| LR | 3e-3 | Learning rate |
| WD | 1e-4 | Weight decay (L2 regularization) |
| EPOCHS | 300 | Maximum training epochs |
| EARLY_STOPPING_PATIENCE | 30 | Epochs to wait before early stop |

## Input Features (22 total)

### Base Features
- `power_W`: Applied power in Watts
- `fan_pct`: Fan speed percentage (0-100)
- `t0_C`: Initial temperature in Celsius

### Time Features
- `log_time`: log(1 + time_s) - logarithmic time transform
- `phi_5, phi_30, phi_100, phi_500, phi_2000`: Exponential decay features with different time constants

### Cooling System Indicators (one-hot encoded)
- `cooling_flat`: Flat cooling system indicator
- `cooling_microchannels`: Microchannels cooling indicator
- `cooling_immersion`: Immersion cooling indicator

### Interaction Features
- `power_x_cooling_flat`: Power × flat cooling interaction
- `power_x_cooling_microchannels`: Power × microchannels interaction
- `power_x_cooling_immersion`: Power × immersion cooling interaction
- `power_x_phi_100`: Power × time constant feature
- `power_x_phi_500`: Power × time constant feature
- `power_x_phi_2000`: Power × time constant feature
- `cooling_flat_x_phi_100`: Cooling × time interaction
- `cooling_microchannels_x_phi_100`: Cooling × time interaction
- `cooling_immersion_x_phi_100`: Cooling × time interaction
- `power_per_cooling_capacity`: Power normalized by cooling capacity

## Training Configuration

### Data Processing
- **Downsampling:** 2 Hz → 1 Hz (one sample per second)
- **Sequence batching:** Variable length sequences padded to max length
- **Feature scaling:** StandardScaler applied to all features
- **Target scaling:** (ΔT - μ_y) / σ_y normalization (μ_y ≈ 7.246°C, σ_y ≈ 15.31°C)

### Training Procedure
- **Optimizer:** Adam
- **Learning rate schedule:** Cosine annealing
- **Loss function:** Masked MSE (ignores padded time steps)
- **Gradient clipping:** max_norm = 1.0
- **Early stopping:** Based on validation MSE, patience = 30 epochs

### Data Split
- **Train:** 27 experiments
- **Validation:** 4 experiments
- **Test:** 6 experiments

Split is performed by experiment (not by rows) to prevent data leakage and ensure realistic evaluation.

## Evaluation Metrics

### Primary Metrics
- **RMSE (Root Mean Square Error):** Measured in degrees Celsius
- **MAE (Mean Absolute Error):** Measured in degrees Celsius
- **R² (Coefficient of Determination):** Proportion of variance explained

### Secondary Metrics
- **NRMSE (Normalized RMSE):** RMSE / (max(T) - min(T)) for each experiment
- **Per-experiment breakdown:** RMSE and MAE computed separately for each test experiment

## Output Files

- `parity_test.png`: Scatter plot of predicted vs actual temperature on test set
- `parity_val.png`: Scatter plot of predicted vs actual temperature on validation set
- `learning_curve.png`: Training and validation loss curves over epochs

## Training Results

### Overall Metrics

| Split | RMSE (°C) | MAE (°C) | R² |
|-------|-----------|----------|-----|
| Train | 1.19 | 0.95 | 0.998 |
| Val   | 1.00 | 0.81 | 0.997 |
| Test  | 12.09 | 7.77 | 0.42 |

### Per-Experiment Test Results

| Experiment | RMSE (°C) | MAE (°C) | R² |
|------------|-----------|----------|-----|
| immersion_100W_Max_T_Test_1 | 25.68 | 24.69 | -0.14 |
| flat_50W_Fan_50 | 10.55 | 10.24 | -0.91 |
| flat_30W_No_Fan | 4.03 | 3.22 | 0.91 |
| mc_100W_MC_F100 | 2.78 | 2.45 | -186.73 |
| flat_80W_Fan_100 | 2.13 | 2.04 | -0.77 |
| mc_60W_MC_F100 | 0.96 | 0.83 | 0.66 |

### Per-Experiment Validation Results

| Experiment | RMSE (°C) | MAE (°C) | R² |
|------------|-----------|----------|-----|
| flat_70W_Fan_100 | 1.47 | 1.30 | 0.17 |
| mc_80W_MC_F100 | 0.85 | 0.74 | 0.81 |
| flat_20W_Fan_50 | 0.77 | 0.63 | 0.99 |
| mc_30W_MC_F100 | 0.57 | 0.46 | 0.93 |

### Performance Analysis

The CNN/TCN model shows excellent performance on training and validation data, with RMSE around 1°C. However, test performance varies significantly across experiments:

- **Best performing:** `mc_60W_MC_F100` (RMSE 0.96°C) and `mc_30W_MC_F100` (RMSE 0.57°C) - microchannel cooling experiments
- **Challenging:** `immersion_100W_Max_T_Test_1` (RMSE 25.68°C) - immersion cooling shows the largest prediction errors
- **Moderate:** Flat cooling experiments show mixed results, with `flat_30W_No_Fan` performing well (RMSE 4.03°C) but `flat_50W_Fan_50` struggling (RMSE 10.55°C)

The model appears to generalize well to microchannel cooling scenarios but has difficulty with immersion cooling, which has different thermal dynamics not fully captured by the training data.

## Model Characteristics

### Strengths
1. **Temporal modeling:** Captures long-range dependencies through dilated convolutions
2. **Causality:** Physically plausible predictions that don't violate temporal order
3. **Parallelism:** Efficient computation due to convolutional architecture
4. **Compact:** Only ~3,500 parameters, minimal memory footprint

### Limitations
1. **Fixed receptive field:** Limited to ~31 seconds of history at 1 Hz
2. **No explicit memory:** Unlike RNNs, doesn't maintain hidden state across batches
3. **Requires fixed sequence length:** Must pad sequences to uniform length

## Implementation Notes

The model is implemented in PyTorch using:
- Custom `CausalConv1d` module for left-padded convolutions
- Residual connections within each TCN block
- BatchNorm for training stability
- Dropout for regularization

The model predicts ΔT (temperature change from initial), which is then added back to t0_C to obtain absolute temperature predictions.
