# GRU Model Results

## Model Overview

**Model Type:** Gated Recurrent Unit (GRU) neural network

**Target Variable:** ΔT = T - T₀ (residual temperature change from initial temperature)

**Task:** Predict temperature evolution over time using recurrent neural network architecture

## Architecture Details

### Network Architecture

```
Input Layer: (batch_size, sequence_length, n_features)
    ↓
LayerNorm: Normalize features across feature dimension
    ↓
GRU: nn.GRU(
    input_size=n_features,
    hidden_size=32,
    num_layers=1,
    batch_first=True,
    dropout=0.0
)
    ↓
Output Head: Linear(32 → 1)
    ↓
Output: (batch_size, sequence_length, 1)
```

### GRU Cell Details

The GRU uses gating mechanisms to control information flow:
- **Update gate:** Decides how much past information to keep
- **Reset gate:** Decides how much past information to forget
- This makes GRU particularly suitable for thermal systems where:
  - Previous temperature state influences current prediction
  - System dynamics have memory of past inputs
  - Gradual state transitions occur over time

## Hyperparameters

| Parameter | Value | Description |
|-----------|-------|-------------|
| HIDDEN | 32 | Number of hidden units in GRU |
| NUM_LAYERS | 1 | Number of stacked GRU layers |
| DROPOUT | 0.0 | Dropout between layers (0 since only 1 layer) |
| LR | 5e-3 | Learning rate |
| WD | 1e-4 | Weight decay (L2 regularization) |
| EPOCHS | 250 | Maximum training epochs |
| EARLY_STOPPING_PATIENCE | 30 | Epochs to wait before early stop |

## Input Features (22 total)

### Base Features
- `power_W`: Applied power in Watts
- `fan_pct`: Fan speed percentage (0-100)
- `t0_C`: Initial temperature in Celsius

### Time Features
- `log_time`: log(1 + time_s) - logarithmic time transform

### Thermal Response Features (φ_τ)
- `phi_5`: exp(-t/5) - fast thermal response
- `phi_30`: exp(-t/30) - medium thermal response
- `phi_100`: exp(-t/100) - slow thermal response
- `phi_500`: exp(-t/500) - very slow thermal response
- `phi_2000`: exp(-t/2000) - quasi-steady state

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
- **Sequence batching:** Variable length sequences padded to max length (939 max)
- **Feature scaling:** StandardScaler applied to all features
- **Target scaling:** (ΔT - μ_y) / σ_y normalization (μ_y ≈ 7.246°C, σ_y ≈ 15.31°C)

### Training Statistics
- **Train sequences:** 27 experiments, 18,953 real time steps
- **Validation sequences:** 4 experiments, 2,906 real time steps
- **Test sequences:** 6 experiments, 4,535 real time steps
- **Max sequence length:** 939 time steps (~15.7 minutes at 1 Hz)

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

Split is performed by experiment (not by rows) to prevent data leakage.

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
| Train | 2.55 | 1.73 | 0.990 |
| Val   | 1.39 | 1.08 | 0.994 |
| Test  | 16.84 | 9.50 | -0.13 |

### Per-Experiment Test Results

| Experiment | RMSE (°C) | MAE (°C) | R² |
|------------|-----------|----------|-----|
| immersion_100W_Max_T_Test_1 | 37.95 | 36.72 | -1.48 |
| flat_50W_Fan_50 | 9.97 | 9.40 | -0.70 |
| flat_80W_Fan_100 | 2.71 | 2.22 | -1.87 |
| mc_100W_MC_F100 | 2.32 | 2.09 | -130.71 |
| flat_30W_No_Fan | 1.77 | 1.50 | 0.98 |
| mc_60W_MC_F100 | 1.17 | 0.96 | 0.49 |

### Per-Experiment Validation Results

| Experiment | RMSE (°C) | MAE (°C) | R² |
|------------|-----------|----------|-----|
| flat_20W_Fan_50 | 2.01 | 1.72 | 0.89 |
| flat_70W_Fan_100 | 1.65 | 1.48 | -0.05 |
| mc_80W_MC_F100 | 1.02 | 0.90 | 0.72 |
| mc_30W_MC_F100 | 0.39 | 0.28 | 0.97 |

### Performance Analysis

The GRU model demonstrates strong performance on training and validation data, with validation RMSE of 1.39°C. However, test performance shows significant variation:

- **Best performing:** `flat_30W_No_Fan` (RMSE 1.77°C) and `mc_60W_MC_F100` (RMSE 1.17°C)
- **Challenging:** `immersion_100W_Max_T_Test_1` (RMSE 37.95°C) - immersion cooling has the worst prediction accuracy
- **Microchannel cooling:** Mixed results with `mc_30W_MC_F100` performing well (RMSE 0.39°C on validation) but `mc_100W_MC_F100` showing large errors (RMSE 2.32°C on test)

The model's sequential memory capability helps capture thermal dynamics, but it struggles with out-of-distribution scenarios like immersion cooling which has fundamentally different heat transfer mechanisms.

## Model Characteristics

### Strengths
1. **Sequential memory:** GRU maintains hidden state that captures long-term dependencies
2. **Adaptive temporal receptive field:** Can theoretically remember arbitrarily old information
3. **Gating mechanism:** Automatically learns what to remember and forget
4. **Compact:** ~2,100 parameters
5. **Physical intuition:** Well-suited for thermal systems with memory effects

### Limitations
1. **Sequential computation:** Cannot parallelize within sequence (slower than CNN)
2. **Vanishing gradients:** Limited effective memory length in practice
3. **Single layer:** May lack sufficient capacity for complex patterns
4. **Hidden state initialization:** Must handle cold start for new sequences

### Typical Performance Ranges
- Test RMSE: Expected 1.5-3.0°C depending on experiment characteristics
- Test MAE: Expected 1.0-2.0°C
- Test R²: Expected 0.70-0.90

## Why GRU for Thermal Prediction

GRU is particularly well-suited for this thermal prediction task because:

1. **Thermal inertia:** Temperature changes are continuous and depend on history
2. **Power-dependent dynamics:** System response to power input accumulates over time
3. **Cooling system memory:** Cooling effectiveness depends on past states
4. **State persistence:** Current temperature is function of all previous states

The gating mechanism allows the model to:
- Remember relevant past information (update gate)
- Forget irrelevant noise (reset gate)
- Adaptively weight different time scales

## Implementation Notes

- Uses `nn.LayerNorm` before GRU for input normalization
- Single-layer GRU for compactness and to avoid overfitting
- GRU operates in batch_first mode for (batch, time, features) input format
- Hidden state is initialized to zeros for each new sequence
- Model predicts ΔT, then t0_C is added to get absolute temperature
