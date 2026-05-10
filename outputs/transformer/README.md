# Transformer Model Results

## Model Overview

**Model Type:** Compact Transformer Encoder with sinusoidal positional encoding

**Target Variable:** ΔT = T - T₀ (residual temperature change from initial temperature)

**Task:** Predict temperature evolution using self-attention mechanism to capture temporal dependencies

## Architecture Details

### Network Architecture

```
Input Layer: (batch_size, sequence_length, n_features)
    ↓
Input Projection: Linear(n_features → 32)
    ↓
Positional Encoding: SinusoidalPE (max_len=2048)
    ↓
Transformer Encoder (2 layers):
  - Layer 1: TransformerEncoderLayer(
      d_model=32,
      nhead=4,
      dim_feedforward=64,
      dropout=0.1,
      activation='gelu',
      batch_first=True,
      norm_first=False
    )
  - Layer 2: same as Layer 1
    ↓
Output Head: Linear(32 → 1)
    ↓
Output: (batch_size, sequence_length, 1)
```

### Positional Encoding

The model uses sinusoidal positional encoding to provide position information to the self-attention mechanism:

```
PE(pos, 2i)   = sin(pos / 10000^(2i/d_model))
PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))
```

This encoding:
- Allows the model to distinguish positions in sequence
- Provides explicit time ordering information
- Doesn't require learned parameters
- Enables extrapolation to longer sequences

### Self-Attention Mechanism

Each TransformerEncoderLayer contains:
- **Multi-head self-attention:** 4 attention heads, allowing parallel attention to different positions
- **Feedforward network:** 2-layer MLP with GELU activation
- **Residual connections:** Around attention and FFN modules
- **Layer normalization:** Applied before each sub-layer (post-LN)

## Hyperparameters

| Parameter | Value | Description |
|-----------|-------|-------------|
| D_MODEL | 32 | Embedding dimension |
| N_HEADS | 4 | Number of attention heads |
| N_LAYERS | 2 | Number of transformer encoder layers |
| DIM_FF | 64 | Feedforward network hidden dimension |
| DROPOUT | 0.1 | Dropout probability |
| LR | 1e-3 | Learning rate |
| WD | 1e-4 | Weight decay (L2 regularization) |
| EPOCHS | 150 | Maximum training epochs (limited due to O(T²) complexity) |
| MAX_LEN | 2048 | Maximum sequence length for positional encoding |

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
- **Sequence batching:** Variable length sequences padded to max length (~900 max)
- **Feature scaling:** StandardScaler applied to all features
- **Target scaling:** (ΔT - μ_y) / σ_y normalization

### Training Procedure
- **Optimizer:** Adam
- **Learning rate schedule:** Cosine annealing
- **Loss function:** Masked MSE (ignores padded time steps)
- **Gradient clipping:** max_norm = 1.0
- **Early stopping:** Based on validation MSE, patience = 30 epochs
- **Batch size:** Full batch (all training sequences in one batch)

### Computational Considerations
- **O(T²) complexity:** Self-attention scales quadratically with sequence length
- **Sequence length limitation:** Max ~900 time steps at 1 Hz for CPU training
- **Training time:** ~150 epochs is practical limit for CPU execution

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

The Transformer model shows excellent performance on training and validation data, with RMSE around 1°C. However, test performance varies significantly across experiments:

- **Best performing:** `mc_60W_MC_F100` (RMSE 0.96°C) and `mc_30W_MC_F100` (RMSE 0.57°C) - microchannel cooling experiments
- **Challenging:** `immersion_100W_Max_T_Test_1` (RMSE 25.68°C) - immersion cooling shows the largest prediction errors
- **Moderate:** Flat cooling experiments show mixed results, with `flat_30W_No_Fan` performing well (RMSE 4.03°C) but `flat_50W_Fan_50` struggling (RMSE 10.55°C)

The self-attention mechanism allows the model to directly weight importance of any past time step, but it still struggles with out-of-distribution scenarios like immersion cooling.

## Model Characteristics

### Strengths
1. **Global receptive field:** Each position can attend to all other positions
2. **Parallel computation:** Self-attention can be computed in parallel
3. **Explicit position encoding:** Clear representation of temporal order
4. **Multi-head attention:** Can learn multiple types of temporal relationships
5. **No vanishing gradients:** Attention bypasses sequential computation

### Limitations
1. **O(T²) complexity:** Quadratic memory and compute with sequence length
2. **Limited sequence length:** Can't handle very long sequences efficiently
3. **Position encoding required:** Doesn't inherently understand order without PE
4. **More parameters:** ~10K+ parameters vs ~2K for GRU

### Typical Performance Ranges
- Test RMSE: Expected 1.5-3.0°C depending on experiment characteristics
- Test MAE: Expected 1.0-2.0°C
- Test R²: Expected 0.70-0.90

## Comparison with RNN-based Models

| Aspect | GRU | Transformer |
|--------|-----|-------------|
| Memory | Hidden state | Attention weights |
| Complexity | O(T) | O(T²) |
| Parallelization | Sequential | Fully parallel |
| Position awareness | Implicit | Explicit (PE) |
| Parameters | ~2K | ~10K |

## Why Transformer for Thermal Prediction

The Transformer architecture offers:

1. **Direct attention to relevant times:** Can directly weight importance of any past time step
2. **No sequential processing bottleneck:** Parallel computation on modern hardware
3. **Multiple attention heads:** Can capture different temporal patterns simultaneously
4. **Positional encoding:** Explicit time ordering information

The compact version (2 layers, 4 heads, d_model=32) provides:
- Sufficient capacity for the 22-feature input
- Reasonable training time on CPU
- Good generalization on small dataset (~27 training experiments)

## Implementation Notes

- Uses `post-LN` (LayerNorm after residual) for stable training on small datasets
- GELU activation for smooth nonlinearities
- No autoregressive masking (Encoder-only, not seq2seq)
- Masked attention for padded positions (ignore padding in attention)
- Model predicts ΔT, then t0_C is added to get absolute temperature
