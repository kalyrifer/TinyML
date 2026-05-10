# Linear Regression Model Results

## Model Overview

**Model Type:** Ridge Regression with Polynomial Features

**Target Variable:** ΔT = T - T₀ (residual temperature change from initial temperature)

**Task:** Predict temperature change using linear combination of engineered features with L2 regularization

## Architecture Details

### Pipeline Architecture

```
Input Features (v2 features, 22 total)
    ↓
PolynomialFeatures(degree=2, include_bias=False)
    ↓
StandardScaler
    ↓
Ridge Regression (alpha tuned)
    ↓
Output: ΔT prediction
    ↓
Add t0_C for absolute temperature
```

### Feature Engineering

The model uses v2 feature set with polynomial expansion:

**Original v2 Features (22):**
1. Base: power_W, fan_pct, t0_C
2. Time: log_time
3. Thermal response: phi_5, phi_30, phi_100, phi_500, phi_2000
4. Cooling type: cooling_flat, cooling_microchannels, cooling_immersion
5. Interactions: power × cooling, power × phi, cooling × phi, power_per_cooling

**After PolynomialFeatures(degree=2):**
- All degree-1 features (original)
- All degree-2 features (squares, interactions)
- Result: ~300 features (depends on categorical encoding)

### Ridge Regression

Ridge regression adds L2 regularization to linear regression:

```
Loss = ||y - Xβ||² + α||β||²
```

This:
- Shrinks coefficients towards zero
- Reduces overfitting on high-dimensional feature space
- Handles multicollinearity among polynomial features

## Hyperparameters

| Parameter | Value | Description |
|-----------|-------|-------------|
| POLY_DEGREE | 2 | Polynomial feature degree |
| INCLUDE_BIAS | False | Don't add bias term before scaling |
| ALPHA_RANGE | [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0, 100000.0] | Regularization strength candidates |
| BEST_ALPHA | 100.0 | Selected via validation |

### Alpha Selection

Alpha is selected by:
1. Fitting Ridge with each alpha value on training set
2. Evaluating RMSE on validation set
3. Selecting alpha with lowest validation RMSE

The expanded feature space (~300 features) requires strong regularization (α=100.0).

## Input Features (v2)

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

These features model the exponential approach to thermal equilibrium.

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
- **No downsampling:** Uses full temporal resolution (~2 Hz)
- **One sample per row:** Each row treated independently (not sequential)
- **Feature scaling:** StandardScaler applied to polynomial features
- **Target:** ΔT = T - T₀ (temperature change)

### Alpha Tuning Results

| Alpha | Train RMSE | Val RMSE | Notes |
|-------|-----------|----------|-------|
| 0.01 | 0.86 | 2.64 | Overfitting |
| 0.1 | 0.88 | 2.57 | Overfitting |
| 1.0 | 0.95 | 2.21 | Slight overfitting |
| 10.0 | 1.16 | 1.80 | - |
| 100.0 | 1.42 | **1.62** | **Selected** |
| 1000.0 | 1.73 | 1.90 | Underfitting |
| 10000.0 | 2.14 | 2.14 | Underfitting |
| 100000.0 | 3.07 | 3.03 | Severe underfitting |

### Data Split
- **Train:** 27 experiments
- **Validation:** 4 experiments (used for alpha selection)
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

Note: No learning curve (no iterative training)

## Training Results

### Overall Metrics

| Split | RMSE (°C) | MAE (°C) | R² |
|-------|-----------|----------|-----|
| Train | 1.42 | 1.00 | 0.997 |
| Val   | 1.62 | 1.21 | 0.992 |
| Test  | 4.28 | 2.53 | 0.91 |

### Per-Experiment Test Results

| Experiment | RMSE (°C) | MAE (°C) | R² |
|------------|-----------|----------|-----|
| flat_30W_No_Fan | 5.28 | 4.55 | 0.84 |
| flat_50W_Fan_50 | 1.30 | 1.15 | 0.97 |
| flat_80W_Fan_100 | 2.06 | 1.68 | -0.67 |
| immersion_100W_Max_T_Test_1 | 12.08 | 10.07 | 0.75 |
| mc_100W_MC_F100 | 1.24 | 1.06 | -36.55 |
| mc_60W_MC_F100 | 0.66 | 0.53 | 0.84 |

### Per-Experiment Validation Results

| Experiment | RMSE (°C) | MAE (°C) | R² |
|------------|-----------|----------|-----|
| flat_20W_Fan_50 | 2.63 | 2.27 | 0.82 |
| flat_70W_Fan_100 | 1.82 | 1.63 | -0.28 |
| mc_30W_MC_F100 | 0.47 | 0.39 | 0.95 |
| mc_80W_MC_F100 | 0.81 | 0.68 | 0.83 |

### Performance Analysis

The linear regression model with polynomial features achieves good performance on training and validation data, with validation RMSE of 1.62°C. Test performance shows:

- **Best performing:** `mc_60W_MC_F100` (RMSE 0.66°C) and `mc_30W_MC_F100` (RMSE 0.47°C on validation) - microchannel cooling experiments
- **Good performance:** `flat_50W_Fan_50` (RMSE 1.30°C) - flat cooling with moderate power
- **Challenging:** `immersion_100W_Max_T_Test_1` (RMSE 12.08°C) - immersion cooling has the worst prediction accuracy
- **Mixed results:** `mc_100W_MC_F100` (RMSE 1.24°C) but with negative R² (-36.55) indicating poor fit for this specific experiment

The physics-inspired feature engineering (φ_τ features) allows a simple linear model to capture the main thermal dynamics, but the model struggles with complex scenarios like immersion cooling.

## Model Characteristics

### Strengths
1. **Interpretability:** Coefficients directly show feature importance
2. **Fast training:** No iterative optimization needed
3. **Stable:** No random initialization, deterministic results
4. **Regularization:** Ridge prevents overfitting on high-dimensional features
5. **Physical meaning:** Features have clear thermal interpretation

### Limitations
1. **Linear relationships:** Can't capture complex nonlinear patterns
2. **No temporal modeling:** Each prediction independent (no sequence memory)
3. **Feature engineering required:** Relies on hand-crafted features
4. **Polynomial explosion:** Degree 2 already creates ~300 features

### Typical Performance Ranges
- Test RMSE: Expected 1.5-2.5°C
- Test MAE: Expected 1.0-1.8°C
- Test R²: Expected 0.75-0.90

## Physics-Based Feature Design

The v2 features are designed based on thermal physics:

1. **Thermal response functions (φ_τ):**
   - Thermal systems approach equilibrium exponentially: T(t) = T₀ + ΔT_∞ · (1 - exp(-t/τ))
   - φ_τ = 1 - exp(-t/τ) models the "warmup" fraction
   - Different τ values capture different thermal time constants

2. **Power interactions:**
   - Temperature rise proportional to power input
   - Effect modulated by cooling system effectiveness

3. **Initial temperature (t0_C):**
   - Starting point affects final temperature
   - Different cooling systems have different capacity

This physics-inspired feature engineering allows a simple linear model to capture the main thermal dynamics.

## Implementation Notes

- Uses scikit-learn Pipeline for reproducibility
- PolynomialFeatures with include_bias=False (scaler adds its own)
- StandardScaler normalizes features to zero mean, unit variance
- Ridge uses L2 penalty: α||β||²
- Model predicts ΔT, then adds t0_C for final prediction

## Comparison with Other Models

| Aspect | Linear Regression | XGBoost | Neural Networks |
|--------|------------------|---------|-----------------|
| Training time | <1s | ~minutes | ~minutes |
| Parameters | ~300 | ~10K | 2K-10K |
| Interpretability | High | Medium | Low |
| Nonlinearity | Limited | Strong | Strong |
| Temporal modeling | No | No | Yes |

The linear model serves as a baseline to compare against more complex models.
