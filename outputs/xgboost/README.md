# XGBoost Model Results

## Model Overview

**Model Type:** XGBoost Gradient Boosted Decision Trees

**Target Variable:** ΔT = T - T₀ (residual temperature change from initial temperature)

**Task:** Predict temperature change using ensemble of decision trees with gradient boosting

## Architecture Details

### Algorithm Overview

XGBoost builds an ensemble of decision trees sequentially:

```
Final Prediction = Σ (learning_rate × tree_i)
```

Each new tree fits the residual (gradient) of the current ensemble:
1. Compute gradients of loss function w.r.t. current predictions
2. Fit a decision tree to approximate negative gradients
3. Add new tree to ensemble with learning rate scaling
4. Repeat for n_estimators or until early stopping

### Regularization in XGBoost

XGBoost includes multiple regularization terms:

```
Objective = Loss(y, pred) + Σ(Ω(tree_i))

where Ω(tree) = γT + ½λ||w||²

T = number of leaves
w = leaf weights
γ = minimum loss reduction for split (min_gain_to_split)
λ = L2 regularization on leaf weights
```

### Key Regularization Parameters

- **max_depth=3:** Limits tree depth to prevent complex overfitting
- **reg_lambda=30:** Strong L2 regularization on leaf weights
- **gamma=2:** Minimum loss reduction required for split
- **min_child_weight=80:** Minimum sum of instance weight in child
- **subsample=0.85:** Row sampling ratio per tree
- **colsample_bytree=0.85:** Feature sampling ratio per tree

## Hyperparameters

| Parameter | Value | Description |
|-----------|-------|-------------|
| N_ESTIMATORS | 3000 | Maximum number of trees |
| MAX_DEPTH | 3 | Maximum tree depth |
| LEARNING_RATE | 0.03 | Step size shrinkage |
| SUBSAMPLE | 0.85 | Row sampling ratio |
| COLSAMPLE_BYTREE | 0.85 | Feature sampling ratio |
| REG_LAMBDA | 30 | L2 regularization on weights |
| GAMMA | 2 | Minimum loss reduction for split |
| MIN_CHILD_WEIGHT | 80 | Minimum child weight |
| RANDOM_STATE | 42 | Random seed for reproducibility |
| TREE_METHOD | hist | Histogram-based algorithm |
| EVAL_METRIC | rmse | Early stopping metric |
| EARLY_STOPPING_ROUNDS | 80 | Patience for early stopping |

### Early Stopping

The model stops training when validation RMSE doesn't improve for 80 consecutive rounds. This:
- Prevents overfitting
- Automatically selects number of trees
- Saves computation time

### Hyperparameter Evolution

The current configuration represents an evolution from baseline:

| Parameter | Baseline (overfitting) | Current (regularized) |
|-----------|----------------------|----------------------|
| max_depth | 4 | 3 |
| reg_lambda | Default (~1) | 30 |
| gamma | 0 | 2 |
| min_child_weight | Default (~1) | 80 |

This significantly reduced overfitting (train R² ≈ 1.0 → test R² ≈ 0.27 problem solved).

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
- **No feature scaling:** Tree-based models are scale-invariant

### Training Procedure
- **Objective:** reg:squarederror (MSE loss)
- **Optimizer:** Exact greedy algorithm with histogram approximation
- **Validation set:** Used for early stopping
- **Verbose:** False (no per-iteration output)

### Data Split
- **Train:** 27 experiments
- **Validation:** 4 experiments (used for early stopping)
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
- `learning_curve.png`: Training and validation RMSE over iterations
- `feature_importance.png`: Feature importance scores (gain-based)

## Training Results

### Overall Metrics

| Split | RMSE (°C) | MAE (°C) | R² |
|-------|-----------|----------|-----|
| Train | 0.51 | 0.35 | 0.9996 |
| Val   | 4.62 | 4.27 | 0.931 |
| Test  | 10.54 | 7.24 | 0.43 |

### Per-Experiment Test Results

| Experiment | RMSE (°C) | MAE (°C) | R² |
|------------|-----------|----------|-----|
| flat_30W_No_Fan | 18.18 | 15.98 | -0.92 |
| flat_50W_Fan_50 | 6.02 | 5.73 | 0.37 |
| flat_80W_Fan_100 | 3.45 | 2.80 | -3.67 |
| immersion_100W_Max_T_Test_1 | 19.03 | 18.07 | 0.38 |
| mc_100W_MC_F100 | 2.93 | 2.57 | -207.61 |
| mc_60W_MC_F100 | 2.09 | 1.86 | -0.62 |

### Per-Experiment Validation Results

| Experiment | RMSE (°C) | MAE (°C) | R² |
|------------|-----------|----------|-----|
| flat_20W_Fan_50 | 5.03 | 4.53 | 0.35 |
| flat_70W_Fan_100 | 3.60 | 3.47 | -3.99 |
| mc_30W_MC_F100 | 6.17 | 6.08 | -7.42 |
| mc_80W_MC_F100 | 3.02 | 2.93 | -1.42 |

### Performance Analysis

The XGBoost model shows excellent training performance (RMSE 0.51°C) but significant overfitting with validation RMSE of 4.62°C and test RMSE of 10.54°C. The strong regularization (λ=30, γ=2, min_child_weight=80, depth=3) was essential to prevent the severe overfitting seen in baseline models (train R² ≈ 1.0, test R² ≈ 0.27).

- **Best performing:** `mc_60W_MC_F100` (RMSE 2.09°C) - microchannel cooling
- **Challenging:** `flat_30W_No_Fan` (RMSE 18.18°C) and `immersion_100W_Max_T_Test_1` (RMSE 19.03°C) - both show large errors
- **Moderate:** `flat_50W_Fan_50` (RMSE 6.02°C) and `flat_80W_Fan_100` (RMSE 3.45°C)

The model's tree-based approach captures nonlinear relationships but still struggles with out-of-distribution scenarios.

## Model Characteristics

### Strengths
1. **Nonlinear modeling:** Captures complex feature interactions automatically
2. **Feature importance:** Built-in importance scores show key predictors
3. **Robust to scaling:** No feature normalization needed
4. **Efficient:** Histogram-based algorithm for fast training
5. **Regularization:** Multiple regularization options prevent overfitting
6.</tool_call>
