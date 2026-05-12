"""Методы сжатия моделей (для seq-моделей раздела 4.2).

Модули:
* :mod:`compression.utils` — измерение размера модели, оценка инференса,
  ссылочная архитектура `CompactTCN`.
* :mod:`compression.quantization` — пост-тренировочное квантование
  (dynamic INT8 + симулированное static INT8).
* :mod:`compression.pruning` — global / layerwise magnitude pruning.
* :mod:`compression.distillation` — knowledge distillation (teacher → student).
* :mod:`compression.weight_sharing` — k-means кластеризация весов.

Ссылочная архитектура — `CompactTCN` из `notebooks/4_2_cnn.ipynb`
(лучшая по test RMSE модель).  Все методы написаны так, чтобы их
можно было применять и к другим архитектурам (`GRU`, `Transformer`).
"""

from .device import describe_device, pick_device, xgb_device_kwargs
from .distillation import (
    DistillationConfig,
    DistillationHistory,
    build_compact_student,
    train_with_distillation,
)
from .pruning import (
    apply_global_magnitude_pruning,
    apply_layerwise_magnitude_pruning,
    compressed_size_bytes,
    finetune_pruned_model,
    measure_sparsity,
)
from .quantization import (
    apply_dynamic_quantization,
    apply_static_quantization_simulated,
    quantization_size_breakdown,
)
from .utils import (
    BaselineModels,
    CompactTCN,
    SeqSplits,
    benchmark_inference,
    build_baseline_tcn,
    count_parameters,
    evaluate_seq_model,
    masked_mse,
    measure_state_dict_size,
    measure_storage_bytes,
    prepare_seq_dataset,
    train_compact_tcn,
    train_or_load_teacher,
)
from .weight_sharing import (
    WeightSharingResult,
    apply_weight_sharing,
    total_compression_size,
)
from .multi_model import (
    BaseModelHandler,
    CNNHandler,
    CompactGRU,
    CompactTransformer,
    CompressionResult,
    GRUHandler,
    LinearRegressionHandler,
    SeqTorchHandler,
    TabularSplits,
    TransformerHandler,
    XGBoostHandler,
    build_all_handlers,
    prepare_tabular_dataset,
    train_seq_model,
)

__all__ = [
    # device helpers
    "describe_device",
    "pick_device",
    "xgb_device_kwargs",
    # utils / архитектуры
    "BaselineModels",
    "CompactTCN",
    "SeqSplits",
    "benchmark_inference",
    "build_baseline_tcn",
    "count_parameters",
    "evaluate_seq_model",
    "masked_mse",
    "measure_state_dict_size",
    "measure_storage_bytes",
    "prepare_seq_dataset",
    "train_compact_tcn",
    "train_or_load_teacher",
    # quantization
    "apply_dynamic_quantization",
    "apply_static_quantization_simulated",
    "quantization_size_breakdown",
    # pruning
    "apply_global_magnitude_pruning",
    "apply_layerwise_magnitude_pruning",
    "compressed_size_bytes",
    "finetune_pruned_model",
    "measure_sparsity",
    # distillation
    "DistillationConfig",
    "DistillationHistory",
    "build_compact_student",
    "train_with_distillation",
    # weight sharing
    "WeightSharingResult",
    "apply_weight_sharing",
    "total_compression_size",
    # multi-model API (все 5 моделей × 4 метода)
    "BaseModelHandler",
    "CNNHandler",
    "CompactGRU",
    "CompactTransformer",
    "CompressionResult",
    "GRUHandler",
    "LinearRegressionHandler",
    "SeqTorchHandler",
    "TabularSplits",
    "TransformerHandler",
    "XGBoostHandler",
    "build_all_handlers",
    "prepare_tabular_dataset",
    "train_seq_model",
]
