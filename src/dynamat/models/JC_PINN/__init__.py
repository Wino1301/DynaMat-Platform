"""JC-PINN: Physics-Informed Neural Network for Johnson-Cook calibration.

Torch-dependent modules are imported lazily to allow using config/writers
without a PyTorch installation.
"""

# Non-torch modules (always available)
from .core.config import TrainingConfig
from .core.logger import TrainingLogger
from .ttl_writer import CalibrationTTLWriter
from .json_writer import TrainingCardWriter


def __getattr__(name):
    """Lazy import for torch-dependent classes."""
    _lazy = {
        "SeparableNetwork": ".core.network",
        "JCParameterLayer": ".core.jc_layer",
        "compute_data_loss": ".core.losses",
        "compute_physics_loss": ".core.losses",
        "EMANormalizer": ".core.ema_normalizer",
        "JCPINNTrainer": ".core.training",
        "TrainingResult": ".core.training",
        "ModelAssessor": ".assessment.model_assessor",
        "HessianUncertainty": ".assessment.uncertainty",
        "SurfaceGenerator": ".assessment.surfaces",
        # Forward solver (model_io)
        "MaterialProperties": ".model_io",
        "BarConfig": ".model_io",
        "SpecimenGeometry": ".model_io",
        "PulseShaperConfig": ".model_io",
        "StrikerPulse": ".model_io",
        "MeasuredPulse": ".model_io",
        "load_constitutive_model": ".model_io",
        "material_from_dataset": ".model_io",
        # Forward solver (forward_solver)
        "ConstitutivePredictionResult": ".forward_solver",
        "SHPBPredictionResult": ".forward_solver",
        "constitutive_predict": ".forward_solver",
        "shpb_predict": ".forward_solver",
        # Ensemble
        "EnsembleConfig": ".ensemble",
        "EnsembleRunner": ".ensemble",
        "EnsembleResult": ".ensemble",
        "SeedResult": ".ensemble",
        "EnsembleTTLWriter": ".ensemble_writer",
        # Ensemble predictor
        "EnsemblePredictor": ".ensemble_predictor",
        "EnsemblePrediction": ".ensemble_predictor",
        "Mode1Curve": ".ensemble_predictor",
        "Mode2Curve": ".ensemble_predictor",
    }
    if name in _lazy:
        import importlib
        mod = importlib.import_module(_lazy[name], __package__)
        return getattr(mod, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
