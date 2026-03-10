"""JC-PINN: Physics-Informed Neural Network for Johnson-Cook calibration.

Torch-dependent modules are imported lazily to allow using config/writers
without a PyTorch installation.
"""

# Non-torch modules (always available)
from .config import TrainingConfig
from .logger import TrainingLogger
from .ttl_writer import CalibrationTTLWriter
from .json_writer import TrainingCardWriter


def __getattr__(name):
    """Lazy import for torch-dependent classes."""
    _lazy = {
        "JCPINNNetwork": ".network",
        "JCParameterLayer": ".jc_layer",
        "compute_data_loss": ".losses",
        "compute_physics_loss": ".losses",
        "compute_energy_loss": ".losses",
        "compute_reg_loss": ".losses",
        "EMANormalizer": ".ema_normalizer",
        "CollocationSampler": ".collocation",
        "JCPINNTrainer": ".training",
        "TrainingResult": ".training",
        "ModelAssessor": ".assessment",
        "HessianUncertainty": ".uncertainty",
        "SurfaceGenerator": ".surfaces",
    }
    if name in _lazy:
        import importlib
        mod = importlib.import_module(_lazy[name], __package__)
        return getattr(mod, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
