"""Use the same model for standalone inference and BasicSR training."""
from codssr import CoDSSR
from basicsr.utils.registry import ARCH_REGISTRY

ARCH_REGISTRY.register(CoDSSR)
