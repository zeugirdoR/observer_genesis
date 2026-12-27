"""Observer Genesis from the Theory of Ignorance (TOI)."""

from .toi_geometry import (
    hellinger_div_bern,
    droplet_1d_mass_and_barycenter,
    kt_code_length_bits,
    lorentzian_cone_diagnostics,
    dimension_pincer_diagnostics,
)
from .observer import BitObserver, ObserverDAG, Blackboard, GateNode
from .meta_simmy import EvolutionConfig, run_observer_genesis

__all__ = [
    "hellinger_div_bern",
    "droplet_1d_mass_and_barycenter",
    "kt_code_length_bits",
    "lorentzian_cone_diagnostics",
    "dimension_pincer_diagnostics",
    "BitObserver",
    "ObserverDAG",
    "Blackboard",
    "GateNode",
    "EvolutionConfig",
    "run_observer_genesis",
]
