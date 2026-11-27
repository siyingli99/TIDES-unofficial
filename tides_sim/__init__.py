"""TIDES event generator: unofficial re-implementation from the paper.

Thirgood, Ghosh and Hadfield, "TIDES: Time-Derivative Event Simulation via Deformable Reconstruction",
arXiv:2606.02058 (official code: https://github.com/ThirgoodC/TIDES).  Only the event generator is re-implemented; it consumes the same
continuous-time renderer (L, dL/dt, alpha, dalpha/dt, contributor count) that every other
simulator in the EvRoot benchmarks uses, exactly as in the TIDES evaluation protocol.
"""
from .solver import TidesConfig, simulate_tides  # noqa: F401
