"""Resampling inference for linear mixed models of trial-structured time series."""

from .formula import parse_formula
from .lmm import LMMResult, build_design, fit_design, lmer

__version__ = "0.0.1.dev0"

__all__ = ["lmer", "LMMResult", "build_design", "fit_design", "parse_formula"]
