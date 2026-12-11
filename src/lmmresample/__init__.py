"""Resampling inference for linear mixed models of trial-structured time series."""

from .exchange import Exchange, exch_free, exch_signflip, exch_within
from .formula import parse_formula
from .lmm import ConvergenceWarning, LMMResult, build_design, fit_design, lmer
from .boot import BootResult, boot_ci
from .maxt import MaxtResult, PermSpec, perm_maxt, perm_spec
from .perm import ConfoundingWarning, PermResult, perm_test
from .splines import centred_ns, ns

__version__ = "0.0.1.dev0"

__all__ = [
    "lmer", "LMMResult", "build_design", "fit_design", "parse_formula",
    "perm_test", "PermResult", "Exchange", "exch_free", "exch_within", "exch_signflip",
    "ConvergenceWarning", "ConfoundingWarning", "perm_maxt", "perm_spec",
    "PermSpec", "MaxtResult", "boot_ci", "BootResult", "centred_ns", "ns",
]
