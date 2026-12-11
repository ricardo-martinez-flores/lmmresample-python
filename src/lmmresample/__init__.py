"""Resampling inference for linear mixed models of trial-structured time series."""

from .exchange import Exchange, exch_free, exch_signflip, exch_within
from .formula import parse_formula
from .lmm import ConvergenceWarning, LMMResult, build_design, fit_design, lmer
from .boot import BootResult, boot_ci
from .calibrate import CalibrationResult, perm_calibrate
from .diagnostics import diag_acf, diag_agreement, diag_loso, diag_timecourse
from .maxt import MaxtResult, PermSpec, perm_maxt, perm_spec
from .pairwise import PairwiseResult, perm_pairwise
from .perm import ConfoundingWarning, PermResult, perm_test
from .simulate import sim_blocks
from .splines import centred_ns, ns

__version__ = "0.0.1.dev0"

__all__ = [
    "lmer", "LMMResult", "build_design", "fit_design", "parse_formula",
    "perm_test", "PermResult", "Exchange", "exch_free", "exch_within", "exch_signflip",
    "ConvergenceWarning", "ConfoundingWarning", "perm_maxt", "perm_spec",
    "PermSpec", "MaxtResult", "boot_ci", "BootResult", "centred_ns", "ns",
    "perm_pairwise", "PairwiseResult", "perm_calibrate", "CalibrationResult",
    "diag_acf", "diag_timecourse", "diag_loso", "diag_agreement", "sim_blocks",
]
