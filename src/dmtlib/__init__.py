from importlib import import_module, metadata
from types import ModuleType

try:
    __version__ = metadata.version(__name__)
except metadata.PackageNotFoundError:  # imported from a source tree, not installed
    __version__ = "unknown"

from . import libdmt as _libdmt
from .dedisperse import Dedispersed, dedisperse, dispersion_delay
from .libdmt import (
    CANDIDATE_FLAG_MASK_TRANSITION,
    CANDIDATE_FLAG_STAGGERED,
    CANDIDATE_FLAG_TRAPEZOID,
    DDMT,
    DDMTFFT,
    FDMT,
    FDMTFFT,
    SDMT,
    BasebandDechirp,
    BasebandDechirpConfig,
    BasebandDechirpMemoryUsage,
    BasebandFilterbank,
    BasebandFilterbankConfig,
    BasebandFilterbankMemoryUsage,
    BasebandFormat,
    BasebandMemoryUsage,
    BeamState,
    BeamStorage,
    BoxcarConfig,
    BoxcarPlanePlan,
    BoxcarResult,
    BoxcarScreenMode,
    CohFDMT,
    CohFDMTBoxcar,
    CohFDMTBoxcarConfig,
    CohFDMTBoxcarMemoryUsage,
    CohFDMTBoxcarPlanEstimate,
    CohFDMTConfig,
    CohFDMTMemoryUsage,
    CohFDMTPlan,
    CohFDMTPlanEstimate,
    DDMTFFTMemoryEstimate,
    DDMTFFTMemoryUsage,
    DDMTMemoryEstimate,
    DDMTMemoryUsage,
    DDMTPlan,
    FDMTBoxcar,
    FDMTBoxcarMemoryEstimate,
    FDMTBoxcarMemoryUsage,
    FDMTComplexity,
    FDMTFFTBoxcar,
    FDMTMemoryEstimate,
    FDMTMemoryUsage,
    FDMTPlan,
    FFTPlanner,
    LevinConfig,
    MemoryBudgetError,
    OverflowPolicy,
    PeakFindingMode,
    add_frb_track,
    available_backends,
    build_info,
    calculate_snr_loss,
    compute_fdmt,
    compute_fdmt_fft,
    export_fft_wisdom,
    forget_fft_wisdom,
    generate_box_width_trials,
    generate_dm_grid,
    generate_levin_dm_grid,
    get_fft_planner,
    import_fft_wisdom,
    pack_baseband,
    set_fft_planner,
    simulate_baseband,
)
from .sigproc import Band, sigproc_band, to_ascending


def __getattr__(name: str) -> ModuleType:
    """Import :mod:`dmtlib.sensitivity` when it is first used (it loads numba)."""
    if name == "sensitivity":
        return import_module(".sensitivity", __name__)
    msg = f"module {__name__!r} has no attribute {name!r}"
    raise AttributeError(msg)


_LOG_LEVELS = {"off": 0, "debug": 1}


def set_log_level(level: str) -> None:
    """Set dmt's process-wide log level: ``"off"`` (default) or ``"debug"``.

    ``"debug"`` writes construction-time details (plan parameters, FFT plans,
    CUDA fusion geometry) to stderr. ``execute()`` never logs, and errors are
    raised as exceptions. For a description of a plan or engine, print its
    ``summary()``.
    """
    try:
        value = _LOG_LEVELS[level]
    except KeyError:
        msg = f"log level must be one of {sorted(_LOG_LEVELS)}, got {level!r}"
        raise ValueError(msg) from None
    _libdmt._set_log_level(value)  # noqa: SLF001 - our own extension


def get_log_level() -> str:
    """Return dmt's current log level (``"off"`` or ``"debug"``)."""
    value = _libdmt._get_log_level()  # noqa: SLF001
    return next(name for name, v in _LOG_LEVELS.items() if v == value)


__all__ = [
    "CANDIDATE_FLAG_MASK_TRANSITION",
    "CANDIDATE_FLAG_STAGGERED",
    "CANDIDATE_FLAG_TRAPEZOID",
    "DDMT",
    "DDMTFFT",
    "FDMT",
    "FDMTFFT",
    "SDMT",
    "Band",
    "BasebandDechirp",
    "BasebandDechirpConfig",
    "BasebandDechirpMemoryUsage",
    "BasebandFilterbank",
    "BasebandFilterbankConfig",
    "BasebandFilterbankMemoryUsage",
    "BasebandFormat",
    "BasebandMemoryUsage",
    "BeamState",
    "BeamStorage",
    "BoxcarConfig",
    "BoxcarPlanePlan",
    "BoxcarResult",
    "BoxcarScreenMode",
    "CohFDMT",
    "CohFDMTBoxcar",
    "CohFDMTBoxcarConfig",
    "CohFDMTBoxcarMemoryUsage",
    "CohFDMTBoxcarPlanEstimate",
    "CohFDMTConfig",
    "CohFDMTMemoryUsage",
    "CohFDMTPlan",
    "CohFDMTPlanEstimate",
    "DDMTFFTMemoryEstimate",
    "DDMTFFTMemoryUsage",
    "DDMTMemoryEstimate",
    "DDMTMemoryUsage",
    "DDMTPlan",
    "Dedispersed",
    "FDMTBoxcar",
    "FDMTBoxcarMemoryEstimate",
    "FDMTBoxcarMemoryUsage",
    "FDMTComplexity",
    "FDMTFFTBoxcar",
    "FDMTMemoryEstimate",
    "FDMTMemoryUsage",
    "FDMTPlan",
    "FFTPlanner",
    "LevinConfig",
    "MemoryBudgetError",
    "OverflowPolicy",
    "PeakFindingMode",
    "add_frb_track",
    "available_backends",
    "build_info",
    "calculate_snr_loss",
    "compute_fdmt",
    "compute_fdmt_fft",
    "dedisperse",
    "dispersion_delay",
    "export_fft_wisdom",
    "forget_fft_wisdom",
    "generate_box_width_trials",
    "generate_dm_grid",
    "generate_levin_dm_grid",
    "get_fft_planner",
    "get_log_level",
    "import_fft_wisdom",
    "pack_baseband",
    "set_fft_planner",
    "set_log_level",
    "sigproc_band",
    "simulate_baseband",
    "to_ascending",
]
