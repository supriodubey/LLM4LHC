"""
Logging setup for the JetLLM project.

Provides a centralized logger (``LOGGER``) used across the entire codebase.
Log messages are initially buffered in a ``MemoryHandler`` (capacity 100) so
that early startup messages are not lost before the final log destination
(file, console, etc.) is attached.  The ``LOGGING_INITIALIZED`` flag is set
to ``True`` elsewhere once the permanent handler is configured.

In addition, this module provides per-component child loggers that write to
dedicated files under ``{run_dir}/logs/``:

  * ``logs/model.log``                  -- full parameter table
  * ``logs/optimizer.log``              -- per-group optimizer details
  * ``logs/processes/{name}.log``       -- per-process dataset / sampling chatter
  * ``logs/classifiers/{name}.log``     -- per-classifier training lifecycle

Use ``get_component_logger(component, name=None)`` to obtain a child logger.
Child loggers do *not* propagate to the main ``LOGGER`` (``propagate=False``),
so their lines stay out of ``out_{run_idx}.log``.

Also exposes ``log_uncaught_exceptions`` which can be installed as
``sys.excepthook`` to ensure that unhandled exceptions are captured in the
log before the process exits.
"""

import logging
import logging.handlers
from pathlib import Path

# Uniform log format: [timestamp LEVEL] message
FORMATTER = logging.Formatter(
    "[%(asctime)-19.19s %(levelname)-1.1s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S"
)

# Buffer early log records until a permanent handler is attached
MEMORY_HANDLER = logging.handlers.MemoryHandler(capacity=100)
MEMORY_HANDLER.setFormatter(FORMATTER)

# Central logger instance used throughout the project
LOGGER = logging.getLogger("JetLLM")
LOGGER.setLevel(logging.DEBUG)
LOGGER.addHandler(MEMORY_HANDLER)

# Will be flipped to True once the final handler (file/stream) is configured
LOGGING_INITIALIZED = False

# Per-component child-logger machinery (set by ``init_logger``).
_RUN_DIR: Path | None = None
_IS_RANK0: bool = False
_SAVE: bool = False
_COMPONENT_LOGGERS: dict[tuple[str, str | None], logging.Logger] = {}
_VALID_COMPONENTS = ("process", "classifier", "model", "optimizer")


def init_logger(run_dir, run_idx: int, *, is_rank0: bool, save: bool) -> logging.FileHandler | None:
    """Attach the main file handler and cache rank/run-dir for child loggers.

    Returns the attached ``FileHandler`` (or ``None`` if no file handler was
    created, e.g. on non-rank-0 processes or when ``save=False``).  The
    caller is responsible for the stream handler and the ``MemoryHandler``
    flush — this function only owns the run-rooted file destinations.

    Safe to call twice in the same process (e.g. ray-tune): closes and
    detaches all previously created child-logger file handlers first so
    that subsequent runs do not bleed into earlier files.
    """
    global _RUN_DIR, _IS_RANK0, _SAVE
    _reset_component_loggers()
    _RUN_DIR = Path(run_dir)
    _IS_RANK0 = bool(is_rank0)
    _SAVE = bool(save)

    if not (_IS_RANK0 and _SAVE):
        return None
    fh = logging.FileHandler(_RUN_DIR / f"out_{run_idx}.log")
    fh.setFormatter(FORMATTER)
    fh.setLevel(logging.DEBUG)
    LOGGER.addHandler(fh)
    return fh


def get_component_logger(component: str, name: str | None = None) -> logging.Logger:
    """Return a cached child logger that writes to its own file.

    ``component`` must be one of ``{"process", "classifier", "model",
    "optimizer"}``.  ``process`` and ``classifier`` require a ``name``
    (used as the file stem); ``model`` and ``optimizer`` ignore ``name``.

    On non-rank-0 processes (or when ``save=False``, or before
    ``init_logger`` ran) the returned logger is silent (NullHandler only),
    so call sites do not need rank guards.

    Repeated calls return the *same* logger instance — no duplicate
    handlers are attached.  ``propagate=False`` keeps these lines out of
    the main ``out_{run_idx}.log``.
    """
    if component not in _VALID_COMPONENTS:
        raise ValueError(
            f"unknown component {component!r}; valid: {sorted(_VALID_COMPONENTS)}"
        )
    if component in ("process", "classifier") and not name:
        raise ValueError(f"{component!r} child logger requires a non-empty name")
    if component in ("model", "optimizer"):
        name = None  # ignored — single file per component

    key = (component, name)
    cached = _COMPONENT_LOGGERS.get(key)
    if cached is not None:
        return cached

    log_name = f"JetLLM.{component}" + (f".{name}" if name else "")
    lg = logging.getLogger(log_name)
    lg.setLevel(logging.DEBUG)
    lg.propagate = False
    # Drop any handlers a previous incarnation might have left attached
    # (defensive — helpers below also clean up on re-init).
    for h in list(lg.handlers):
        lg.removeHandler(h)

    # English plural for the per-instance subdirectory; "process" -> "processes",
    # not "processs". Naive ``f"{component}s"`` would produce the wrong name.
    _SUBDIRS = {"process": "processes", "classifier": "classifiers"}

    if _IS_RANK0 and _SAVE and _RUN_DIR is not None:
        if component in _SUBDIRS:
            path = _RUN_DIR / "logs" / _SUBDIRS[component] / f"{name}.log"
        else:
            path = _RUN_DIR / "logs" / f"{component}.log"
        path.parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(path)
        fh.setFormatter(FORMATTER)
        fh.setLevel(logging.DEBUG)
        lg.addHandler(fh)
    else:
        lg.addHandler(logging.NullHandler())

    _COMPONENT_LOGGERS[key] = lg
    return lg


def _reset_component_loggers() -> None:
    """Close and detach every cached child-logger handler.

    Called from ``init_logger`` so that a second run in the same process
    does not keep writing to the previous run's files.
    """
    global _COMPONENT_LOGGERS
    for lg in _COMPONENT_LOGGERS.values():
        for h in list(lg.handlers):
            try:
                h.close()
            finally:
                lg.removeHandler(h)
    _COMPONENT_LOGGERS = {}


def log_uncaught_exceptions(exc_type, exc_value, exc_traceback):
    """Log unhandled exceptions so they appear in the log file.

    Intended to be installed via ``sys.excepthook = log_uncaught_exceptions``.
    """
    LOGGER.critical("Uncaught exception", exc_info=(exc_type, exc_value, exc_traceback))
