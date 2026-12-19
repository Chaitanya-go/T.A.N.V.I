import logging
import os
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path
from colorama import init, Fore, Style

# Initialize colorama
init(autoreset=True)

from tanvi.paths import PROJECT_ROOT  # noqa: E402  (single anchor)
DEFAULT_LOG_FILE = PROJECT_ROOT / "data" / "logs" / "tanvi.log"


def _log_file_path() -> Path:
    """TANVI_LOG_FILE overrides the log location (the test suite uses it to keep tests out of the real log)."""
    override = os.getenv("TANVI_LOG_FILE", "").strip()
    return Path(override) if override else DEFAULT_LOG_FILE


def is_diagnostic_logging_enabled() -> bool:
    """Explicit opt-in for verbose transcript/payload logging."""
    return os.getenv("TANVI_DIAGNOSTIC_LOGGING", "").strip().lower() in ("1", "true", "yes", "on")


def redact_sensitive_text(text: object, label: str = "text") -> str:
    """Redacts free-form user/assistant payloads unless diagnostic logging is opted in."""
    if text is None:
        return f"<{label}: none>"
    s = str(text)
    if is_diagnostic_logging_enabled():
        return s
    return f"<{label}: redacted len={len(s)}>"

_FILE_HANDLER = None
_TRANSCRIPT_LOGGER = None
_TRANSCRIPT_COLORS = {"You": Fore.CYAN + Style.BRIGHT, "TANVI": Fore.GREEN + Style.BRIGHT}


def is_terminal_transcript_enabled() -> bool:
    """The live conversation is shown in the terminal unless TANVI_HIDE_TRANSCRIPT=1 (e.g. while screen sharing)."""
    return os.getenv("TANVI_HIDE_TRANSCRIPT", "").strip().lower() not in ("1", "true", "yes", "on")


def _get_transcript_logger() -> logging.Logger:
    """Console-only logger: transcript lines never reach data/logs/tanvi.log."""
    global _TRANSCRIPT_LOGGER
    if _TRANSCRIPT_LOGGER is None:
        lg = logging.getLogger("tanvi.transcript")
        lg.setLevel(logging.INFO)
        lg.propagate = False
        if not lg.handlers:
            handler = logging.StreamHandler(sys.stdout)
            handler.setFormatter(logging.Formatter("%(message)s"))
            lg.addHandler(handler)
        _TRANSCRIPT_LOGGER = lg
    return _TRANSCRIPT_LOGGER


def show_transcript(speaker: str, text: object) -> None:
    """
    Prints one line of the conversation ("You: ..." / "TANVI: ...") to the terminal only.
    The log file keeps its redacted form unless TANVI_DIAGNOSTIC_LOGGING is enabled.
    """
    if text is None or not is_terminal_transcript_enabled():
        return
    s = str(text).strip()
    if not s:
        return
    color = _TRANSCRIPT_COLORS.get(speaker, Fore.WHITE)
    try:
        _get_transcript_logger().info(f"{color}{speaker}:{Style.RESET_ALL} {s}")
    except Exception:
        pass


class ColoredFormatter(logging.Formatter):
    COLORS = {
        'WAKE': Fore.CYAN,
        'STT': Fore.MAGENTA,
        'LLM': Fore.GREEN,
        'TTS': Fore.YELLOW,
        'ORCH': Fore.BLUE,
        'ERROR': Fore.RED + Style.BRIGHT,
        'WARNING': Fore.YELLOW + Style.BRIGHT,
    }

    def format(self, record):
        log_color = self.COLORS.get(record.name, Fore.WHITE)
        if record.levelno >= logging.ERROR:
            log_color = self.COLORS['ERROR']
        elif record.levelno == logging.WARNING:
            log_color = self.COLORS['WARNING']

        time_str = self.formatTime(record, self.datefmt)
        prefix = f"{log_color}[{record.name}]{Style.RESET_ALL}"
        return f"{time_str} {prefix} {record.getMessage()}"


def _get_shared_file_handler() -> logging.Handler:
    global _FILE_HANDLER
    if _FILE_HANDLER is None:
        log_file = _log_file_path()
        log_file.parent.mkdir(parents=True, exist_ok=True)
        handler = RotatingFileHandler(
            str(log_file),
            maxBytes=2 * 1024 * 1024,
            backupCount=3,
            encoding="utf-8",
        )
        handler.setFormatter(
            logging.Formatter("%(asctime)s [%(levelname)s] [%(name)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
        )
        _FILE_HANDLER = handler
    return _FILE_HANDLER


def configure_root_logging(level: int = logging.INFO):
    """Ensures module loggers using logging.getLogger(__name__) are never silently dropped."""
    root = logging.getLogger()
    root.setLevel(level)
    if not root.handlers:
        console = logging.StreamHandler(sys.stdout)
        console.setFormatter(ColoredFormatter(datefmt="%H:%M:%S"))
        root.addHandler(console)
    file_handler = _get_shared_file_handler()
    if file_handler not in root.handlers:
        root.addHandler(file_handler)


def get_logger(name: str) -> logging.Logger:
    configure_root_logging()
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setFormatter(ColoredFormatter(datefmt="%H:%M:%S"))
        logger.addHandler(console_handler)
        logger.addHandler(_get_shared_file_handler())
        logger.propagate = False
    return logger
