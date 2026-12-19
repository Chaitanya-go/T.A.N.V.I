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
        DEFAULT_LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
        handler = RotatingFileHandler(
            str(DEFAULT_LOG_FILE),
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
