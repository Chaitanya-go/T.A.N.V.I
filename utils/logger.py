import logging
import sys
from colorama import init, Fore, Style

# Initialize colorama
init(autoreset=True)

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

def get_logger(name: str) -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        logger.setLevel(logging.INFO)
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setFormatter(ColoredFormatter(datefmt="%H:%M:%S"))
        logger.addHandler(console_handler)
    return logger
