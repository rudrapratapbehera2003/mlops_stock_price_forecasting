from datetime import date
import os
import logging
from logging.handlers import RotatingFileHandler

def get_logger(module_name:str) -> logging.Logger:
    logger = logging.getLogger(module_name)

    if logger.hasHandlers():
        return logger
    
    logger.setLevel(logging.INFO)

    log_format = logging.Formatter(
        "[%(asctime)s] %(levelname)s [%(name)s:%(lineno)d] - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )

    console_handler = logging.StreamHandler()
    console_handler.setFormatter(log_format)
    logger.addHandler(console_handler)

    # FIle handler (Persistently saves logs to disk)
    log_dir = "artifacts/logs"
    os.makedirs(log_dir, exist_ok=True)
    log_file_path = os.path.join(log_dir, "pipeline.log")

    file_handler = RotatingFileHandler(
        log_file_path, maxBytes=10*1024*1024, backupCount=5, encoding="utf-8"
    )
    file_handler.setFormatter(log_format)
    logger.addHandler(file_handler)

    return logger
