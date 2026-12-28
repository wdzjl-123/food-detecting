import os
import logging
import torch.distributed as dist

def setup_logger(name, log_dir='logs'):
    """
    Set up a logger that logs to both a file and the console.
    Only logs from the main process in a distributed setting.
    """
    # Only configure the logger if it hasn't been configured already
    if name in logging.Logger.manager.loggerDict:
        return logging.getLogger(name)

    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)

    # Don't propagate to the root logger
    logger.propagate = False

    # Create log directory if it doesn't exist
    os.makedirs(log_dir, exist_ok=True)

    # Create a file handler
    log_file = os.path.join(log_dir, f'{name}.log')
    file_handler = logging.FileHandler(log_file, mode='w')
    file_handler.setLevel(logging.INFO)

    # Create a console handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)

    # Create a formatter and set it for both handlers
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    file_handler.setFormatter(formatter)
    console_handler.setFormatter(formatter)

    # Add the handlers to the logger
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)

    # In a distributed environment, only log from the main process
    if dist.is_available() and dist.is_initialized() and dist.get_rank() != 0:
        logger.setLevel(logging.WARNING) # Or any level higher than INFO
        for handler in logger.handlers:
            handler.setLevel(logging.WARNING)

    return logger
