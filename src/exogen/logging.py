"""Logging setup for EXOGEN entry points."""

import logging
import time

from exogen.config import Settings


def configure_logging(settings: Settings) -> None:
    """Configure the EXOGEN logger once, with timestamps in UTC."""
    logger = logging.getLogger("exogen")
    logger.setLevel(settings.log_level)
    if logger.handlers:
        return

    formatter = logging.Formatter(
        fmt="%(asctime)sZ %(levelname)s %(name)s %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S",
    )
    formatter.converter = time.gmtime

    handler = logging.StreamHandler()
    handler.setFormatter(formatter)
    logger.addHandler(handler)
    logger.propagate = False
