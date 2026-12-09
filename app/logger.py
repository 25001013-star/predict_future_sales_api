"""Registro (logs) del API en un solo archivo: ``logs/api.log``."""

from __future__ import annotations

import logging

from app.config import LOG_DIR, LOG_PATH

FORMATO = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"


def configurar_logger(nombre: str = "api") -> logging.Logger:
    """Crea (una sola vez) el logger que escribe en archivo y en consola.

    Args:
        nombre: Nombre del logger.

    Returns:
        El logger configurado.
    """
    logger = logging.getLogger(nombre)
    if logger.handlers:
        return logger
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    logger.setLevel(logging.INFO)
    formato = logging.Formatter(FORMATO, datefmt="%Y-%m-%d %H:%M:%S")
    archivo = logging.FileHandler(LOG_PATH, encoding="utf-8")
    archivo.setFormatter(formato)
    consola = logging.StreamHandler()
    consola.setFormatter(formato)
    logger.addHandler(archivo)
    logger.addHandler(consola)
    logger.propagate = False
    return logger
