"""Working exports shared by the encoder and its worker processes."""
import os
from pathlib import Path


def exports_directory():
    data = os.environ.get("MODMAGIC_DATA_DIR")
    return (Path(data) if data else Path(__file__).resolve().parents[1]) / "exports"
