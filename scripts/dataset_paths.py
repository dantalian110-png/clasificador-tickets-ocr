"""Central dataset path configuration, validated only when explicitly requested."""
import os
from pathlib import Path


def get_sroie_root():
    """Return the SROIE root from SROIE_ROOT or raise a clear runtime error."""
    raw = os.environ.get("SROIE_ROOT", "").strip()
    if not raw:
        raise RuntimeError(
            "SROIE_ROOT no está definida. Configúrala con la carpeta raíz de SROIE, "
            "que debe contener train/ y test/."
        )
    root = Path(raw).expanduser()
    if not root.is_dir():
        raise RuntimeError(f"SROIE_ROOT no apunta a una carpeta existente: {root}")
    if not (root / "train").is_dir() or not (root / "test").is_dir():
        raise RuntimeError(
            f"SROIE_ROOT debe contener las carpetas train/ y test/: {root}"
        )
    return root.resolve()
