from __future__ import annotations

from functools import lru_cache
from importlib.resources import files


@lru_cache
def load_package_text(package: str, name: str, *, suffix: str) -> str:
    """Load one flat packaged text resource with traversal protection and caching."""

    if not suffix.startswith("."):
        raise ValueError("resource suffix must start with a dot")
    if not name.endswith(suffix) or "/" in name or "\\" in name:
        raise ValueError(f"resource name must be one local {suffix} filename")
    return files(package).joinpath(name).read_text(encoding="utf-8").strip()
