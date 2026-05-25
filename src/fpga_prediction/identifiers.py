from __future__ import annotations

from pathlib import Path
from typing import Any


def route_seed(row: dict[str, Any]) -> int | None:
    return row.get("metadata", {}).get("route_seed")


def sample_id(
    design_id: str,
    target_clock_mhz: float,
    route_seed: int | None = None,
) -> str:
    suffix = str(target_clock_mhz).replace(".", "p")
    identifier = f"{design_id}@{suffix}mhz"
    if route_seed is not None:
        identifier += f"@seed{route_seed}"
    return identifier


def sample_id_for_row(row: dict[str, Any]) -> str:
    return sample_id(
        row["design_id"],
        row["target_clock_mhz"],
        route_seed=route_seed(row),
    )


def frequency_dir_name(frequency_mhz: float) -> str:
    frequency = float(frequency_mhz)
    if frequency.is_integer():
        return f"{int(frequency)}mhz"
    return f"{str(frequency).replace('.', 'p')}mhz"


def run_directory(
    root: str | Path,
    *,
    design_id: str,
    target_clock_mhz: float,
    route_seed: int | None,
) -> Path:
    frequency_dir = frequency_dir_name(target_clock_mhz)
    if route_seed is None:
        return Path(root) / frequency_dir / design_id
    return Path(root) / f"seed_{route_seed}" / frequency_dir / design_id


def run_key(
    design_id: str,
    target_clock_mhz: float,
    *,
    route_seed: int | None,
) -> tuple[str, float, int | None]:
    return design_id, float(target_clock_mhz), route_seed
