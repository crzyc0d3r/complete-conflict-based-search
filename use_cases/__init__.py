"""Practical real-world operational use cases powered by Complete Conflict-Based Search (CBS*)."""

from __future__ import annotations

from types import MappingProxyType
from typing import Any, Callable, Mapping

from . import fab_oht_interchange, hospital_courier_staging, warehouse_amr_dispatch
from .fab_oht_interchange import (
    FabRailLayout,
    FOUPTransfer,
    audit_oht_rail_saturation,
    build_default_fab_scenarios,
    run_fab_oht_interchange,
    schedule_oht_interchange,
)
from .hospital_courier_staging import (
    CourierOrder,
    HospitalWingLayout,
    build_default_hospital_scenarios,
    compare_courier_objectives,
    coordinate_dock_yield,
    run_hospital_courier_staging,
    stage_airlock_waves,
)
from .warehouse_amr_dispatch import (
    AMRMission,
    WarehouseFloor,
    audit_and_remediate_warehouse_batch,
    build_default_warehouse_scenarios,
    plan_warehouse_dispatch,
    run_warehouse_amr_dispatch,
)

UseCaseRunner = Callable[[], dict[str, Any]]

USE_CASE_REGISTRY: tuple[Mapping[str, Any], ...] = (
    MappingProxyType(
        {
            "slug": warehouse_amr_dispatch.SLUG,
            "title": warehouse_amr_dispatch.TITLE,
            "summary": warehouse_amr_dispatch.SUMMARY,
            "module": "use_cases/warehouse_amr_dispatch.py",
            "runner": run_warehouse_amr_dispatch,
        }
    ),
    MappingProxyType(
        {
            "slug": fab_oht_interchange.SLUG,
            "title": fab_oht_interchange.TITLE,
            "summary": fab_oht_interchange.SUMMARY,
            "module": "use_cases/fab_oht_interchange.py",
            "runner": run_fab_oht_interchange,
        }
    ),
    MappingProxyType(
        {
            "slug": hospital_courier_staging.SLUG,
            "title": hospital_courier_staging.TITLE,
            "summary": hospital_courier_staging.SUMMARY,
            "module": "use_cases/hospital_courier_staging.py",
            "runner": run_hospital_courier_staging,
        }
    ),
)

USE_CASE_SLUGS: tuple[str, ...] = tuple(str(entry["slug"]) for entry in USE_CASE_REGISTRY)


def get_use_case_runner(slug: str) -> UseCaseRunner:
    """Resolve a registered use-case runner callable by its slug."""
    if not isinstance(slug, str) or not slug.strip():
        raise ValueError(f"Use-case slug must be a non-empty string, got {slug!r}.")
    for entry in USE_CASE_REGISTRY:
        if entry["slug"] == slug:
            return entry["runner"]  # type: ignore[return-value]
    raise KeyError(
        f"Unknown use case {slug!r}. Available use cases: {', '.join(USE_CASE_SLUGS)}."
    )


def run_use_case(slug: str) -> dict[str, Any]:
    """Execute a single registered practical use case by slug and return its structured output."""
    runner = get_use_case_runner(slug)
    return runner()


def run_all_use_cases() -> dict[str, Any]:
    """Execute all registered practical use cases in deterministic order."""
    return {
        "use_cases": [entry["runner"]() for entry in USE_CASE_REGISTRY],
    }


__all__ = [
    "AMRMission",
    "CourierOrder",
    "FOUPTransfer",
    "FabRailLayout",
    "HospitalWingLayout",
    "USE_CASE_REGISTRY",
    "USE_CASE_SLUGS",
    "WarehouseFloor",
    "audit_and_remediate_warehouse_batch",
    "audit_oht_rail_saturation",
    "build_default_fab_scenarios",
    "build_default_hospital_scenarios",
    "build_default_warehouse_scenarios",
    "compare_courier_objectives",
    "coordinate_dock_yield",
    "get_use_case_runner",
    "plan_warehouse_dispatch",
    "run_all_use_cases",
    "run_fab_oht_interchange",
    "run_hospital_courier_staging",
    "run_use_case",
    "run_warehouse_amr_dispatch",
    "schedule_oht_interchange",
    "stage_airlock_waves",
]
