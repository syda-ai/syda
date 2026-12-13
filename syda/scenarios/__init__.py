"""Scenario-driven generation public API."""

from .engine import ScenarioEngine, ScenarioValidationError, TableGenerator
from .models import (
    ScenarioBinding,
    ScenarioCheck,
    ScenarioDefinition,
    ScenarioGenerationResult,
    ScenarioPath,
    ScenarioPlan,
    ScenarioPlanSummary,
    ScenarioStep,
    RecordRange,
    ViolationReport,
)

__all__ = [
    "ScenarioBinding",
    "ScenarioCheck",
    "ScenarioDefinition",
    "ScenarioEngine",
    "ScenarioValidationError",
    "ScenarioGenerationResult",
    "ScenarioPath",
    "ScenarioPlan",
    "ScenarioPlanSummary",
    "ScenarioStep",
    "RecordRange",
    "TableGenerator",
    "ViolationReport",
]
