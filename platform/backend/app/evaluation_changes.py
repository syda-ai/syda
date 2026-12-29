"""Add, change and remove a scenario's evaluations: its checks and the built-in evaluations' settings.

The chat agent uses this so "add a check that…", "turn off the privacy check" and
"make the date check must pass" change only what was asked, and the chat can show
what changed and undo it.
"""
from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

EVALUATION_KEYS = (
    "statistical_similarity", "semantic_correctness", "causal_consistency", "scenario_coverage",
    "privacy_leakage", "referential_integrity", "declared_rules", "document_completeness", "document_data", "document_review",
)
MUST_PASS_BY_DEFAULT = frozenset({"referential_integrity", "scenario_coverage"})

# What people call each built-in evaluation, as shown in Studio.
BUILT_IN_NAMES = {
    "referential_integrity": "Links between tables",
    "scenario_coverage": "Scenario mix",
    "semantic_correctness": "Column settings",
    "causal_consistency": "Dates and statuses in order",
    "declared_rules": "Your checks",
    "statistical_similarity": "Looks like your sample",
    "privacy_leakage": "No copied real rows",
    "document_completeness": "Documents complete",
    "document_data": "Documents show their data",
    "document_review": "Documents read by AI",
}

Mode = Literal["off", "report", "must_pass"]
MODE_WORDS = {"off": "Off", "report": "Report only", "must_pass": "Must pass"}


class CheckToAdd(BaseModel):
    """A check to add, or to replace the check with the same name."""

    model_config = ConfigDict(extra="forbid")

    check: dict[str, Any] = Field(description=(
        "One ScenarioCheck object: name plus kind-specific fields (see the checks section of the instructions)."
    ))
    meaning: str = Field(
        max_length=300,
        description="What the check means in plain words, as the user would say it, e.g. 'A member is born before they enroll'.",
    )
    mode: Optional[Mode] = Field(default=None, description="report (default) or must_pass.")


class DocumentReviewToAdd(BaseModel):
    """A rule about what documents say, read by the AI model on a sample of each run's documents."""

    model_config = ConfigDict(extra="forbid")

    name: str = Field(description="snake_case name, e.g. notes_mention_diagnosis")
    table: str = Field(description="The document table (one with a template), e.g. ClinicalNote")
    rule: str = Field(description="What every document must do, in the user's plain words")
    sample: int = Field(default=10, ge=1, le=50, description="Documents the model reads per run (each is one model call)")
    mode: Optional[Mode] = Field(default=None, description="report (default) or must_pass")


class SettingChange(BaseModel):
    model_config = ConfigDict(extra="forbid")

    target: str = Field(description=f"A built-in evaluation key ({', '.join(EVALUATION_KEYS)}) or the name of one of the scenario's checks.")
    mode: Mode


class EvaluationChange(BaseModel):
    """One change to a scenario's tests. Pass scenario_id when the chat has several scenarios."""

    model_config = ConfigDict(extra="forbid")

    scenario_id: Optional[str] = Field(default=None, description="Which scenario to change (its scenario_id). Required when the chat has several.")
    add_checks: list[CheckToAdd] = Field(default_factory=list, description="Checks to add, or to replace (same name).")
    add_document_reviews: list[DocumentReviewToAdd] = Field(
        default_factory=list,
        description="Rules about what documents say that only reading them can check, e.g. 'each note mentions the diagnosis'. Costs model calls.",
    )
    remove_checks: list[str] = Field(default_factory=list, description="Names of checks or document reviews to remove.")
    settings: list[SettingChange] = Field(default_factory=list, description="Built-in evaluations or checks to set to off, report or must_pass.")


def describe_check(check: dict[str, Any]) -> str:
    """A check as a sentence, the same way Studio shows it."""
    kind = check.get("kind")
    values = ", ".join(str(value) for value in check.get("values") or [])
    if kind == "allowed_values":
        return f"{check.get('table')}.{check.get('field')} is one of: {values}"
    if kind == "temporal_order":
        if check.get("chain"):
            return f"{' → '.join(check['chain'])} happen in this order"
        return f"{check.get('before')} comes {'strictly ' if check.get('strict') else ''}before {check.get('after')}"
    if kind == "absence_by_value":
        return f"No {check.get('absent_table')} row when {check.get('source')} is {check.get('value')}"
    if kind in ("state_machine", "state_transition"):
        moves = "; ".join(f"{a} → {' or '.join(b) if b else '(final)'}" for a, b in (check.get("transitions") or {}).items())
        return f"{check.get('table')}.{check.get('field')} changes only: {moves}"
    if kind == "semantic_invariant":
        if check.get("condition") and check.get("assertion"):
            return f"{check.get('table')}: if {check['condition']} then {check['assertion']}"
        return f"{check.get('table')}: {check.get('expression')} always holds"
    if kind == "custom_rule":
        return f"{check.get('table')}: {check.get('expression')}"
    if kind == "sum_matches":
        try:
            from syda.scenarios.models import ScenarioCheck

            return ScenarioCheck.model_validate(check).describe()
        except Exception:  # an old or hand-edited check still gets words
            return f"{check.get('total')} is the sum of {check.get('parts')} over its {str(check.get('parts')).split('.', 1)[0]} rows"
    return str(check.get("name", "check"))


def _check_key(name: str) -> str:
    return f"check:{name}"


def check_meaning(scenario: dict[str, Any], check: dict[str, Any]) -> str:
    setting = (scenario.get("evaluations") or {}).get(_check_key(str(check.get("name"))))
    meaning = setting.get("description") if isinstance(setting, dict) else None
    return meaning or describe_check(check)


def mode_of(scenario: dict[str, Any], key: str) -> Mode:
    setting = (scenario.get("evaluations") or {}).get(key) or {}
    if setting.get("enabled") is False:
        return "off"
    must = setting.get("mustPass")
    if must is None:
        must = key in MUST_PASS_BY_DEFAULT
    return "must_pass" if must else "report"


def _set_mode(evaluations: dict[str, Any], key: str, mode: Mode) -> None:
    setting = {k: v for k, v in (evaluations.get(key) or {}).items() if k not in ("enabled", "mustPass")}
    if mode == "off":
        setting["enabled"] = False
    must = mode == "must_pass"
    if must != (key in MUST_PASS_BY_DEFAULT) and mode != "off":
        setting["mustPass"] = must
    if setting:
        evaluations[key] = setting
    else:
        evaluations.pop(key, None)


def apply_changes(
    scenario: dict[str, Any],
    add: list[CheckToAdd] | None = None,
    remove: list[str] | None = None,
    settings: list[SettingChange] | None = None,
    reviews_to_add: list[DocumentReviewToAdd] | None = None,
) -> tuple[dict[str, Any], list[dict[str, str]], list[str]]:
    """Return (changed scenario, what changed in words, errors). Nothing changes when there are errors."""
    result = {**scenario, "checks": [dict(c) for c in scenario.get("checks") or []],
              "documentReviews": [dict(r) for r in scenario.get("documentReviews") or []],
              "evaluations": {k: dict(v) for k, v in (scenario.get("evaluations") or {}).items()}}
    checks, evaluations, reviews = result["checks"], result["evaluations"], result["documentReviews"]
    changes: list[dict[str, str]] = []
    errors: list[str] = []

    for name in remove or []:
        index = next((i for i, c in enumerate(checks) if c.get("name") == name), None)
        review_index = next((i for i, r in enumerate(reviews) if r.get("name") == name), None)
        if index is None and review_index is not None:
            removed_review = reviews.pop(review_index)
            changes.append({"action": "removed", "label": f"Read by AI: {removed_review.get('rule')}"})
            evaluations.pop(_check_key(name), None)
            continue
        if index is None:
            errors.append(f"There is no check named {name!r}. Checks: {', '.join(c.get('name', '') for c in checks) or 'none'}.")
            continue
        removed = checks.pop(index)
        changes.append({"action": "removed", "label": check_meaning(scenario, removed)})
        evaluations.pop(_check_key(name), None)

    for item in add or []:
        check = dict(item.check)
        name = str(check.get("name") or "").strip()
        if not name:
            errors.append("Each check needs a name, e.g. 'member_born_before_enrollment'.")
            continue
        index = next((i for i, c in enumerate(checks) if c.get("name") == name), None)
        if index is None:
            checks.append(check)
        else:
            checks[index] = check
        key = _check_key(name)
        setting = {k: v for k, v in (evaluations.get(key) or {}).items() if k != "description"}
        setting["description"] = item.meaning.strip()
        evaluations[key] = setting
        if item.mode:
            _set_mode(evaluations, key, item.mode)
        changes.append({
            "action": "changed" if index is not None else "added",
            "label": item.meaning.strip() or describe_check(check),
            "mode": MODE_WORDS[mode_of(result, key)],
        })

    templates = {table for table, schema in (scenario.get("schemas") or {}).items() if isinstance(schema, dict) and schema.get("__template__")}
    for item in reviews_to_add or []:
        if item.table not in templates:
            errors.append(
                f"{item.table!r} isn't a document table. Document tables: {', '.join(sorted(templates)) or 'none (add documents first)'}."
            )
            continue
        review = {"name": item.name.strip(), "table": item.table, "rule": item.rule.strip(), "sample": item.sample}
        index = next((i for i, r in enumerate(reviews) if r.get("name") == review["name"]), None)
        if index is None:
            reviews.append(review)
        else:
            reviews[index] = review
        key = _check_key(review["name"])
        if item.mode:
            _set_mode(evaluations, key, item.mode)
        changes.append({
            "action": "changed" if index is not None else "added",
            "label": f"Read by AI: {review['rule']} ({review['sample']} {item.table} documents per run)",
            "mode": MODE_WORDS[mode_of(result, key)],
        })

    names = {c.get("name") for c in checks}
    review_rules = {r.get("name"): r.get("rule") for r in reviews}
    for change in settings or []:
        target = change.target.strip()
        if target in EVALUATION_KEYS:
            key, label = target, BUILT_IN_NAMES[target]
        elif target in review_rules:
            key, label = _check_key(target), f"Read by AI: {review_rules[target]}"
            if change.mode == "off":
                errors.append(f"A document review can't be switched off; remove {target!r} or switch off document_review.")
                continue
        elif target in names:
            key = _check_key(target)
            check = next(c for c in checks if c.get("name") == target)
            label = check_meaning(result, check)
            if change.mode == "off":
                errors.append(f"A single check can't be switched off; remove {target!r} or switch off declared_rules.")
                continue
        else:
            errors.append(f"Unknown evaluation {target!r}. Use a built-in key ({', '.join(EVALUATION_KEYS)}) or a check name.")
            continue
        before = mode_of(result, key)
        if before == change.mode:
            continue
        _set_mode(evaluations, key, change.mode)
        changes.append({"action": "setting", "label": label, "mode": MODE_WORDS[change.mode]})

    if errors:
        return scenario, [], errors
    return result, changes, []


def summary(scenario: dict[str, Any]) -> dict[str, Any]:
    """What the scenario tests, for the agent: each built-in's mode and each check with its mode."""
    has_documents = any(isinstance(t, dict) and t.get("__template__") for t in (scenario.get("schemas") or {}).values())
    keys = [key for key in EVALUATION_KEYS if has_documents or not key.startswith("document_")]
    return {
        "built_in": {key: {"name": BUILT_IN_NAMES[key], "mode": mode_of(scenario, key)} for key in keys},
        "checks": [
            {"name": c.get("name"), "meaning": check_meaning(scenario, c), "mode": mode_of(scenario, _check_key(str(c.get("name"))))}
            for c in scenario.get("checks") or []
        ],
        "document_reviews": [
            {"name": r.get("name"), "table": r.get("table"), "rule": r.get("rule"), "sample": r.get("sample"),
             "mode": mode_of(scenario, _check_key(str(r.get("name"))))}
            for r in scenario.get("documentReviews") or []
        ],
    }


def _label(scenario: dict[str, Any], check: dict[str, Any]) -> str:
    return f"\"{check_meaning(scenario, check)}\""


def _field_enum(scenario: dict[str, Any], table: str, field: str) -> Optional[list[Any]]:
    definition = ((scenario.get("schemas") or {}).get(table) or {}).get(field)
    if isinstance(definition, dict):
        enum = definition.get("enum", (definition.get("constraints") or {}).get("enum"))
        return list(enum) if isinstance(enum, list) else None
    return None


def _override_values(path: dict, table: str, field: str) -> list:
    """The values a path sets a field to: one value, or each value of a list ("one of these")."""
    value = ((path.get("overrides") or {}).get(table) or {}).get(field)
    if value is None:
        return []
    return [item for item in value if item is not None] if isinstance(value, (list, tuple)) else [value]


def _same(a: Any, b: Any) -> bool:
    return str(a).strip().lower() == str(b).strip().lower()


def find_conflicts(scenario: dict[str, Any]) -> list[dict[str, Any]]:
    """Checks that can't all pass: with each other, with a column's allowed values, or with the scenario's paths.

    Each conflict names the checks involved and says why, in plain words. Only clear contradictions
    are reported; rules written as expressions are not compared.
    """
    checks = [c for c in scenario.get("checks") or [] if isinstance(c, dict)]
    paths = [p for p in scenario.get("paths") or [] if isinstance(p, dict)]
    conflicts: list[dict[str, Any]] = []

    allowed = [c for c in checks if c.get("kind") == "allowed_values" and c.get("table") and c.get("field")]
    for index, first in enumerate(allowed):
        for second in allowed[index + 1:]:
            if (first["table"], first["field"]) != (second["table"], second["field"]):
                continue
            if not any(_same(a, b) for a in first.get("values") or [] for b in second.get("values") or []):
                conflicts.append({
                    "checks": [first["name"], second["name"]],
                    "message": f"{_label(scenario, first)} and {_label(scenario, second)} allow no value in common for "
                               f"{first['table']}.{first['field']}, so one of them always fails.",
                })
    for check in allowed:
        table, field, values = check["table"], check["field"], check.get("values") or []
        enum = _field_enum(scenario, table, field)
        if enum and not any(_same(a, b) for a in values for b in enum):
            conflicts.append({
                "checks": [check["name"]],
                "message": f"{_label(scenario, check)} allows none of the values {table}.{field} is set up to hold "
                           f"({', '.join(map(str, enum))}).",
            })
        for path in paths:
            # A list override gives each row one of its values: each must be allowed.
            set_to = _override_values(path, table, field)
            value = next((item for item in set_to if not any(_same(item, v) for v in values)), None)
            if value is not None:
                conflicts.append({
                    "checks": [check["name"]],
                    "message": f"{_label(scenario, check)} doesn't allow {value!s}, but the {path.get('name')} path sets "
                               f"{table}.{field} to {value!s}.",
                })

    for check in checks:
        if check.get("kind") != "absence_by_value" or "." not in str(check.get("source") or ""):
            continue
        table, field = str(check["source"]).split(".", 1)
        for path in paths:
            value = next((item for item in _override_values(path, table, field) if _same(item, check.get("value"))), None)
            if value is not None and check.get("absent_table") in (path.get("steps") or []):
                conflicts.append({
                    "checks": [check["name"]],
                    "message": f"{_label(scenario, check)} conflicts with the {path.get('name')} path, which sets "
                               f"{table}.{field} to {value!s} and still creates {check['absent_table']} rows.",
                })

    # Date orders that loop back: A before B and B before A.
    edges: dict[str, set[str]] = {}
    owner: dict[tuple[str, str], str] = {}
    for check in checks:
        if check.get("kind") != "temporal_order":
            continue
        order = check.get("chain") or [check.get("before"), check.get("after")]
        for earlier, later in zip(order, order[1:]):
            if earlier and later:
                edges.setdefault(earlier, set()).add(later)
                owner[(earlier, later)] = check["name"]
    reported: set[frozenset[str]] = set()
    for (earlier, later), name in owner.items():
        # Is there a way back from later to earlier?
        stack, seen, back = [later], set(), None
        while stack:
            node = stack.pop()
            if node == earlier:
                back = True
                break
            if node in seen:
                continue
            seen.add(node)
            stack.extend(edges.get(node, ()))
        if back:
            involved = frozenset(n for (a, b), n in owner.items() if a in seen | {earlier} and b in seen | {earlier})
            if involved in reported:
                continue
            reported.add(involved)
            conflicts.append({
                "checks": sorted(involved),
                "message": f"These date checks go in a circle ({earlier} must be before {later}, and {later} must also "
                           f"come before {earlier}), so they can't all pass.",
            })
    return conflicts


def conflicts_with(scenario: dict[str, Any], names: set[str]) -> list[dict[str, Any]]:
    """The conflicts that involve any of the named checks."""
    return [conflict for conflict in find_conflicts(scenario) if names & set(conflict["checks"])]
