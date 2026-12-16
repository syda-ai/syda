"""Code-gen in the scenario engine: big tables get model-written code, not row-by-row calls."""

from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd
import pytest

from syda.scenarios import ScenarioDefinition, ScenarioEngine, ScenarioPath, ScenarioStep

from tests.test_scenarios import FakeTableGenerator


def _claims_definition():
    return ScenarioDefinition(
        name="Claims",
        schemas={
            "Patient": {
                "patient_id": {"type": "integer", "constraints": {"primary_key": True}},
                "age": {"type": "integer", "constraints": {"min": 18, "max": 90}},
            },
            "Claim": {
                "claim_id": {"type": "integer", "constraints": {"primary_key": True}},
                "patient_id": "foreign_key",
                "status": {"type": "text", "constraints": {"enum": ["paid", "denied"]}},
                "amount": {"type": "number", "constraints": {"min": 0, "max": 5000}},
                "note": {"type": "text", "description": "Adjuster's note"},
                "__foreign_keys__": {"patient_id": "Patient.patient_id"},
            },
        },
        steps=[
            ScenarioStep(name="patient", table="Patient"),
            ScenarioStep(name="claim", table="Claim"),
        ],
        paths=[
            ScenarioPath(name="paid", steps=["patient", "claim"], overrides={"claim": {"status": "paid"}}),
            ScenarioPath(name="denied", steps=["patient", "claim"], overrides={"claim": {"status": "denied"}}),
        ],
    )


class CodeGenerator(FakeTableGenerator):
    """Writes 'code' for number columns; leaves text to the model."""

    def __init__(self, mode="auto", threshold=500):
        super().__init__()
        self.model_config = SimpleNamespace(generation_mode=mode, codegen_threshold=threshold)
        self.code_calls = []

    def generate_columns_with_code(self, table_name, schema, rows, prompt=""):
        self.code_calls.append({"table": table_name, "rows": rows.copy(), "prompt": prompt})
        frame = rows.copy()
        left = []
        for field, spec in schema.items():
            if field.startswith("__"):
                continue
            kind = spec if isinstance(spec, str) else spec.get("type")
            if kind in ("number", "integer"):
                if field == "amount":
                    # Reads the row's context, as model-written code would.
                    frame[field] = [0 if row["status"] == "denied" else 120.5 for _, row in rows.iterrows()]
                else:
                    frame[field] = [40] * len(rows)
            else:
                left.append(field)
        return frame, left, {}


def _model_rows(generator, table):
    return sum(call["sample_sizes"].get(table, 0) for call in generator.calls)


def test_small_tables_stay_row_by_row():
    generator = CodeGenerator()
    ScenarioEngine(generator).generate(_claims_definition(), instance_count=20)
    assert generator.code_calls == []


def test_tables_over_the_threshold_use_code_for_what_code_can_fill():
    generator = CodeGenerator(threshold=50)
    result = ScenarioEngine(generator).generate(_claims_definition(), instance_count=60)

    assert [call["table"] for call in generator.code_calls] == ["Patient", "Claim"]
    claims = result.tables["Claim"]
    # Code read each row's path-driven status.
    assert (claims.loc[claims["status"] == "denied", "amount"] == 0).all()
    assert (claims.loc[claims["status"] == "paid", "amount"] == 120.5).all()
    # Free text still came from the model, which only saw the note field...
    note_schemas = [call["schemas"]["Claim"] for call in generator.calls if "Claim" in call["schemas"]]
    assert note_schemas and all("amount" not in schema and "note" in schema for schema in note_schemas)
    assert claims["note"].str.startswith("generated-note").all()
    # ...with the code's values in each row's context, so the note can match the amount.
    assert '"amount": 0' in generator.prompts["Claim"] or '"amount": 120.5' in generator.prompts["Claim"]
    assert result.code_columns == {"Patient": ["age"], "Claim": ["amount"]}
    # Patient's only field was filled by code: no model call for it at all.
    assert _model_rows(generator, "Patient") == 0


def test_code_sees_path_and_linked_records():
    generator = CodeGenerator(threshold=10)
    ScenarioEngine(generator).generate(_claims_definition(), instance_count=12)
    claim_rows = next(call["rows"] for call in generator.code_calls if call["table"] == "Claim")
    assert {"scenario_path", "status", "Patient.age"} <= set(claim_rows.columns)
    assert set(claim_rows["scenario_path"]) == {"paid", "denied"}
    assert "amount" not in claim_rows.columns  # fields to fill aren't given as context


def test_codegen_mode_applies_to_any_size_and_direct_mode_never():
    forced = CodeGenerator(mode="codegen")
    ScenarioEngine(forced).generate(_claims_definition(), instance_count=5)
    assert len(forced.code_calls) == 2

    direct = CodeGenerator(mode="direct", threshold=1)
    ScenarioEngine(direct).generate(_claims_definition(), instance_count=30)
    assert direct.code_calls == []


def test_failed_or_unusable_code_falls_back_to_the_model():
    class Broken(CodeGenerator):
        def generate_columns_with_code(self, *args, **kwargs):
            raise RuntimeError("runner down")

    generator = Broken(mode="codegen")
    result = ScenarioEngine(generator).generate(_claims_definition(), instance_count=6)
    assert _model_rows(generator, "Claim") == len(result.tables["Claim"])
    assert result.code_columns == {}

    class OffEnum(CodeGenerator):
        def generate_columns_with_code(self, table_name, schema, rows, prompt=""):
            frame, left, sources = super().generate_columns_with_code(table_name, schema, rows, prompt)
            frame["amount"] = None  # code produced nothing usable
            return frame, left, sources

    generator = OffEnum(mode="codegen")
    result = ScenarioEngine(generator).generate(_claims_definition(), instance_count=6)
    assert "Claim" not in result.code_columns
    assert result.tables["Claim"]["amount"].notna().all()


def test_real_generator_runs_model_written_code_over_scenario_rows():
    """SyntheticDataGenerator.generate_columns_with_code with the model call stubbed."""
    from syda.generate import SyntheticDataGenerator, _SchemaAnalysis
    from syda.schemas import ModelConfig

    with patch("syda.llm._build_pydantic_ai_model"):
        generator = SyntheticDataGenerator(model_config=ModelConfig(generation_mode="codegen"))
    analysis = _SchemaAnalysis(
        functions=[
            {"column": "age", "code": "def generate_age(row, col_name):\n    return 30 + row.name % 50\n"},
            {"column": "amount", "code": (
                "def generate_amount(row, col_name):\n"
                "    return 0 if row['status'] == 'denied' else 9999\n"  # 9999 is clamped to max 5000
            )},
        ],
        semantic=["note"],
    )
    prompts = []
    with patch.object(generator, "_request_codegen", side_effect=lambda p: prompts.append(p) or (analysis, 0, 0)), \
         patch.object(generator, "generate_for_schemas", side_effect=FakeTableGenerator().generate_for_schemas):
        result = ScenarioEngine(generator).generate(_claims_definition(), instance_count=8)

    claims = result.tables["Claim"]
    assert (claims.loc[claims["status"] == "denied", "amount"] == 0).all()
    assert (claims.loc[claims["status"] == "paid", "amount"] == 5000).all()
    assert result.tables["Patient"]["age"].between(30, 79).all()
    claim_prompt = next(p for p in prompts if "status" in p and "Patient.age" in p)
    assert 'row["field"]' in claim_prompt and "scenario_path" in claim_prompt
    assert result.code_columns == {"Patient": ["age"], "Claim": ["amount"]}


def test_row_requests_run_direct_even_in_codegen_mode():
    """Seen on prod: code filled nothing for a table, so its rows went to the model, and the
    request (still in codegen mode) tried code-gen again on the row-key column and failed."""
    class Recording(CodeGenerator):
        def __init__(self):
            super().__init__(mode="codegen")
            self.kwargs = []

        def generate_for_schemas(self, schemas, prompts=None, sample_sizes=None, **kwargs):
            self.kwargs.append(kwargs)
            return super().generate_for_schemas(schemas, prompts, sample_sizes, **kwargs)

        def generate_columns_with_code(self, table_name, schema, rows, prompt=""):
            frame, _, _ = super().generate_columns_with_code(table_name, schema, rows, prompt)
            return frame, [f for f in schema if not f.startswith("__")], {}  # code filled nothing

    generator = Recording()
    ScenarioEngine(generator).generate(_claims_definition(), instance_count=6, repair_attempts=1)
    assert generator.kwargs and all(kw.get("generation_mode") == "direct" for kw in generator.kwargs)


def test_generator_honours_a_per_call_mode():
    from syda.generate import SyntheticDataGenerator
    from syda.schemas import ModelConfig

    with patch("syda.llm._build_pydantic_ai_model"):
        generator = SyntheticDataGenerator(model_config=ModelConfig(generation_mode="codegen"))
    rows = lambda schema, prompt, size: (pd.DataFrame({"id": range(size), "name": ["x"] * size}), 0, 0)
    with patch.object(generator, "_analyze_and_generate_code", side_effect=AssertionError("code-gen ran")), \
         patch.object(generator, "_generate_data_with_llm", side_effect=rows):
        result = generator.generate_for_schemas(
            {"T": {"id": "integer", "name": "text"}}, sample_sizes={"T": 3}, generation_mode="direct",
        )
    assert len(result["T"]) == 3


def test_code_answer_format_has_no_free_form_dict():
    """Anthropic's strict output mode can only return {} for a free-form dict."""
    import json
    from syda.generate import _SchemaAnalysis

    schema = json.dumps(_SchemaAnalysis.model_json_schema())
    assert '"additionalProperties": {"type": "string"}' not in schema
    analysis = _SchemaAnalysis.model_validate({"functions": [{"column": "a", "code": "def generate_a(row, col_name):\n    return 1"}], "semantic": ["b"]})
    assert analysis.simple == {"a": "def generate_a(row, col_name):\n    return 1"}
