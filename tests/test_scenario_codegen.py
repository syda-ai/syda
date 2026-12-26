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


# Warehouse-size tables: 50,000 rows must not mean 1,000 model requests.

def test_big_tables_reuse_model_text_for_rows_like_them():
    class Notes(CodeGenerator):
        def generate_for_schemas(self, schemas, prompts=None, sample_sizes=None, **kwargs):
            result = super().generate_for_schemas(schemas, prompts, sample_sizes, **kwargs)
            frame = result.get("Claim")
            if frame is not None and "note" in frame:
                lines = [line for line in prompts["Claim"].splitlines() if '"rowKey"' in line]
                status = {json.loads(line)["rowKey"]: json.loads(line)["currentRow"]["status"] for line in lines}
                key = next(c for c in frame.columns if c.startswith("syda_"))
                frame["note"] = [f"{status[k]} note {k}" for k in frame[key]]
            return result

    import json
    generator = Notes(threshold=500)
    result = ScenarioEngine(generator).generate(_claims_definition(), instance_count=3000)
    claims = result.tables["Claim"]
    assert len(claims) == 3000
    assert _model_rows(generator, "Claim") <= 200
    assert claims["note"].notna().all() and claims["note"].nunique() > 100
    # A denied claim never gets a paid claim's note.
    assert all(note.startswith(status) for note, status in zip(claims["note"], claims["status"]))
    assert "reused for other rows" in generator.prompts["Claim"]


def test_big_table_without_working_code_stops_instead_of_going_row_by_row():
    from syda.scenarios.engine import CodeGenerationFailed

    class Broken(CodeGenerator):
        def generate_columns_with_code(self, *args, **kwargs):
            raise RuntimeError("answer cut off")

    generator = Broken(threshold=500)
    with pytest.raises(CodeGenerationFailed, match="couldn't write working code for 'Patient'"):
        ScenarioEngine(generator).generate(_claims_definition(), instance_count=600)
    assert generator.calls == []


def test_a_down_code_runner_says_so_instead_of_blaming_the_model():
    from syda.codegen_sandbox import CodegenRunnerUnavailable
    from syda.scenarios.engine import CodeGenerationFailed

    class RunnerDown(CodeGenerator):
        def generate_columns_with_code(self, *args, **kwargs):
            raise CodegenRunnerUnavailable("code-gen runner returned HTTP 503: waking up after waiting 180s")

    generator = RunnerDown(threshold=500)
    with pytest.raises(CodeGenerationFailed, match="code runner wasn't available") as failure:
        ScenarioEngine(generator).generate(_claims_definition(), instance_count=600)
    assert "couldn't write working code" not in str(failure.value)
    assert "after waiting 180s" in str(failure.value)
    assert generator.calls == []


def test_many_failing_rows_get_new_code_not_row_requests():
    from syda.scenarios import ScenarioCheck

    class FixedOnSecondTry(CodeGenerator):
        def generate_columns_with_code(self, table_name, schema, rows, prompt=""):
            frame, left, sources = super().generate_columns_with_code(table_name, schema, rows, prompt)
            if table_name == "Claim" and "broke these checks" not in prompt:
                frame["amount"] = [4000] * len(frame)
            return frame, left, sources

    definition = _claims_definition()
    definition.checks = [ScenarioCheck(
        name="small", kind="semantic_invariant", table="Claim", expression="amount <= 1000",
    )]
    generator = FixedOnSecondTry(threshold=500)
    result = ScenarioEngine(generator).generate(definition, instance_count=1000, repair_attempts=1)
    assert (result.tables["Claim"]["amount"] <= 1000).all()
    assert result.repairs["Claim"] == {"retried": 1000, "fixed": 1000, "stillFailing": 0}
    assert _model_rows(generator, "Claim") <= 200
    assert result.tables["Claim"]["note"].notna().all()


def test_unique_text_stays_unique_when_reused():
    from syda.scenarios.engine import _reuse_rows

    contexts = [{"rowKey": f"r{i}"} for i in range(4)]
    written = pd.DataFrame({"syda_scenario_row_key": ["r0"], "mail": ["a@x.com"], "note": ["n"]})
    schema = {"mail": {"type": "email", "constraints": {"unique": True}}, "note": "text"}
    spread = _reuse_rows(written, contexts[:1], contexts, [0, 0, 0, 0], schema)
    assert spread["mail"].tolist() == ["a@x.com", "a-2@x.com", "a-3@x.com", "a-4@x.com"]
    assert spread["note"].tolist() == ["n"] * 4


def test_wide_tables_ask_for_code_in_parts_and_keep_the_parts_that_worked():
    from syda.generate import SyntheticDataGenerator, _SchemaAnalysis
    from syda.schemas import ModelConfig

    with patch("syda.llm._build_pydantic_ai_model"):
        generator = SyntheticDataGenerator(model_config=ModelConfig(generation_mode="codegen"))
    schema = {f"c{i}": "integer" for i in range(120)}
    prompts = []

    def answer(prompt):
        prompts.append(prompt)
        asked = [c for c in schema if f"- {c} (" in prompt]
        if "c60" in asked:
            raise RuntimeError("answer cut off")
        # The last part reads a column the first part made.
        body = "row['c0'] + 1" if "c110" in asked else "7"
        return _SchemaAnalysis(functions=[
            {"column": c, "code": f"def generate_{c}(row, col_name):\n    return {body}\n"} for c in asked
        ]), 0, 0

    with patch.object(generator, "_request_codegen", side_effect=answer):
        frame, left, sources = generator.generate_columns_with_code("T", schema, pd.DataFrame({"k": range(3)}))
    assert len(prompts) == 4  # 3 parts, the failing one asked twice
    assert left == [f"c{i}" for i in range(50, 100)] and len(sources) == 70
    assert frame["c110"].tolist() == [8, 8, 8]
    assert "c0: e.g. 7" in prompts[-1]


def test_repeats_in_a_unique_column_made_by_code_are_changed():
    """Random codes repeat at 10,000 rows; a column declared unique must not."""
    from syda.scenarios.engine import _distinct

    text = {"type": "text", "constraints": {"unique": True, "max_length": 6}}
    assert _distinct(["GRP100", "GRP200", "GRP100", None], text) == ["GRP100", "GRP200", "GRP1-3", None]
    numbers = _distinct([5, 6, 5, 5, 9], {"type": "integer", "constraints": {"unique": True}})
    assert numbers[:2] == [5, 6] and len(set(numbers)) == 5
    many = _distinct([f"u{i % 500}@x.com" for i in range(20_000)], {"type": "email", "constraints": {"unique": True}})
    assert len(set(many)) == 20_000 and all(v.endswith("@x.com") for v in many)


def test_wide_rows_send_only_their_main_fields_for_free_text():
    definition = _claims_definition()
    definition.schemas["Claim"].update({f"metric_{i}": {"type": "number"} for i in range(60)})

    class Wide(CodeGenerator):
        def generate_columns_with_code(self, table_name, schema, rows, prompt=""):
            frame, left, sources = super().generate_columns_with_code(table_name, schema, rows, prompt)
            return frame, left, sources

    generator = Wide(threshold=50)
    ScenarioEngine(generator).generate(definition, instance_count=60)
    prompt = generator.prompts["Claim"]
    assert '"status"' in prompt and '"metric_59"' not in prompt


def test_code_knows_each_rows_number_within_its_parent():
    """Seen with Claude: line numbers were random because code couldn't tell a claim's rows apart."""
    definition = _claims_definition()
    definition.steps[1].records_per_instance = 2
    generator = CodeGenerator(threshold=10)
    ScenarioEngine(generator).generate(definition, instance_count=20)
    call = next(call for call in generator.code_calls if call["table"] == "Claim")
    assert call["rows"]["record_number"].tolist()[:4] == [1, 2, 1, 2]
    assert set(call["rows"]["record_count"]) == {2}
    assert "record_number is the row's position" in call["prompt"]
    patients = next(call for call in generator.code_calls if call["table"] == "Patient")
    assert "record_number" not in patients["rows"].columns


class _SlipperyModel(CodeGenerator):
    """Repeats the first row key in place of the last one (or gets a lone key wrong), ``slips`` times."""

    def __init__(self, slips, **kwargs):
        super().__init__(**kwargs)
        self.slips = slips

    def generate_for_schemas(self, schemas, prompts=None, sample_sizes=None, **kwargs):
        out = super().generate_for_schemas(schemas, prompts=prompts, sample_sizes=sample_sizes, **kwargs)
        for table, frame in out.items():
            if self.slips and len(frame) and "syda_scenario_row_key" in frame.columns:
                wrong = frame["syda_scenario_row_key"].iloc[0] if len(frame) > 1 else "member:nope"
                frame.loc[frame.index[-1], "syda_scenario_row_key"] = wrong
                self.slips -= 1
        return out


def _noted_members():
    return ScenarioDefinition(
        name="Members",
        schemas={"Member": {
            "member_id": {"type": "integer", "constraints": {"primary_key": True}},
            "age": {"type": "integer", "constraints": {"min": 18, "max": 90}},
            "note": {"type": "text", "description": "Why they joined"},
        }},
        steps=[ScenarioStep(name="join", table="Member")],
        paths=[ScenarioPath(name="joined", steps=["join"])],
    )


def test_a_repeated_row_key_is_asked_for_again_instead_of_failing_the_run():
    generator = _SlipperyModel(slips=1, threshold=10_000)
    members = ScenarioEngine(generator).generate(_noted_members(), instance_count=12).tables["Member"]
    assert len(members) == 12 and members["note"].notna().all()
    assert len(generator.calls) == 2  # the chunk, then the one missing row


def test_text_reused_for_many_rows_fills_a_row_the_model_keeps_skipping():
    generator = _SlipperyModel(slips=10**6, threshold=10)
    members = ScenarioEngine(generator).generate(_noted_members(), instance_count=400).tables["Member"]
    assert len(members) == 400 and members["note"].notna().all() and members["age"].eq(40).all()


def test_rows_written_one_by_one_still_fail_when_the_model_keeps_skipping_one():
    generator = _SlipperyModel(slips=10**6, threshold=10_000)
    with pytest.raises(ValueError, match="row keys"):
        ScenarioEngine(generator).generate(_noted_members(), instance_count=12)
