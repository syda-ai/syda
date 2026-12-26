"""SQLAlchemy models, custom generators with an output folder, unique columns with a
length limit, and the command line's .env lookup."""

import itertools
import os
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from syda.generate import SyntheticDataGenerator
from syda.schemas import ModelConfig


def _generator(**config):
    with patch("syda.llm._build_pydantic_ai_model", return_value=MagicMock()):
        g = SyntheticDataGenerator(model_config=ModelConfig(generation_mode="direct", **config))
    counter = itertools.count(1)

    def fake_llm(schema, prompt, size):
        rows = []
        for i in range(size):
            row = {}
            for col, kind in schema.items():
                kind = kind.get("type") if isinstance(kind, dict) else kind
                if kind in ("integer", "int", "number", "foreign_key"):
                    row[col] = next(counter)
                elif kind == "float":
                    row[col] = 9.5
                elif kind == "array":
                    row[col] = []
                else:
                    row[col] = f"{col} {i}"
            rows.append(row)
        return pd.DataFrame(rows), 0, 0

    g._generate_data_with_llm = fake_llm
    return g


# ── SQLAlchemy models ─────────────────────────────────────────────────────────

sqlalchemy = pytest.importorskip("sqlalchemy")
from sqlalchemy import JSON, Column, ForeignKey, Integer, String  # noqa: E402
from sqlalchemy.orm import declarative_base  # noqa: E402

Base = declarative_base()


class Customer(Base):
    __tablename__ = "customers"
    id = Column(Integer, primary_key=True)
    name = Column(String(50))
    preferences = Column(JSON)


class Order(Base):
    __tablename__ = "orders"
    id = Column(Integer, primary_key=True)
    customer_id = Column(Integer, ForeignKey("customers.id"))
    status = Column(String(20))


def test_generate_for_sqlalchemy_models_works_and_keys_by_table_name(tmp_path):
    g = _generator()
    results = g.generate_for_sqlalchemy_models(
        [Order, Customer], sample_sizes={"customers": 4, "orders": 9}, output_dir=str(tmp_path)
    )
    assert set(results) == {"customers", "orders"}
    assert len(results["customers"]) == 4 and len(results["orders"]) == 9
    assert set(results["orders"]["customer_id"]) <= set(results["customers"]["id"])
    assert (tmp_path / "customers.csv").exists() and (tmp_path / "orders.csv").exists()


def test_generate_for_sqlalchemy_models_accepts_one_model_and_passes_options():
    g = _generator()
    with patch.object(g, "generate_for_schemas", return_value={}) as inner:
        g.generate_for_sqlalchemy_models(Customer, max_workers=2, generation_mode="direct", cache_dir="c")
    kwargs = inner.call_args.kwargs
    assert kwargs["schemas"] == {"customers": Customer}
    assert (kwargs["max_workers"], kwargs["generation_mode"], kwargs["cache_dir"]) == (2, "direct", "c")


# ── Custom generators see complete earlier tables ─────────────────────────────

SHOP = {
    "Product": {"id": {"type": "integer", "primary_key": True}, "name": "text", "price": "float"},
    "Sale": {
        "id": {"type": "integer", "primary_key": True},
        "product_id": {"type": "foreign_key", "references": {"schema": "Product", "field": "id"}},
        "price": "float",
        "product_name": "text",
    },
    "Receipt": {
        "__depends_on__": ["Sale"],
        "id": {"type": "integer", "primary_key": True},
        "items": "array",
    },
}


@pytest.mark.parametrize("use_output_dir", [False, True])
def test_custom_generators_get_every_row_and_column(tmp_path, use_output_dir):
    seen = {}

    def copy_price(row, col, parent_dfs):
        products = parent_dfs["Product"]
        seen["product_columns"] = set(products.columns)
        return float(products.loc[products["id"] == row["product_id"], "price"].iloc[0])

    def copy_name(row, col, parent_dfs):
        products = parent_dfs["Product"]
        return products.loc[products["id"] == row["product_id"], "name"].iloc[0]

    def items(row, col, parent_dfs):
        seen["sale_rows"] = len(parent_dfs["Sale"])
        seen["tables"] = set(parent_dfs)
        return parent_dfs["Sale"]["product_name"].head(2).tolist()

    g = _generator()
    results = g.generate_for_schemas(
        SHOP,
        sample_sizes={"Product": 5, "Sale": 12, "Receipt": 3},
        custom_generators={"Sale": {"price": copy_price, "product_name": copy_name}, "Receipt": {"items": items}},
        output_dir=str(tmp_path) if use_output_dir else None,
    )
    assert seen["product_columns"] >= {"id", "name", "price"}
    assert seen["sale_rows"] == 12
    assert {"Product", "Sale"} <= seen["tables"]
    sales, products = results["Sale"], results["Product"].set_index("id")
    assert all(products.loc[s.product_id, "price"] == s.price for s in sales.itertuples())
    assert all(len(r) == 2 for r in results["Receipt"]["items"].map(lambda v: v if isinstance(v, list) else eval(v)))


def test_tables_with_custom_generators_are_not_streamed(tmp_path, monkeypatch):
    monkeypatch.setattr("syda.generate._STREAM_THRESHOLD", 5)
    g = _generator()
    results = g.generate_for_schemas(
        {"T": {"id": {"type": "integer", "primary_key": True}, "code": "text"}},
        sample_sizes={"T": 8},
        custom_generators={"T": {"code": lambda row, col: f"C-{row['id']}"}},
        output_dir=str(tmp_path),
    )
    assert list(results["T"]["code"]) == [f"C-{i}" for i in range(1, 9)]


# ── Unique columns with a length limit ────────────────────────────────────────

def test_unique_values_stay_unique_within_max_length():
    g = _generator()
    df = pd.DataFrame({"code": ["ALPHA-LONG-1", "ALPHA-LONG-2", "BETA", "BETA", "ALPHA-LONG-3"]})
    meta = {"code": {"constraints": {"unique": True, "max_length": 8}}}
    df = g._apply_constraints(df, {"code": "text"}, meta)
    df = g._enforce_uniqueness(df, {"code": "text"}, meta)
    assert df["code"].is_unique
    assert df["code"].str.len().max() <= 8
    assert df["code"][0] == "ALPHA-LO" and df["code"][2] == "BETA"  # first copies kept


def test_only_repeats_change_and_emails_keep_their_domain():
    g = _generator()
    df = pd.DataFrame({"email": ["a@x.com", "b@x.com", "a@x.com"], "n": [5, 5, 7]})
    meta = {"email": {"constraints": {"unique": True}}, "n": {"constraints": {"unique": True}}}
    df = g._enforce_uniqueness(df, {"email": "email", "n": "integer"}, meta)
    assert list(df["email"][:2]) == ["a@x.com", "b@x.com"]
    assert df["email"][2].endswith("@x.com") and df["email"].is_unique
    assert df["n"].is_unique and list(df["n"][[0, 2]]) == [5, 7]


def test_direct_generation_keeps_unique_short_columns_unique():
    g = _generator()
    g._generate_data_with_llm = lambda schema, prompt, size: (
        pd.DataFrame({"sku": [f"SKU-LONG-NAME-{i}" for i in range(size)]}), 0, 0)
    df = g._generate_data(
        table_schema={"sku": "text"},
        metadata={"sku": {"constraints": {"unique": True, "max_length": 10}}},
        sample_size=30,
    )
    assert df["sku"].is_unique and df["sku"].str.len().max() <= 10


# ── Command line .env ─────────────────────────────────────────────────────────

def test_cli_reads_env_from_the_current_folder(tmp_path, monkeypatch):
    from click.testing import CliRunner
    from syda.cli import main

    monkeypatch.delenv("SYDA_TEST_ONLY_KEY", raising=False)
    (tmp_path / ".env").write_text("SYDA_TEST_ONLY_KEY=from-project-folder\n")
    schema = tmp_path / "t.yml"
    schema.write_text("id: integer\n")
    monkeypatch.chdir(tmp_path)
    with patch("syda.generate.SyntheticDataGenerator", side_effect=RuntimeError("stop")):
        CliRunner().invoke(main, ["generate", "--schema", str(schema), "--provider", "anthropic"])
    assert os.environ.get("SYDA_TEST_ONLY_KEY") == "from-project-folder"
    monkeypatch.delenv("SYDA_TEST_ONLY_KEY", raising=False)


# ── Template paths in schema files ────────────────────────────────────────────

def test_relative_template_path_is_read_from_the_schema_files_folder(tmp_path, monkeypatch):
    from syda.schema_loader import SchemaLoader

    (tmp_path / "templates").mkdir()
    (tmp_path / "templates" / "receipt.html").write_text("<p>{{ id }}</p>")
    (tmp_path / "schemas").mkdir()
    schema = tmp_path / "schemas" / "receipt.yml"
    schema.write_text(
        "__template__: true\n__template_source__: ../templates/receipt.html\n"
        "__input_file_type__: html\n__output_file_type__: html\nid: integer\n"
    )
    (tmp_path / "elsewhere").mkdir()
    monkeypatch.chdir(tmp_path / "elsewhere")  # run from another folder: the path follows the schema file
    *_, template_fields, _ = SchemaLoader().load_schema(str(schema))
    assert template_fields["__template_source__"] == str((tmp_path / "templates" / "receipt.html").resolve()) \
        or os.path.samefile(template_fields["__template_source__"], tmp_path / "templates" / "receipt.html")


def test_relative_template_path_not_beside_the_schema_is_left_alone(tmp_path):
    from syda.schema_loader import SchemaLoader

    schema = tmp_path / "doc.yml"
    schema.write_text(
        "__template__: true\n__template_source__: templates/elsewhere.html\n"
        "__input_file_type__: html\n__output_file_type__: html\nid: integer\n"
    )
    *_, template_fields, _ = SchemaLoader().load_schema(str(schema))
    assert template_fields["__template_source__"] == "templates/elsewhere.html"


def test_example_schemas_have_no_absolute_template_paths():
    import glob
    root = os.path.join(os.path.dirname(__file__), "..", "examples")
    for path in glob.glob(os.path.join(root, "**", "*.y*ml"), recursive=True):
        if "/output/" in path:
            continue
        for line in open(path):
            if line.startswith("__template_source__:"):
                assert not line.split(":", 1)[1].strip().startswith("/"), path


# ── Code-gen functions belong to their table ──────────────────────────────────

def test_codegen_functions_do_not_leak_between_tables_with_the_same_column():
    from syda.generate import _SchemaAnalysis, _ColumnCode

    g = _generator()
    g.model_config.generation_mode = "codegen"

    def fake_codegen(prompt):
        table = "Order" if "Order" in prompt else "Ticket"
        fns = []
        if "- status (" in prompt:
            fns.append(_ColumnCode(column="status", code=f"def generate_status(row, col_name):\n    return '{table.upper()}'\n"))
        return _SchemaAnalysis(functions=fns, semantic=[]), 0, 0

    g._request_codegen = fake_codegen
    schemas = {
        "Order": {"__description__": "Order", "id": {"type": "integer", "primary_key": True}, "status": "text"},
        "Ticket": {"__description__": "Support Ticket", "id": {"type": "integer", "primary_key": True}, "status": "text"},
    }
    res = g.generate_for_schemas(schemas=schemas, sample_sizes={"Order": 3, "Ticket": 3})
    assert set(res["Order"]["status"]) == {"ORDER"}
    assert set(res["Ticket"]["status"]) == {"TICKET"}
    assert "status" not in g.generator_manager.column_generators  # keyed by table, not bare column


# ── Constraints next to the type ──────────────────────────────────────────────

def test_constraints_written_next_to_type_are_kept():
    from syda.schema_loader import SchemaLoader

    _, md, *_ = SchemaLoader().load_schema({
        "price": {"type": "float", "min": 1, "max": 9, "decimals": 2},
        "code": {"type": "string", "pattern": "^A\\d{3}$", "constraints": {"max_length": 4}},
        "day": {"type": "date", "format": "YYYY-MM-DD"},
    })
    assert md["price"]["constraints"] == {"min": 1, "max": 9, "decimals": 2}
    assert md["code"]["constraints"] == {"pattern": "^A\\d{3}$", "max_length": 4}
    assert md["day"]["constraints"] == {"format": "YYYY-MM-DD"}


def test_min_and_max_next_to_type_clamp_generated_numbers():
    g = _generator()
    g._generate_data_with_llm = lambda schema, prompt, size: (pd.DataFrame({"qty": [-5, 50, 500]}), 0, 0)
    res = g.generate_for_schemas({"Line": {"qty": {"type": "integer", "min": 1, "max": 99}}}, sample_sizes={"Line": 3})
    assert list(res["Line"]["qty"]) == [1, 50, 99]


def test_scenario_helpers_read_flat_unique_and_max_length():
    from syda.scenarios.engine import _distinct, _is_unique

    spec = {"type": "text", "unique": True, "max_length": 6}
    assert _is_unique(spec)
    out = _distinct(["abcdef", "abcdef"], spec)
    assert len(set(out)) == 2 and all(len(v) <= 6 for v in out)


# ── Foreign keys in every form ────────────────────────────────────────────────

@pytest.mark.parametrize("ref", [
    ["Customer", "id"], "Customer.id", {"table": "Customer", "column": "id"},
])
def test_foreign_keys_link_in_every_accepted_form(ref):
    g = _generator()
    schemas = {
        "Customer": {"id": {"type": "integer", "primary_key": True}},
        "Order": {"__foreign_keys__": {"customer_id": ref},
                  "id": {"type": "integer", "primary_key": True}, "customer_id": "integer"},
    }
    res = g.generate_for_schemas(schemas, sample_sizes={"Customer": 3, "Order": 6})
    assert set(res["Order"]["customer_id"]) <= set(res["Customer"]["id"])


def test_field_references_as_table_and_column_link():
    g = _generator()
    schemas = {
        "Customer": {"id": {"type": "integer", "primary_key": True}},
        "Order": {"id": {"type": "integer", "primary_key": True},
                  "customer_id": {"type": "foreign_key", "references": {"table": "Customer", "column": "id"}}},
    }
    res = g.generate_for_schemas(schemas, sample_sizes={"Customer": 3, "Order": 6})
    assert set(res["Order"]["customer_id"]) <= set(res["Customer"]["id"])


def test_unreadable_foreign_key_is_an_error_not_ignored():
    g = _generator()
    schemas = {
        "Customer": {"id": {"type": "integer", "primary_key": True}},
        "Order": {"__foreign_keys__": {"customer_id": {"parent": "Customer"}},
                  "id": {"type": "integer", "primary_key": True}, "customer_id": "integer"},
    }
    with pytest.raises(ValueError, match="customer_id"):
        g.generate_for_schemas(schemas, sample_sizes={"Customer": 2, "Order": 2})


# ── Code-gen cache files ──────────────────────────────────────────────────────

def test_saving_one_tables_cache_keeps_tables_whose_names_start_the_same(tmp_path):
    from syda.codegen_cache import CodegenCache

    cache = CodegenCache(str(tmp_path))
    fn = {"x": "def generate_x(row, col_name):\n    return 1\n"}
    cache.save("aaaa1111", fn, [], model="m", hint_table_name="order_item")
    cache.save("bbbb2222", fn, [], model="m", hint_table_name="order")
    cache.save("cccc3333", fn, [], model="m", hint_table_name="order")  # replaces order's old file
    assert sorted(p.name for p in tmp_path.glob("*.py")) == ["order_cccc3333.py", "order_item_aaaa1111.py"]


def test_unique_values_stay_unique_across_batches():
    g = _generator()
    # Every batch returns the same names and codes, as a model often does.
    g._generate_data_with_llm = lambda schema, prompt, size: (
        pd.DataFrame({"name": [f"name_{i}" for i in range(size)], "code": list(range(size))}), 0, 0)
    df = g._generate_data(
        table_schema={"name": "text", "code": "integer"},
        metadata={"name": {"constraints": {"unique": True, "max_length": 9}},
                  "code": {"constraints": {"unique": True}}},
        sample_size=300, batch_size=50,
    )
    assert len(df) == 300
    assert df["name"].is_unique and df["name"].str.len().max() <= 9
    assert df["code"].is_unique
    assert list(df["name"][:50]) == [f"name_{i}" for i in range(50)]  # the first batch is kept as is
