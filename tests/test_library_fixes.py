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
