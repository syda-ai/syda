"""Codes such as ZIP "02139" survive being read back from a run's saved files."""
import pandas as pd

from app.services.saved_tables import read_saved_table
from app.services.schema_evaluation import evaluate_schema_constraints

SCHEMAS = {
    "Office": {"code": {"type": "text", "constraints": {"primary_key": True}}, "zip": "text", "size": "integer"},
    "Visit": {
        "visit_id": "integer",
        "office": "foreign_key",
        "place": {"type": "text", "constraints": {"enum": ["02", "11"]}},
        "paid": "boolean",
        "__foreign_keys__": {"office": "Office.code"},
    },
}


def test_text_columns_and_links_to_them_stay_text(tmp_path):
    pd.DataFrame({"code": ["007", "010"], "zip": ["02139", None], "size": [3, 4]}).to_csv(tmp_path / "office.csv", index=False)
    pd.DataFrame({"visit_id": [1, 2], "office": ["007", "010"], "place": ["02", "11"], "paid": [True, False]}).to_csv(
        tmp_path / "visit.csv", index=False)
    office = read_saved_table(tmp_path / "office.csv", SCHEMAS)
    visit = read_saved_table(tmp_path / "visit.csv", SCHEMAS)
    assert office["zip"].tolist()[0] == "02139" and pd.isna(office["zip"].tolist()[1])
    assert office["size"].tolist() == [3, 4]
    assert visit["office"].tolist() == office["code"].tolist() == ["007", "010"]
    assert visit["paid"].tolist() == [True, False]
    # The re-test of a saved run used to report every allowed code as wrong.
    assert evaluate_schema_constraints({"Visit": visit}, {"Visit": SCHEMAS["Visit"]})[1] == 0


def test_a_table_without_a_schema_is_still_read(tmp_path):
    pd.DataFrame({"a": [1]}).to_csv(tmp_path / "extra.csv", index=False)
    assert read_saved_table(tmp_path / "extra.csv", None)["a"].tolist() == [1]
