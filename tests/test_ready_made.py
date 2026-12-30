"""Ready-made generators: real places, matching names and emails, valid codes."""

import gzip
import csv
import re
from pathlib import Path

import pandas as pd
import pytest

from syda import ready_made
from syda.scenarios import ScenarioDefinition, ScenarioEngine, ScenarioPath, ScenarioStep
from syda.schemas import validate_schema

from tests.test_scenario_codegen import CodeGenerator
from tests.test_scenarios import FakeTableGenerator

DATA = Path(ready_made.__file__).with_name("data")


def _places():
    with gzip.open(DATA / "places_us.csv.gz", "rt") as handle:
        return {row["postcode"]: row for row in csv.DictReader(handle)}


def test_the_catalog_lists_every_field_and_unknown_names_say_what_exists():
    names = [f["name"] for item in ready_made.catalog() for f in item["fields"]]
    assert {"us_address.city", "us_address.zip", "person.email", "npi.number", "icd10.code"} <= set(names)
    with pytest.raises(ready_made.UnknownGenerator, match="us_address.city"):
        ready_made.lookup("us_address.town")
    assert ready_made.suggest("zip_code") == "us_address.zip"
    assert ready_made.suggest("claim_status") is None


def test_city_state_zip_and_county_are_one_real_place_and_many_places_appear():
    out = ready_made.fill(
        {"c": "us_address.city", "s": "us_address.state", "z": "us_address.zip", "k": "us_address.county",
         "a": "us_address.full_address"}, 20_000, seed=1)
    places = _places()
    for city, state, zip_code, county, address in list(zip(out["c"], out["s"], out["z"], out["k"], out["a"]))[:2000]:
        place = places[zip_code]
        assert (place["city"], place["region"], place["county"]) == (city, state, county)
        assert address.endswith(f", {city}, {state} {zip_code}")
    assert len(set(out["c"])) > 2000 and len(set(out["s"])) >= 45  # not a dozen cities
    # Weighted by population: California is the most common state.
    assert max(set(out["s"]), key=out["s"].count) == "CA"


def test_an_enum_on_state_and_known_values_are_respected():
    known = [{"s": "TX"}] + [{}] * 499
    out = ready_made.fill({"s": "us_address.state", "z": "us_address.zip"}, 500, seed=2,
                          constraints={"s": {"enum": ["CA", "NY"]}}, known=known)
    assert out["s"][0] == "TX" and _places()[out["z"][0]]["region"] == "TX"
    assert set(out["s"][1:]) == {"CA", "NY"}


def test_people_have_matching_emails_sex_and_area_codes_of_their_state():
    out = ready_made.fill(
        {"st": "us_address.state", "f": "person.first_name", "l": "person.last_name", "n": "person.full_name",
         "e": "person.email", "p": "person.phone", "x": "person.sex"},
        3000, seed=3, constraints={"e": {"unique": True}})
    assert len(set(out["e"])) == 3000
    for i in range(3000):
        assert out["n"][i] == f"{out['f'][i]} {out['l'][i]}"
        assert out["e"][i].split("@")[1] in ("example.com", "example.net", "example.org")
        assert out["p"][i][1:4] in ready_made._AREA_CODES[out["st"][i]].split()
        assert out["p"][i][6:12] == "555-01"
        assert out["x"][i] in ("F", "M")
    assert len(set(out["l"])) > 500


def _luhn_ok(number):
    total = 0
    for i, ch in enumerate(reversed(number)):
        d = int(ch)
        if i % 2:
            d = d * 2 - 9 if d * 2 > 9 else d * 2
        total += d
    return total % 10 == 0


def test_codes_are_valid():
    out = ready_made.fill({"npi": "npi.number", "iban": "iban.number", "aba": "us_routing_number.number",
                           "card": "payment_card.number", "last4": "payment_card.last4", "dx": "icd10.code",
                           "dxd": "icd10.description"}, 500, seed=4)
    assert all(len(n) == 10 and _luhn_ok("80840" + n) for n in out["npi"])
    assert all(int("".join(str(int(c, 36)) for c in (i[4:] + i[:4]))) % 97 == 1 for i in out["iban"])
    for r in out["aba"]:
        d = [int(c) for c in r]
        assert (3 * (d[0] + d[3] + d[6]) + 7 * (d[1] + d[4] + d[7]) + d[2] + d[5] + d[8]) % 10 == 0
    assert all(_luhn_ok(c) and c.endswith(l4) for c, l4 in zip(out["card"], out["last4"]))
    assert all(ready_made._ICD10[c] == d for c, d in zip(out["dx"], out["dxd"]))


def test_as_custom_generators_columns_of_one_seed_agree_per_row():
    city, zip_code = ready_made.generator("us_address.city", seed=9), ready_made.generator("us_address.zip", seed=9)
    frame = pd.DataFrame({"member_id": range(50)})
    cities = frame.apply(lambda row: city(row, "city"), axis=1)
    zips = frame.apply(lambda row: zip_code(row, "zip"), axis=1)
    places = _places()
    assert all(places[z]["city"] == c for c, z in zip(cities, zips))
    assert cities.nunique() > 20


def test_schemas_check_generator_names():
    validate_schema({"city": {"type": "text", "generator": "us_address.city"}})
    with pytest.raises(ValueError, match="Unknown ready-made generator 'us_address.town'"):
        validate_schema({"city": {"type": "text", "generator": "us_address.town"}})


def _members_definition():
    return ScenarioDefinition(
        name="Members",
        schemas={
            "Member": {
                "member_id": {"type": "integer", "constraints": {"primary_key": True}},
                "full_name": {"type": "text", "generator": "person.full_name"},
                "email": {"type": "text", "generator": "person.email", "constraints": {"unique": True}},
                "city": {"type": "text", "generator": "us_address.city"},
                "state": {"type": "text", "generator": "us_address.state"},
                "zip_code": {"type": "text", "generator": "us_address.zip"},
                "age": {"type": "integer", "constraints": {"min": 18, "max": 90}},
                "note": {"type": "text", "description": "Why they joined"},
            },
        },
        steps=[ScenarioStep(name="join", table="Member")],
        paths=[ScenarioPath(name="joined", steps=["join"])],
    )


def test_scenarios_fill_ready_made_fields_and_ask_the_model_only_for_the_rest():
    generator = FakeTableGenerator()
    result = ScenarioEngine(generator).generate(_members_definition(), instance_count=40)
    members = result.tables["Member"]
    asked = [call["schemas"]["Member"] for call in generator.calls if "Member" in call["schemas"]]
    assert asked and all("city" not in schema and "full_name" not in schema and "note" in schema for schema in asked)
    places = _places()
    assert all(places[z]["city"] == c and places[z]["region"] == s
               for c, s, z in zip(members["city"], members["state"], members["zip_code"]))
    assert members["email"].is_unique and members["note"].notna().all()
    # The model sees each row's ready-made values, so its text can mention them.
    assert members["city"].iloc[0] in generator.prompts["Member"] or members["city"].iloc[1] in generator.prompts["Member"]


def test_scenarios_with_code_mode_send_only_the_other_fields_to_code():
    generator = CodeGenerator(threshold=10)
    result = ScenarioEngine(generator).generate(_members_definition(), instance_count=30)
    call = next(c for c in generator.code_calls if c["table"] == "Member")
    assert "city" in call["rows"].columns  # context for the code
    assert result.tables["Member"]["age"].eq(40).all()
    assert result.tables["Member"]["zip_code"].str.fullmatch(r"\d{5}").all()


def test_a_table_of_only_ready_made_fields_needs_no_model():
    definition = ScenarioDefinition(
        name="Places",
        schemas={"Site": {"site_id": {"type": "integer", "constraints": {"primary_key": True}},
                          "city": {"type": "text", "generator": "us_address.city"},
                          "npi": {"type": "text", "generator": "npi.number"}}},
        steps=[ScenarioStep(name="site", table="Site")],
        paths=[ScenarioPath(name="one", steps=["site"])],
    )
    generator = FakeTableGenerator()
    result = ScenarioEngine(generator).generate(definition, instance_count=15)
    assert generator.calls == []
    assert result.tables["Site"]["npi"].str.len().eq(10).all()


def test_plain_schemas_fill_ready_made_columns_without_asking_the_model():
    from unittest.mock import MagicMock, patch
    from syda.generate import SyntheticDataGenerator
    from syda.schemas import ModelConfig

    with patch("syda.llm._build_pydantic_ai_model", return_value=MagicMock()):
        g = SyntheticDataGenerator(model_config=ModelConfig(generation_mode="direct"))
    asked = []

    def fake_llm(schema, prompt, size):
        asked.append(dict(schema))
        return pd.DataFrame({"id": range(1, size + 1), "note": ["hello"] * size}), 0, 0

    schema = {"Customer": {
        "id": {"type": "integer", "primary_key": True},
        "city": {"type": "text", "generator": "us_address.city"},
        "zip": {"type": "text", "generator": "us_address.zip"},
        "note": {"type": "text"},
    }}
    with patch.object(g, "_generate_data_with_llm", side_effect=fake_llm):
        result = g.generate_for_schemas(schemas=schema, sample_sizes={"Customer": 12})
    customers = result["Customer"]
    assert list(customers.columns) == ["id", "city", "zip", "note"]
    assert asked and all("city" not in s and "zip" not in s for s in asked)
    places = _places()
    assert all(places[z]["city"] == c for c, z in zip(customers["city"], customers["zip"]))


def test_low_variety_flags_short_lists_but_not_chosen_values():
    rows = 2000
    frames = {"Member": pd.DataFrame({
        "city": [f"City{i % 15}" for i in range(rows)],          # 15 cities for 2,000 members
        "state": [["CA", "NY"][i % 2] for i in range(rows)],     # chosen on purpose (enum)
        "zip_code": [f"{i:05d}" for i in range(rows)],           # plenty
        "status": ["a"] * rows,                                   # not a ready-made kind
    })}
    schemas = {"Member": {"city": "text", "state": {"type": "text", "constraints": {"enum": ["CA", "NY"]}},
                          "zip_code": "text", "status": "text"}}
    found = ready_made.low_variety(frames, schemas)
    assert [(f["column"], f["distinct"], f["generator"]) for f in found] == [("city", 15, "us_address.city")]
    assert found[0]["label"] == "US address · City"
    assert ready_made.low_variety({"Member": frames["Member"].head(100)}, schemas) == []


def test_text_reused_for_many_rows_is_not_written_for_one_rows_place():
    """Free text written for 200 rows and reused for the rest mustn't name a row's city."""
    generator = CodeGenerator(threshold=10)
    result = ScenarioEngine(generator).generate(_members_definition(), instance_count=450)
    members = result.tables["Member"]
    assert members["note"].notna().all()
    asked = "".join(generator.prompts.get("Member", "") for _ in [0])
    shown_cities = [city for city in set(members["city"]) if f'"city": "{city}"' in asked]
    assert shown_cities == [] and "places" in asked
    # Small tables still show each row's values, so its text can mention them.
    small = CodeGenerator(threshold=10)
    few = ScenarioEngine(small).generate(_members_definition(), instance_count=30).tables["Member"]
    assert any(f'"city": "{city}"' in small.prompts["Member"] for city in few["city"])


def test_each_run_draws_new_values_unless_a_seed_is_given():
    columns = {"z": "us_address.zip", "n": "person.full_name"}
    assert ready_made.fill(columns, 50) != ready_made.fill(columns, 50)
    assert ready_made.fill(columns, 50, seed=5) == ready_made.fill(columns, 50, seed=5)


def _rows(name):
    with gzip.open(DATA / name, "rt", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


@pytest.mark.parametrize("country", ready_made.COUNTRIES)
def test_every_country_has_places_and_names(country):
    places = _rows(f"places_{country.lower()}.csv.gz")
    names = _rows(f"names_{country.lower()}.csv.gz")
    assert len(places) > 1000 and all(p["postcode"] and p["city"] and p["region"] and float(p["weight"]) > 0 for p in places)
    if country == "FR":  # no business-only CEDEX postcodes
        assert not any("cedex" in f"{p['postcode']} {p['city']}".lower() for p in places)
    assert {"F", "M"} <= {n["sex"] for n in names if n["kind"] == "first"}
    assert sum(n["kind"] == "last" for n in names) >= 40


def test_addresses_in_any_country_are_real_places_and_people_live_there():
    out = ready_made.fill(
        {"country": "address.country", "city": "address.city", "region": "address.region", "zip": "address.postcode",
         "address": "address.full_address", "name": "person.full_name", "email": "person.email", "phone": "person.phone"},
        3000, seed=4)
    assert set(out["country"]) == set(ready_made.COUNTRIES)
    places = {cc: {(p["postcode"], p["city"], p["region"]) for p in _rows(f"places_{cc.lower()}.csv.gz")} for cc in ready_made.COUNTRIES}
    for i in range(3000):
        country = out["country"][i]
        assert (out["zip"][i], out["city"][i], out["region"][i]) in places[country]
        assert out["zip"][i] in out["address"][i] and out["city"][i] in out["address"][i]
        assert out["email"][i].isascii() and out["email"][i].split("@")[1] in ("example.com", "example.net", "example.org")
        phone = out["phone"][i]
        if country in ("US", "CA"):
            assert phone[6:12] == "555-01"
        elif country == "GB":
            assert phone.startswith("07700 900")
        elif country == "AU":
            assert phone[:7] in ("02 5550", "03 7010", "07 5550", "08 7010")
        else:
            assert " 555 01" in phone
    japanese = [n for n, c in zip(out["name"], out["country"]) if c == "JP"]
    assert japanese and all(" " not in n and not n.isascii() for n in japanese)


def test_an_enum_or_known_value_on_country_picks_the_countries():
    out = ready_made.fill({"c": "address.country", "city": "address.city"}, 500, seed=1,
                          constraints={"c": {"enum": ["Germany", "fr"]}})
    assert set(out["c"]) == {"DE", "FR"}
    kept = ready_made.fill({"c": "address.country", "r": "address.region"}, 3, seed=1,
                           known=[{"c": "JP"}, {"c": "Canada", "r": "QC"}, {}], constraints={"c": {"enum": ["NL"]}})
    assert kept["c"][:2] == ["JP", "Canada"] and kept["r"][1] == "QC" and kept["c"][2] == "NL"
    assert ready_made.country_code("uk") == "GB" and ready_made.country_code("Atlantis") is None


def test_custom_generators_follow_the_rows_country():
    name = ready_made.generator("person.full_name", seed=2)
    frame = pd.DataFrame({"country": ["JP", "US"]})
    japanese, american = frame.apply(lambda row: name(row, "n"), axis=1)
    assert not japanese.isascii() and american.isascii()
    city = ready_made.generator("address.city", seed=2, countries=["IT"])
    italian = {p["city"] for p in _rows("places_it.csv.gz")}
    assert all(c in italian for c in pd.DataFrame({"x": range(20)}).apply(lambda row: city(row, "c"), axis=1))


def test_emails_are_shaped_like_peoples_own_and_never_repeat():
    out = ready_made.fill({"st": "us_address.state", "f": "person.first_name", "l": "person.last_name", "e": "person.email"},
                          20000, seed=8)
    assert len(set(out["e"])) == 20000  # no unique constraint needed: two people never share an address
    shapes = set()
    for first, last, email in zip(out["f"], out["l"], out["e"]):
        local = email.split("@")[0]
        f, l = ready_made._ascii_parts(first, "US"), ready_made._ascii_parts(last, "US")
        assert local[:1] in (f[0][:1], l[0][:1]) and (f[0][:3] in local or l[0][:3] in local), (first, last, email)
        shapes.add(re.sub(r"[a-z]+", "a", re.sub(r"\d+", "9", local)))
    assert {"a.a", "a", "a_a", "a9", "a.a9"} <= shapes  # first.last, firstlast/flast, first_last, a birth year, ...
    digits = sum(any(ch.isdigit() for ch in e.split("@")[0]) for e in out["e"]) / 20000
    assert 0.25 < digits < 0.6  # many, not all, have a year or digits


def test_email_names_lose_accents_the_way_people_type_them():
    assert ready_made._ascii_parts("José-María", "ES") == ["jose", "maria"]
    assert ready_made._ascii_parts("Müller", "DE") == ["mueller"]
    assert ready_made._ascii_parts("Müller", "FR") == ["muller"]
    assert ready_made._ascii_parts("Øster Straße", "NL") == ["oster", "strasse"]


def test_two_columns_of_one_generator_are_two_entities():
    columns = {
        "origin_postcode": "us_address.zip", "destination_postcode": "us_address.zip",
        "origin_city": "us_address.city", "destination_city": "us_address.city",
        "sender": "person.full_name", "recipient": "person.full_name",
    }
    values = ready_made.fill(columns, 200, seed=7, salt="shipments")
    assert set(values) == set(columns)
    assert sum(a != b for a, b in zip(values["origin_postcode"], values["destination_postcode"])) > 190
    assert sum(a != b for a, b in zip(values["sender"], values["recipient"])) > 190
    # Each copy is still one place: the first ZIP goes with the first city, as a lone column would.
    alone = ready_made.fill({"origin_postcode": "us_address.zip", "origin_city": "us_address.city"}, 200, seed=7, salt="shipments")
    assert alone["origin_postcode"] == values["origin_postcode"] and alone["origin_city"] == values["origin_city"]
