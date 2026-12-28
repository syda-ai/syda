"""Ready-made generators: realistic values that code and models get wrong.

A model asked for 50,000 addresses writes code with a dozen cities; asked for
ZIP codes it invents ones that don't belong to the city. Ready-made generators
fill such columns from real reference data instead, and fill related columns
together so they agree: a row's city, state, ZIP and county are one real
place, its email is made from its name the way people pick one, its phone has an area code of its
state.

Name a generator for a column with ``"generator": "<group>.<field>"`` in the
schema (scenarios, YAML/JSON schemas, the Studio column editor), or use one as
a custom generator in code::

    from syda.ready_made import generator
    custom_generators = {"Member": {"city": generator("us_address.city", seed=7),
                                    "state": generator("us_address.state", seed=7)}}

Columns of the same group with the same seed describe the same entity per row.
``address.*`` is a real place in one of ``COUNTRIES`` (an ``enum`` on the
``address.country`` column picks which); ``person.*`` then follows each row's
country. ``catalog()`` lists every generator. Data: GeoNames postal codes and
places (CC BY 4.0, https://www.geonames.org/), US Census Bureau population
estimates and name lists (public domain) and Faker's name lists (MIT); a yearly
job reruns ``scripts/build_ready_made_data.py`` to update them.
"""
from __future__ import annotations

import csv
import gzip
import hashlib
import secrets
import unicodedata
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

_DATA = Path(__file__).with_name("data")

__all__ = ["COUNTRIES", "ReadyMade", "catalog", "country_code", "fill", "generator", "is_ready_made", "label", "lookup", "low_variety", "suggest", "UnknownGenerator"]


class UnknownGenerator(ValueError):
    """A schema names a ready-made generator that doesn't exist."""


@dataclass(frozen=True)
class Field:
    name: str
    type: str
    description: str
    hints: Tuple[str, ...] = ()  # column names this field usually has


@dataclass(frozen=True)
class ReadyMade:
    group: str
    label: str
    description: str
    fields: Tuple[Field, ...] = field(default_factory=tuple)

    def field(self, name: str) -> Optional[Field]:
        return next((f for f in self.fields if f.name == name), None)


_CATALOG: Tuple[ReadyMade, ...] = (
    ReadyMade("us_address", "US address", "A real US place per row (weighted by population): city, state, ZIP and county agree.", (
        Field("street_address", "text", "Street", ("street", "street_address", "address_line1", "address1", "address_line_1", "street_line")),
        Field("city", "text", "City", ("city", "town", "city_name")),
        Field("state", "text", "State (2 letters)", ("state", "state_code", "st")),
        Field("state_name", "text", "State name", ("state_name",)),
        Field("zip", "text", "ZIP code", ("zip", "zip_code", "zipcode", "postal_code", "postcode")),
        Field("county", "text", "County", ("county", "county_name")),
        Field("latitude", "float", "Latitude", ("latitude", "lat")),
        Field("longitude", "float", "Longitude", ("longitude", "lon", "lng")),
        Field("full_address", "text", "Full address", ("address", "full_address", "mailing_address")),
    )),
    ReadyMade("address", "Address (any country)", "A real place per row in one of 14 countries (weighted by population): country, city, region and postcode agree. An allowed-values list on the country column picks the countries.", (
        Field("country", "text", "Country (2 letters)", ("country", "country_code", "country_iso")),
        Field("country_name", "text", "Country name", ("country_name",)),
        Field("street_address", "text", "Street", ()),
        Field("city", "text", "City", ()),
        Field("region", "text", "Region / state", ("region", "province", "prefecture", "state_province")),
        Field("postcode", "text", "Postcode", ()),
        Field("county", "text", "District / county", ("district",)),
        Field("latitude", "float", "Latitude", ()),
        Field("longitude", "float", "Longitude", ()),
        Field("full_address", "text", "Full address", ()),
    )),
    ReadyMade("person", "Person", "A person per row: names common in the row's country (the US unless an any-country address says otherwise), an email made from the name the way people pick one (first.last, initials, a birth year or birthday, a few digits), no two alike, at a reserved example.* domain, phone in that country's format from a range kept for fiction where the country has one.", (
        Field("first_name", "text", "First name", ("first_name", "firstname", "given_name")),
        Field("last_name", "text", "Last name", ("last_name", "lastname", "surname", "family_name")),
        Field("full_name", "text", "Full name", ("full_name", "member_name", "patient_name", "customer_name", "subscriber_name")),
        Field("sex", "text", "Sex (F/M)", ("sex", "gender")),
        Field("email", "text", "Email", ("email", "email_address")),
        Field("phone", "text", "Phone", ("phone", "phone_number", "telephone", "mobile")),
    )),
    ReadyMade("npi", "NPI", "US National Provider Identifier: 10 digits with a valid check digit.", (
        Field("number", "text", "Number", ("npi", "provider_npi", "npi_number", "rendering_npi", "billing_npi")),
    )),
    ReadyMade("icd10", "ICD-10-CM diagnosis", "A common ICD-10-CM diagnosis per row; code and description agree.", (
        Field("code", "text", "Code", ("icd10", "icd10_code", "icd_code", "diagnosis_code", "dx_code", "primary_diagnosis")),
        Field("description", "text", "Description", ("diagnosis", "diagnosis_description", "dx_description")),
    )),
    ReadyMade("payment_card", "Payment card (test)", "Published test card numbers only (they can't be charged); brand, last four and expiry agree.", (
        Field("number", "text", "Number", ("card_number", "pan", "credit_card_number")),
        Field("brand", "text", "Brand", ("card_brand", "card_type")),
        Field("last4", "text", "Last four", ("last4", "card_last4", "last_four")),
        Field("expiry", "text", "Expiry (MM/YY)", ("expiry", "expiration", "card_expiry", "exp_date")),
    )),
    ReadyMade("iban", "IBAN", "An IBAN with valid check digits (DE, GB, FR, NL, ES).", (
        Field("number", "text", "Number", ("iban",)),
    )),
    ReadyMade("us_routing_number", "US bank routing number", "Nine digits with a valid ABA checksum.", (
        Field("number", "text", "Number", ("routing_number", "aba", "aba_number", "routing")),
    )),
)
_BY_GROUP = {item.group: item for item in _CATALOG}


def catalog() -> List[Dict[str, Any]]:
    """Every ready-made generator, for people and models choosing one."""
    return [
        {"group": item.group, "label": item.label, "description": item.description,
         "fields": [{"name": f"{item.group}.{f.name}", "field": f.name, "type": f.type,
                     "description": f.description, "hints": list(f.hints)} for f in item.fields]}
        for item in _CATALOG
    ]


def lookup(spec: str) -> Tuple[ReadyMade, Field]:
    group, _, name = str(spec).partition(".")
    item = _BY_GROUP.get(group)
    found = item.field(name) if item else None
    if item is None or found is None:
        known = ", ".join(f"{i.group}.{f.name}" for i in _CATALOG for f in i.fields)
        raise UnknownGenerator(f"Unknown ready-made generator {spec!r}. Known: {known}")
    return item, found


def is_ready_made(spec: Any) -> bool:
    try:
        lookup(spec)
        return True
    except UnknownGenerator:
        return False


def suggest(column: str) -> Optional[str]:
    """The ready-made generator a column name usually wants, if any."""
    name = column.lower()
    for item in _CATALOG:
        for f in item.fields:
            if name in f.hints:
                return f"{item.group}.{f.name}"
    return None


def label(spec: str) -> str:
    """"US address · City" for "us_address.city"."""
    item, f = lookup(spec)
    return f"{item.label} · {f.description}"


# A column a ready-made generator could fill, made with fewer different values
# than this in a big table, has probably been filled from a short list.
_FEW = {"state": 20, "sex": 0}
_MIN_ROWS = 1000


def low_variety(frames: Mapping[str, Any], schemas: Mapping[str, Mapping[str, Any]]) -> List[Dict[str, Any]]:
    """Columns that look like a ready-made field but repeat a few values.

    Only columns with no generator and no allowed-values list (a list means the
    few values were chosen on purpose), in tables of at least 1,000 rows.
    """
    found = []
    for table, frame in frames.items():
        schema = schemas.get(table) or {}
        if frame is None or len(frame) < _MIN_ROWS:
            continue
        for column in frame.columns:
            spec = suggest(str(column))
            definition = schema.get(column)
            if not spec or (isinstance(definition, Mapping) and (
                    definition.get("generator") or (definition.get("constraints") or {}).get("enum") or definition.get("enum"))):
                continue
            field_name = spec.split(".", 1)[1]
            limit = _FEW.get(field_name, 50)
            distinct = int(frame[column].nunique(dropna=True))
            if 0 < distinct < limit:
                found.append({"table": table, "column": str(column), "distinct": distinct, "rows": len(frame),
                              "generator": spec, "label": label(spec)})
    return found


# ── Reference data ───────────────────────────────────────────────────────────

def _read(name: str) -> List[Dict[str, str]]:
    with gzip.open(_DATA / name, "rt", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


COUNTRIES = ("US", "CA", "GB", "AU", "NZ", "DE", "FR", "ES", "IT", "NL", "IN", "MX", "BR", "JP")
_COUNTRY_NAMES = {
    "US": "United States", "CA": "Canada", "GB": "United Kingdom", "AU": "Australia", "NZ": "New Zealand",
    "DE": "Germany", "FR": "France", "ES": "Spain", "IT": "Italy", "NL": "Netherlands", "IN": "India",
    "MX": "Mexico", "BR": "Brazil", "JP": "Japan",
}
_COUNTRY_ALIASES = {
    **{name.lower(): code for code, name in _COUNTRY_NAMES.items()},
    "usa": "US", "united states of america": "US", "uk": "GB", "great britain": "GB", "england": "GB",
    "deutschland": "DE", "españa": "ES", "espana": "ES", "italia": "IT", "holland": "NL", "the netherlands": "NL",
    "méxico": "MX", "brasil": "BR", "nippon": "JP",
}


def country_code(value: Any) -> Optional[str]:
    """ "DE", "de", "Germany" → "DE"; None for a country without bundled data."""
    if not isinstance(value, str) or not value.strip():
        return None
    text = value.strip()
    code = _COUNTRY_ALIASES.get(text.lower()) or text.upper()
    return code if code in _COUNTRY_NAMES else None


@lru_cache(maxsize=None)
def _places(country: str = "US") -> Dict[str, Any]:
    rows = _read(f"places_{country.lower()}.csv.gz")
    weights = np.array([float(r["weight"]) for r in rows])
    by_region: Dict[str, np.ndarray] = {}
    regions = np.array([r["region"] for r in rows])
    for region in np.unique(regions):
        by_region[str(region)] = np.flatnonzero(regions == region)
    return {"rows": rows, "weights": weights, "by_state": by_region}


@lru_cache(maxsize=None)
def _names(country: str = "US") -> Dict[str, Any]:
    rows = _read(f"names_{country.lower()}.csv.gz")
    first = [r for r in rows if r["kind"] == "first"]
    last = [r for r in rows if r["kind"] == "last"]
    return {
        "first": [r["name"] for r in first], "first_latin": [r["latin"] or r["name"] for r in first],
        "sex": [r["sex"] for r in first], "first_w": np.array([float(r["weight"]) for r in first]),
        "last": [r["name"] for r in last], "last_latin": [r["latin"] or r["name"] for r in last],
        "last_w": np.array([float(r["weight"]) for r in last]),
    }


_STREETS = (
    "Main", "Oak", "Maple", "Cedar", "Pine", "Elm", "Washington", "Lake", "Hill", "Park", "Walnut", "Sunset",
    "Lincoln", "Jackson", "Church", "River", "Highland", "Spring", "Mill", "Willow", "Meadow", "Forest",
    "Franklin", "Ridge", "Center", "Jefferson", "Madison", "Cherry", "Chestnut", "Adams", "Hickory", "Dogwood",
    "Lakeview", "Valley", "Broad", "Prospect", "Union", "Pleasant", "Liberty", "Grove", "Birch", "Magnolia",
    "Laurel", "Spruce", "Poplar", "Sycamore", "Aspen", "Railroad", "School", "College", "Market", "Water",
    "Front", "Second", "Third", "Fourth", "Fifth", "Sixth", "Seventh", "Eighth", "Ninth", "Tenth",
)
_SUFFIXES = ("St", "Ave", "Rd", "Dr", "Ln", "Blvd", "Ct", "Way", "Pl", "Cir")
_SUFFIX_WEIGHTS = np.array([30, 22, 16, 12, 6, 4, 4, 3, 2, 1], dtype=float)
# Common street names, for countries whose streets aren't "<number> <name> <suffix>".
_LOCAL_STREETS = {
    "DE": ("{name} {n}", ("Hauptstraße", "Bahnhofstraße", "Gartenstraße", "Schulstraße", "Dorfstraße", "Bergstraße", "Lindenstraße", "Kirchstraße", "Waldstraße", "Ringstraße")),
    "NL": ("{name} {n}", ("Kerkstraat", "Dorpsstraat", "Schoolstraat", "Molenstraat", "Stationsweg", "Julianastraat", "Beatrixstraat", "Wilhelminastraat", "Kastanjelaan", "Eikenlaan")),
    "FR": ("{n} {name}", ("rue de la République", "rue Victor Hugo", "avenue Jean Jaurès", "rue Pasteur", "rue de la Gare", "place de l'Église", "rue du Moulin", "boulevard Gambetta", "rue des Écoles", "chemin des Vignes")),
    "ES": ("{name}, {n}", ("Calle Mayor", "Calle Real", "Avenida de la Constitución", "Plaza de España", "Calle Nueva", "Calle del Sol", "Calle Iglesia", "Avenida de Andalucía", "Calle San José", "Paseo del Prado")),
    "IT": ("{name}, {n}", ("Via Roma", "Via Garibaldi", "Via Mazzini", "Corso Italia", "Via Cavour", "Piazza della Repubblica", "Via Dante", "Via Verdi", "Via Marconi", "Viale Europa")),
    "MX": ("{name} {n}", ("Av. Juárez", "Calle Hidalgo", "Calle Morelos", "Av. Reforma", "Calle Allende", "Av. Insurgentes", "Calle Zaragoza", "Calle Madero", "Av. Revolución", "Calle Independencia")),
    "BR": ("{name}, {n}", ("Rua das Flores", "Rua São José", "Avenida Brasil", "Rua Sete de Setembro", "Rua XV de Novembro", "Avenida Getúlio Vargas", "Rua Tiradentes", "Rua da Paz", "Rua Santos Dumont", "Rua Dom Pedro II")),
    "GB": ("{n} {name}", ("High Street", "Station Road", "Church Lane", "Victoria Road", "Mill Lane", "Park Road", "London Road", "Green Lane", "Queen Street", "Manor Road")),
    "IN": ("{n}, {name}", ("MG Road", "Station Road", "Main Road", "Gandhi Road", "Nehru Road", "Park Street", "Temple Street", "Church Road", "Market Road", "Lake View Road")),
}
# Phone numbers kept for fiction: NANP 555-0100..0199, Ofcom's drama ranges, ACMA's fictitious ranges.
_CA_AREA_CODES = {
    "ON": "416 647 905 289 613 343 519 226 705 249 807", "QC": "514 438 450 418 581 819 873", "BC": "604 778 250 236",
    "AB": "403 587 780 825", "MB": "204 431", "SK": "306 639", "NS": "902 782", "PE": "902 782", "NB": "506",
    "NL": "709", "YT": "867", "NT": "867", "NU": "867",
}
_AU_FICTION = {"NSW": "02 5550", "ACT": "02 5550", "VIC": "03 7010", "TAS": "03 7010", "QLD": "07 5550", "SA": "08 7010", "WA": "08 7010", "NT": "08 7010"}
_CALLING_CODES = {"NZ": "64", "DE": "49", "FR": "33", "ES": "34", "IT": "39", "NL": "31", "IN": "91", "MX": "52", "BR": "55", "JP": "81"}
_DOMAINS = ("example.com", "example.net", "example.org")  # reserved (RFC 2606): never anyone's real address

# Area codes in use in each state (a subset for the larger states).
_AREA_CODES = {
    "AL": "205 251 256 334", "AK": "907", "AZ": "480 520 602 623 928", "AR": "479 501 870",
    "CA": "209 213 310 415 510 530 559 619 626 650 707 714 760 805 818 858 909 916 925 949",
    "CO": "303 719 720 970", "CT": "203 860", "DE": "302", "DC": "202",
    "FL": "239 305 321 352 386 407 561 727 754 772 813 850 904 941 954", "GA": "229 404 478 678 706 770 912",
    "HI": "808", "ID": "208", "IL": "217 309 312 618 630 708 773 815 847", "IN": "219 260 317 574 765 812",
    "IA": "319 515 563 641 712", "KS": "316 620 785 913", "KY": "270 502 606 859", "LA": "225 318 337 504 985",
    "ME": "207", "MD": "240 301 410 443", "MA": "413 508 617 781 978",
    "MI": "231 248 269 313 517 586 616 734 810 906 989", "MN": "218 320 507 612 651 763 952",
    "MS": "228 601 662", "MO": "314 417 573 636 660 816", "MT": "406", "NE": "308 402", "NV": "702 775",
    "NH": "603", "NJ": "201 609 732 856 908 973", "NM": "505 575",
    "NY": "212 315 347 516 518 585 607 631 716 718 845 914", "NC": "252 336 704 828 910 919 980", "ND": "701",
    "OH": "216 330 419 440 513 614 740 937", "OK": "405 580 918", "OR": "503 541 971",
    "PA": "215 267 412 484 570 610 717 724 814", "RI": "401", "SC": "803 843 864", "SD": "605",
    "TN": "423 615 731 865 901 931",
    "TX": "210 214 254 281 361 409 432 469 512 713 806 817 830 832 903 915 936 940 956 972 979",
    "UT": "385 435 801", "VT": "802", "VA": "276 434 540 571 703 757 804", "WA": "206 253 360 425 509",
    "WV": "304", "WI": "262 414 608 715 920", "WY": "307",
}

# Common ICD-10-CM diagnoses (code: description), public domain (CDC/CMS).
_ICD10 = {
    "I10": "Essential (primary) hypertension", "E11.9": "Type 2 diabetes mellitus without complications",
    "E78.5": "Hyperlipidemia, unspecified", "E78.00": "Pure hypercholesterolemia, unspecified",
    "Z00.00": "Encounter for general adult medical examination without abnormal findings",
    "Z00.01": "Encounter for general adult medical examination with abnormal findings",
    "Z00.129": "Encounter for routine child health examination without abnormal findings",
    "Z23": "Encounter for immunization", "J06.9": "Acute upper respiratory infection, unspecified",
    "J02.9": "Acute pharyngitis, unspecified", "J01.90": "Acute sinusitis, unspecified",
    "J20.9": "Acute bronchitis, unspecified", "J18.9": "Pneumonia, unspecified organism",
    "J45.909": "Unspecified asthma, uncomplicated", "J44.9": "Chronic obstructive pulmonary disease, unspecified",
    "U07.1": "COVID-19", "R05.9": "Cough, unspecified", "R50.9": "Fever, unspecified",
    "R51.9": "Headache, unspecified", "R10.9": "Unspecified abdominal pain", "R07.9": "Chest pain, unspecified",
    "R53.83": "Other fatigue", "R42": "Dizziness and giddiness", "R11.2": "Nausea with vomiting, unspecified",
    "M54.50": "Low back pain, unspecified", "M54.2": "Cervicalgia", "M25.561": "Pain in right knee",
    "M25.562": "Pain in left knee", "M25.511": "Pain in right shoulder", "M17.11": "Unilateral primary osteoarthritis, right knee",
    "M79.7": "Fibromyalgia", "M81.0": "Age-related osteoporosis without current pathological fracture",
    "F32.9": "Major depressive disorder, single episode, unspecified", "F41.1": "Generalized anxiety disorder",
    "F41.9": "Anxiety disorder, unspecified", "F90.0": "Attention-deficit hyperactivity disorder, predominantly inattentive type",
    "F43.10": "Post-traumatic stress disorder, unspecified", "G47.00": "Insomnia, unspecified",
    "G43.909": "Migraine, unspecified, not intractable, without status migrainosus",
    "E03.9": "Hypothyroidism, unspecified", "E66.9": "Obesity, unspecified", "E55.9": "Vitamin D deficiency, unspecified",
    "D64.9": "Anemia, unspecified", "N39.0": "Urinary tract infection, site not specified",
    "N18.3": "Chronic kidney disease, stage 3 (moderate)", "K21.9": "Gastro-esophageal reflux disease without esophagitis",
    "K59.00": "Constipation, unspecified", "K58.9": "Irritable bowel syndrome without diarrhea",
    "I25.10": "Atherosclerotic heart disease of native coronary artery without angina pectoris",
    "I48.91": "Unspecified atrial fibrillation", "I50.9": "Heart failure, unspecified",
    "L70.0": "Acne vulgaris", "L30.9": "Dermatitis, unspecified", "B35.1": "Tinea unguium",
    "H10.9": "Unspecified conjunctivitis", "H66.90": "Otitis media, unspecified, unspecified ear",
    "H52.13": "Myopia, bilateral", "S93.401A": "Sprain of unspecified ligament of right ankle, initial encounter",
    "S61.411A": "Laceration without foreign body of right hand, initial encounter",
    "S06.0X0A": "Concussion without loss of consciousness, initial encounter",
    "Z34.90": "Encounter for supervision of normal pregnancy, unspecified, unspecified trimester",
    "O80": "Encounter for full-term uncomplicated delivery", "Z30.09": "Encounter for other general counseling and advice on contraception",
    "Z12.31": "Encounter for screening mammogram for malignant neoplasm of breast",
    "Z12.11": "Encounter for screening for malignant neoplasm of colon", "Z13.220": "Encounter for screening for lipoid disorders",
    "Z79.4": "Long term (current) use of insulin", "Z79.899": "Other long term (current) drug therapy",
    "Z71.3": "Dietary counseling and surveillance", "Z68.30": "Body mass index [BMI] 30.0-30.9, adult",
    "C50.911": "Malignant neoplasm of unspecified site of right female breast", "C61": "Malignant neoplasm of prostate",
    "C34.90": "Malignant neoplasm of unspecified part of unspecified bronchus or lung",
    "E10.9": "Type 1 diabetes mellitus without complications", "E11.65": "Type 2 diabetes mellitus with hyperglycemia",
    "E11.22": "Type 2 diabetes mellitus with diabetic chronic kidney disease",
    "G89.29": "Other chronic pain", "G30.9": "Alzheimer's disease, unspecified", "G20.A1": "Parkinson's disease without dyskinesia, without mention of fluctuations",
    "I63.9": "Cerebral infarction, unspecified", "I21.9": "Acute myocardial infarction, unspecified",
    "K35.80": "Unspecified acute appendicitis", "K80.20": "Calculus of gallbladder without cholecystitis without obstruction",
    "N20.0": "Calculus of kidney", "N40.0": "Benign prostatic hyperplasia without lower urinary tract symptoms",
    "R73.03": "Prediabetes", "R31.9": "Hematuria, unspecified", "A09": "Infectious gastroenteritis and colitis, unspecified",
    "B34.9": "Viral infection, unspecified", "J30.9": "Allergic rhinitis, unspecified", "T78.40XA": "Allergy, unspecified, initial encounter",
    "F17.210": "Nicotine dependence, cigarettes, uncomplicated", "F10.20": "Alcohol dependence, uncomplicated",
    "Z87.891": "Personal history of nicotine dependence", "Z91.81": "History of falling",
    "W19.XXXA": "Unspecified fall, initial encounter",
}
# Published test card numbers (Stripe/processor docs): valid format, never chargeable.
_TEST_CARDS = (
    ("4242424242424242", "Visa"), ("4000056655665556", "Visa"), ("4012888888881881", "Visa"),
    ("4111111111111111", "Visa"), ("5555555555554444", "Mastercard"), ("2223003122003222", "Mastercard"),
    ("5200828282828210", "Mastercard"), ("5105105105105100", "Mastercard"), ("378282246310005", "American Express"),
    ("371449635398431", "American Express"), ("6011111111111117", "Discover"), ("6011000990139424", "Discover"),
    ("3056930009020004", "Diners Club"), ("36227206271667", "Diners Club"), ("3566002020360505", "JCB"),
    ("6200000000000005", "UnionPay"),
)
_IBAN_FORMATS = {"DE": "18n", "GB": "4a14n", "FR": "23n", "NL": "4a10n", "ES": "20n"}
_GB_BANKS = ("NWBK", "BARC", "LOYD", "HBUK", "MIDL")
_NL_BANKS = ("ABNA", "INGB", "RABO", "TRIO", "SNSB")


# ── Filling ──────────────────────────────────────────────────────────────────

def _seed_for(seed: Optional[int], *parts: Any) -> int:
    text = "|".join(str(p) for p in (seed, *parts))
    return int.from_bytes(hashlib.blake2b(text.encode(), digest_size=8).digest(), "big")


def _pick(rng: np.random.Generator, weights: np.ndarray, count: int, among: Optional[np.ndarray] = None) -> np.ndarray:
    if among is not None:
        w = weights[among]
        return among[rng.choice(len(among), size=count, p=w / w.sum())]
    return rng.choice(len(weights), size=count, p=weights / weights.sum())


def _street(rng: np.random.Generator, country: str) -> str:
    number = int(rng.integers(1, 9999 if country in ("US", "CA", "AU", "NZ") else 200))
    if country == "JP":
        return f"{int(rng.integers(1, 6))}-{int(rng.integers(1, 30))}-{int(rng.integers(1, 20))}"
    if country in _LOCAL_STREETS:
        pattern, names = _LOCAL_STREETS[country]
        return pattern.format(n=number, name=names[int(rng.integers(0, len(names)))])
    suffix = _SUFFIXES[int(rng.choice(len(_SUFFIXES), p=_SUFFIX_WEIGHTS / _SUFFIX_WEIGHTS.sum()))]
    return f"{number} {_STREETS[int(rng.integers(0, len(_STREETS)))]} {suffix}"


def _full_address(country: str, street: str, place: Mapping[str, str]) -> str:
    city, region, postcode = place["city"], place["region"], place["postcode"]
    if country in ("US", "CA", "AU"):
        return f"{street}, {city}, {region} {postcode}"
    if country in ("GB", "NZ"):
        return f"{street}, {city} {postcode}"
    if country == "JP":
        return f"〒{postcode} {region} {city} {street}"
    if country == "IN":
        return f"{street}, {city}, {region} {postcode}"
    if country == "BR":
        return f"{street}, {city} - {region}, {postcode}"
    return f"{street}, {postcode} {city}"


def _place(rng: np.random.Generator, country: str, region: Optional[str], allowed: Optional[Sequence[str]]) -> Dict[str, str]:
    data = _places(country)
    rows, weights, by_region = data["rows"], data["weights"], data["by_state"]
    pool = None
    if region and region in by_region:
        pool = by_region[region]
    elif allowed:
        usable = [by_region[r] for r in allowed if r in by_region]
        pool = np.concatenate(usable) if usable else None
    return rows[_pick(rng, weights, 1, pool)[0]]


def _addresses(rng: np.random.Generator, count: int, states: List[Optional[str]], allowed: Optional[Sequence[str]]) -> List[Dict[str, Any]]:
    """US places (the us_address group)."""
    data = _places("US")
    rows, weights, by_state = data["rows"], data["weights"], data["by_state"]
    pool = None
    if allowed:
        usable = [by_state[s] for s in allowed if s in by_state]
        pool = np.concatenate(usable) if usable else None
    chosen = _pick(rng, weights, count, pool)
    out = []
    for i in range(count):
        wanted = states[i]
        index = chosen[i]
        if wanted and wanted in by_state and rows[index]["region"] != wanted:
            index = _pick(rng, weights, 1, by_state[wanted])[0]
        place = rows[index]
        street = _street(rng, "US")
        out.append({
            "street_address": street, "city": place["city"], "state": place["region"],
            "state_name": place["region_name"], "zip": place["postcode"], "county": place["county"],
            "latitude": float(place["latitude"]), "longitude": float(place["longitude"]),
            "full_address": _full_address("US", street, place),
        })
    return out


def _groups(keys: Sequence[Any]) -> Dict[Any, List[int]]:
    found: Dict[Any, List[int]] = {}
    for i, key in enumerate(keys):
        found.setdefault(key, []).append(i)
    return found


def _world_addresses(
    rng: np.random.Generator, count: int, countries: List[Optional[str]], allowed: Optional[Sequence[Any]], regions: List[Optional[str]],
) -> List[Dict[str, Any]]:
    """Places in any bundled country (the address group); ``allowed`` limits the countries."""
    pool = [c for c in (country_code(a) for a in (allowed or ())) if c] or list(COUNTRIES)
    picks = rng.integers(0, len(pool), size=count)
    chosen = [c if c in _COUNTRY_NAMES else pool[picks[i]] for i, c in enumerate(countries)]
    places: List[Dict[str, str]] = [{}] * count
    for (country, region), rows in _groups(list(zip(chosen, regions))).items():
        data = _places(country)
        among = data["by_state"].get(region) if region else None
        for i, index in zip(rows, _pick(rng, data["weights"], len(rows), among)):
            places[i] = data["rows"][index]
    out = []
    for country, place in zip(chosen, places):
        street = _street(rng, country)
        out.append({
            "country": country, "country_name": _COUNTRY_NAMES[country], "street_address": street,
            "city": place["city"], "region": place["region"], "postcode": place["postcode"], "county": place["county"],
            "latitude": float(place["latitude"]), "longitude": float(place["longitude"]),
            "full_address": _full_address(country, street, place),
        })
    return out


def _phone(rng: np.random.Generator, country: str, region: Optional[str]) -> str:
    tail = f"{int(rng.integers(0, 100)):02d}"
    if country == "US":
        codes = _AREA_CODES.get(region or "") or _AREA_CODES[str(rng.choice(sorted(_AREA_CODES)))]
        return f"({rng.choice(codes.split())}) 555-01{tail}"
    if country == "CA":
        codes = _CA_AREA_CODES.get(region or "") or _CA_AREA_CODES[str(rng.choice(sorted(_CA_AREA_CODES)))]
        return f"({rng.choice(codes.split())}) 555-01{tail}"
    if country == "GB":
        return f"07700 900{int(rng.integers(0, 1000)):03d}"
    if country == "AU":
        prefix = _AU_FICTION.get(region or "") or str(rng.choice(sorted(set(_AU_FICTION.values()))))
        return f"{prefix} {int(rng.integers(0, 10000)):04d}"
    # No published fiction range: the country code, then 555 01XX, which reads as made up.
    return f"+{_CALLING_CODES.get(country, '1')} 555 01{tail}"


def _people(
    rng: np.random.Generator, count: int, states: List[Optional[str]], sexes: List[Optional[str]],
    countries: Optional[List[Optional[str]]] = None,
) -> List[Dict[str, Any]]:
    """People per row; ``states`` holds each row's region (US state for US rows)."""
    countries = [c if c in _COUNTRY_NAMES else "US" for c in (countries or ["US"] * count)]
    firsts = np.zeros(count, dtype=int)
    lasts = np.zeros(count, dtype=int)
    for (country, wanted), rows in _groups([(c, (s or "").upper()[:1]) for c, s in zip(countries, sexes)]).items():
        names = _names(country)
        among = None
        if wanted in ("F", "M"):
            matching = np.flatnonzero(np.array([s == wanted for s in names["sex"]]))
            among = matching if len(matching) else None
        firsts[rows] = _pick(rng, names["first_w"], len(rows), among)
        lasts[rows] = _pick(rng, names["last_w"], len(rows))
    out = []
    taken: set = set()
    for i in range(count):
        country, names = countries[i], _names(countries[i])
        f, l = firsts[i], lasts[i]
        first, last = names["first"][f], names["last"][l]
        out.append({
            "first_name": first, "last_name": last, "full_name": f"{last}{first}" if country == "JP" else f"{first} {last}",
            "sex": names["sex"][f],
            "email": _email(rng, names["first_latin"][f], names["last_latin"][l], country, taken),
            "phone": _phone(rng, country, states[i]),
        })
    return out


# How people pick an email address, roughly as common as each is: the name in
# some shape, often with a birth year, a birthday or a few digits when the
# plain name is taken. (weight, pattern); f = first name, l = last name, n = a
# short form of a long first name, y/yy = birth year, dm = birthday, d = digits.
_EMAIL_PATTERNS = (
    (16, "{f}.{l}"), (11, "{f}{l}"), (8, "{fi}{l}"), (5, "{f}_{l}"), (4, "{f}{li}"), (3, "{l}.{f}"),
    (3, "{l}{fi}"), (2, "{f}.{li}"), (9, "{f}{y}"), (7, "{f}{yy}"), (5, "{f}{dm}"), (5, "{f}.{l}{yy}"),
    (4, "{f}{l}{yy}"), (4, "{n}{l}"), (3, "{n}{dm}"), (4, "{f}{d}"), (3, "{fi}{l}{d}"), (2, "{f}.{l}.{d}"),
)
_EMAIL_WEIGHTS = np.array([w for w, _ in _EMAIL_PATTERNS], dtype=float) / sum(w for w, _ in _EMAIL_PATTERNS)
_EMAIL_CUMULATIVE = np.cumsum(_EMAIL_WEIGHTS)
_GERMAN = str.maketrans({"ä": "ae", "ö": "oe", "ü": "ue"})
_LETTERS = str.maketrans({"ß": "ss", "æ": "ae", "ø": "o", "œ": "oe", "ł": "l", "đ": "d", "ð": "d", "þ": "th", "ı": "i"})


def _ascii_parts(name: str, country: str) -> List[str]:
    """A name as lowercase ASCII words: "José-María" -> ["jose", "maria"]."""
    text = name.lower()
    if country in ("DE", "AT", "CH"):
        text = text.translate(_GERMAN)
    text = unicodedata.normalize("NFKD", text.translate(_LETTERS))
    text = "".join(ch for ch in text if not unicodedata.combining(ch))  # é -> e, not e + a stray mark
    words = "".join(ch if ch.isascii() and ch.isalnum() else " " for ch in text).split()
    return words or ["user"]


def _email(rng: np.random.Generator, first: str, last: str, country: str, taken: set) -> str:
    """An address made from the name the way a person picks one, not yet in ``taken``.

    Each person gets a birth date (used only for the address) and tries the
    patterns in an order drawn by how common each is; when every shape of the
    name is taken, more digits are added, as people do.
    """
    fw, lw = _ascii_parts(first, country), _ascii_parts(last, country)
    r = rng.random(9)  # one draw per person: numpy is slow called many times for one value each
    # People with two given names or surnames often use just the first one.
    f = fw[0] if len(fw) > 1 and r[0] < 0.6 else "".join(fw)
    l = lw[0] if len(lw) > 1 and r[1] < 0.6 else "".join(lw)
    year, month, day = 1950 + int(r[2] * 56), 1 + int(r[3] * 12), 1 + int(r[4] * 28)
    parts = {
        "f": f, "l": l, "fi": f[:1], "li": l[:1], "n": f[:3 + int(r[5] * 2)] if len(f) >= 6 else f,
        "y": str(year), "yy": f"{year % 100:02d}", "d": str(10 + int(r[6] * 990)),
        "dm": f"{month:02d}{day:02d}" if country in ("US", "CA") else f"{day:02d}{month:02d}",
    }
    domain = _DOMAINS[int(r[7] * len(_DOMAINS))]
    first_pick = min(int(np.searchsorted(_EMAIL_CUMULATIVE, r[8], side="right")), len(_EMAIL_PATTERNS) - 1)
    address = f"{_EMAIL_PATTERNS[first_pick][1].format(**parts)}@{domain}"
    if address in taken:  # taken: try the other shapes, the common ones first
        order = rng.choice(len(_EMAIL_PATTERNS), size=len(_EMAIL_PATTERNS), replace=False, p=_EMAIL_WEIGHTS)
        for k in order:
            address = f"{_EMAIL_PATTERNS[k][1].format(**parts)}@{domain}"
            if address not in taken:
                break
        else:
            base = _EMAIL_PATTERNS[first_pick][1].format(**{**parts, "d": ""}).rstrip("._")
            while address in taken:
                address = f"{base}{int(rng.integers(10, 10000))}@{domain}"
    taken.add(address)
    return address


def _luhn_digit(digits: str) -> str:
    total = 0
    for i, ch in enumerate(reversed(digits)):
        d = int(ch)
        if i % 2 == 0:
            d *= 2
            d -= 9 if d > 9 else 0
        total += d
    return str((10 - total % 10) % 10)


def _npis(rng: np.random.Generator, count: int) -> List[Dict[str, Any]]:
    out = []
    for _ in range(count):
        body = str(int(rng.integers(1, 3))) + "".join(str(d) for d in rng.integers(0, 10, size=8))
        out.append({"number": body + _luhn_digit("80840" + body)})
    return out


def _icd10(rng: np.random.Generator, count: int) -> List[Dict[str, Any]]:
    codes = list(_ICD10)
    # The first codes in the table are the most common: weight them up.
    weights = np.array([1.0 / (1 + i / 8) for i in range(len(codes))])
    return [{"code": codes[i], "description": _ICD10[codes[i]]} for i in _pick(rng, weights, count)]


def _cards(rng: np.random.Generator, count: int) -> List[Dict[str, Any]]:
    out = []
    for i in rng.integers(0, len(_TEST_CARDS), size=count):
        number, brand = _TEST_CARDS[int(i)]
        out.append({"number": number, "brand": brand, "last4": number[-4:],
                    "expiry": f"{int(rng.integers(1, 13)):02d}/{int(rng.integers(27, 33))}"})
    return out


def _iban_check(country: str, bban: str) -> str:
    digits = "".join(str(int(ch, 36)) for ch in bban + country + "00")
    return f"{98 - int(digits) % 97:02d}"


def _ibans(rng: np.random.Generator, count: int) -> List[Dict[str, Any]]:
    out = []
    countries = sorted(_IBAN_FORMATS)
    for _ in range(count):
        country = countries[int(rng.integers(0, len(countries)))]
        if country == "GB":
            bban = _GB_BANKS[int(rng.integers(0, 5))] + "".join(str(d) for d in rng.integers(0, 10, size=14))
        elif country == "NL":
            bban = _NL_BANKS[int(rng.integers(0, 5))] + "".join(str(d) for d in rng.integers(0, 10, size=10))
        else:
            length = int(_IBAN_FORMATS[country][:-1])
            bban = "".join(str(d) for d in rng.integers(0, 10, size=length))
        out.append({"number": country + _iban_check(country, bban) + bban})
    return out


def _routing(rng: np.random.Generator, count: int) -> List[Dict[str, Any]]:
    out = []
    prefixes = [f"{n:02d}" for n in list(range(1, 13)) + list(range(21, 33))]
    for _ in range(count):
        first8 = prefixes[int(rng.integers(0, len(prefixes)))] + "".join(str(d) for d in rng.integers(0, 10, size=6))
        d = [int(c) for c in first8]
        check = (10 - (3 * (d[0] + d[3] + d[6]) + 7 * (d[1] + d[4] + d[7]) + (d[2] + d[5])) % 10) % 10
        out.append({"number": first8 + str(check)})
    return out


def _known(known: Optional[Sequence[Mapping[str, Any]]], column: Optional[str], count: int) -> List[Optional[str]]:
    if not known or not column:
        return [None] * count
    values = []
    for row in known:
        value = row.get(column) if isinstance(row, Mapping) else None
        values.append(None if value is None or (isinstance(value, float) and np.isnan(value)) else str(value))
    return values


def fill(
    columns: Mapping[str, str],
    rows: int,
    *,
    seed: Optional[int] = None,
    constraints: Optional[Mapping[str, Mapping[str, Any]]] = None,
    known: Optional[Sequence[Mapping[str, Any]]] = None,
    salt: str = "",
) -> Dict[str, List[Any]]:
    """Values for ``rows`` rows of each column in ``columns`` (column -> "group.field").

    Columns of one group describe one entity per row. ``known`` (one mapping per
    row) holds values already fixed for the row, such as a path's state: they are
    kept, and the rest of the group is made to agree with them. An ``enum`` on a
    state column limits the places to those states; ``unique`` columns get no
    repeats where the generator can avoid them. Without ``seed`` each call
    draws new values; with one, the same call gives the same values.
    """
    constraints = constraints or {}
    if seed is None:  # a new draw each run; pass a seed to repeat one
        seed = secrets.randbits(63)
    # Columns of one group are one entity per row; a second column for a field already taken (origin and
    # destination ZIP, billing and shipping address) starts a second entity of that group.
    groups: Dict[Tuple[str, int], Dict[str, str]] = {}
    for column, spec in columns.items():
        item, f = lookup(spec)
        copy = 0
        while f.name in groups.get((item.group, copy), {}):
            copy += 1
        groups.setdefault((item.group, copy), {})[f.name] = column
    out: Dict[str, List[Any]] = {}
    states_of: Dict[int, List[Optional[str]]] = {}
    countries_of: Dict[int, List[Optional[str]]] = {}
    places = {"us_address", "address"}
    for group, copy in sorted(groups, key=lambda key: (key[0] not in places, key[1], key[0])):  # addresses first: people live there
        fields = groups[(group, copy)]
        rng = np.random.default_rng(_seed_for(seed, salt, group) if copy == 0 else _seed_for(seed, salt, group, copy))
        if group == "us_address":
            state_column = fields.get("state")
            allowed = (constraints.get(state_column) or {}).get("enum") if state_column else None
            made = _addresses(rng, rows, _known(known, state_column, rows), allowed)
            states_of[copy] = [m["state"] for m in made]
        elif group == "address":
            country_column = fields.get("country") or fields.get("country_name")
            allowed = (constraints.get(country_column) or {}).get("enum") if country_column else None
            made = _world_addresses(rng, rows, [country_code(v) for v in _known(known, country_column, rows)], allowed,
                                    _known(known, fields.get("region"), rows))
            states_of[copy] = [m["region"] for m in made]
            countries_of[copy] = [m["country"] for m in made]
        elif group == "person":
            # The person lives at the address of the same copy, or the first one.
            home = copy if copy in states_of else 0
            made = _people(rng, rows, states_of.get(home, [None] * rows),
                           _known(known, fields.get("sex"), rows), countries_of.get(home))
        else:
            made = _MAKERS[group](rng, rows)
        for name, column in fields.items():
            values = [m[name] for m in made]
            fixed = _known(known, column, rows)
            values = [f if f is not None else v for f, v in zip(fixed, values)]
            if (constraints.get(column) or {}).get("unique"):
                values = _unique(values)
            out[column] = values
    return out


def _unique(values: List[Any]) -> List[Any]:
    seen: Dict[Any, int] = {}
    result = []
    for value in values:
        if value in seen:
            seen[value] += 1
            text = str(value)
            local, at, domain = text.partition("@")
            value = f"{local}{seen[text]}{at}{domain}" if at else f"{text}-{seen[text]}"
        seen.setdefault(value, 0)
        result.append(value)
    return result


# ── As a custom generator: fn(row, column) ──────────────────────────────────

def generator(spec: str, seed: Optional[int] = None, countries: Optional[Sequence[str]] = None) -> Callable[[Any, str], Any]:
    """A custom generator (``fn(row, col_name)``) for one ready-made field.

    The value depends on ``seed`` and the row's index only, so generators of the
    same group and seed agree on each row (city, state and ZIP of one place).
    Without a seed each generator draws its own, so give columns that must agree
    the same seed. ``countries`` limits ``address.*`` to those countries; a
    ``person.*`` generator follows the row's ``country`` column when it has one.
    """
    item, f = lookup(spec)
    if seed is None:  # still one draw per generator, so its rows agree with each other
        seed = secrets.randbits(63)

    allowed = tuple(c for c in (country_code(c) for c in countries or ()) if c)

    def generate(row: Any, col_name: str) -> Any:
        index = getattr(row, "name", 0)
        state = country = None
        if item.group == "person" and hasattr(row, "get"):
            country = country_code(row.get("country"))
            value = row.get("state") if country in (None, "US") else row.get("region")
            state = value if isinstance(value, str) else None
        return _one(item.group, seed, str(index), state, country, allowed)[f.name]

    generate.__name__ = f"ready_made_{item.group}_{f.name}"
    return generate


_MAKERS = {"npi": _npis, "icd10": _icd10, "payment_card": _cards, "iban": _ibans, "us_routing_number": _routing}


@lru_cache(maxsize=65536)
def _one(group: str, seed: Optional[int], index: str, state: Optional[str] = None,
         country: Optional[str] = None, allowed: Tuple[str, ...] = ()) -> Dict[str, Any]:
    rng = np.random.default_rng(_seed_for(seed, "row", group, index))
    if group == "person":
        return _people(rng, 1, [state], [None], [country])[0]
    if group == "us_address":
        return _addresses(rng, 1, [None], None)[0]
    if group == "address":
        return _world_addresses(rng, 1, [None], allowed, [None])[0]
    return _MAKERS[group](rng, 1)[0]
