#!/usr/bin/env python3
"""Rebuild the data files behind syda's ready-made generators.

    python scripts/build_ready_made_data.py --download      # fetch the sources, then build
    python scripts/build_ready_made_data.py --sources DIR   # build from files already in DIR

Writes small gzipped CSVs to ``syda/ready_made/data/``: ``places_<cc>.csv.gz``
and ``names_<cc>.csv.gz`` for every country in ``COUNTRIES``. The generators
read only these files. A yearly GitHub workflow (.github/workflows/
ready-made-data.yml) runs this with ``--download`` and opens a pull request
when the data changed; run it by hand to add a country.

Sources
-------
* GeoNames postal codes, one file per country (https://download.geonames.org/export/zip/),
  and GeoNames ``cities1000`` place populations (https://download.geonames.org/export/dump/),
  CC BY 4.0. Credit: GeoNames (https://www.geonames.org/).
* US Census Bureau city and town population estimates, newest year published
  (public domain), for US weights.
* US Census Bureau 1990 name frequency lists (public domain), for US names.
* Faker (https://github.com/joke2k/faker), MIT licence, Copyright (c) 2012
  Daniele Faraglia: first and last names for the other countries.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import importlib
import io
import math
import random
import re
import sys
import unicodedata
import urllib.error
import urllib.request
import zipfile
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "syda" / "ready_made" / "data"
GEONAMES = "https://download.geonames.org/export"
CENSUS = "https://www2.census.gov"
KEEP_ROWS = 12_000  # postcodes kept per country (the US keeps all)
SURNAMES_KEPT = 5000

# country -> GeoNames postal file, where the city name is, and the Faker locales for names.
COUNTRIES = {
    "US": {"postal": "US.zip", "names": "census"},
    "CA": {"postal": "CA_full.csv.zip", "names": [("census", 0.78), ("fr_CA", 0.22)]},
    "GB": {"postal": "GB_full.csv.zip", "names": [("en_GB", 1.0)], "region": "name"},
    "AU": {"postal": "AU.zip", "names": [("en_NZ", 1.0)]},
    "NZ": {"postal": "NZ.zip", "names": [("en_NZ", 1.0)]},
    "DE": {"postal": "DE.zip", "names": [("de_DE", 1.0)]},
    "FR": {"postal": "FR.zip", "names": [("fr_FR", 1.0)], "region": "name"},
    "ES": {"postal": "ES.zip", "names": [("es_ES", 1.0)], "region": "name"},
    "IT": {"postal": "IT.zip", "names": [("it_IT", 1.0)], "region": "name"},
    "NL": {"postal": "NL_full.csv.zip", "names": [("nl_NL", 1.0)], "region": "name"},
    "IN": {"postal": "IN.zip", "names": [("en_IN", 1.0)], "region": "name", "city": "admin2"},
    "MX": {"postal": "MX.zip", "names": [("es_MX", 1.0)], "region": "name", "city": "admin2"},
    "BR": {"postal": "BR.zip", "names": [("pt_BR", 1.0)], "region": "name"},
    "JP": {"postal": "JP.zip", "names": [("ja_JP", 1.0)], "region": "name", "city": "admin2"},
}
US_STATES = set(
    "AL AK AZ AR CA CO CT DE DC FL GA HI ID IL IN IA KS KY LA ME MD MA MI MN MS MO MT NE NV NH NJ NM NY "
    "NC ND OH OK OR PA RI SC SD TN TX UT VT VA WA WV WI WY".split()
)
_PLACE_SUFFIX = re.compile(
    r"\s+(city|town|village|borough|township|CDP|municipality|plantation|"
    r"(unified|consolidated|metropolitan|urban county) government.*|city and borough|\(balance\)).*$",
    re.I,
)
_JP_SUFFIX = re.compile(r"\s+(Shi|Ku|Machi|Cho|Mura|Son|Gun)$")


# ── Downloading ──────────────────────────────────────────────────────────────

def _get(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "syda-data-build"})
    with urllib.request.urlopen(request, timeout=300) as response:
        return response.read()


def census_year(folder: Path, download: bool) -> int:
    """The newest Census city estimates: published each spring for the year before."""
    if not download:
        years = [int(m.group(1)) for p in folder.glob("sub-est*.csv") if (m := re.match(r"sub-est(\d{4})", p.name))]
        if not years:
            raise SystemExit(f"no sub-est<year>.csv in {folder} (use --download)")
        return max(years)
    for year in range(date.today().year, date.today().year - 4, -1):
        url = f"{CENSUS}/programs-surveys/popest/datasets/2020-{year}/cities/totals/sub-est{year}.csv"
        try:
            (folder / f"sub-est{year}.csv").write_bytes(_get(url))
            print(f"downloaded {url}")
            return year
        except urllib.error.HTTPError:
            continue
    raise SystemExit("no Census city estimates found for the last four years")


def download(folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    files = {country["postal"]: f"{GEONAMES}/zip/{country['postal']}" for country in COUNTRIES.values()}
    files["cities1000.zip"] = f"{GEONAMES}/dump/cities1000.zip"
    for name in ("dist.female.first", "dist.male.first", "dist.all.last"):
        files[name] = f"{CENSUS}/topics/genealogy/1990surnames/{name}"
    for name, url in files.items():
        print(f"downloading {url}")
        (folder / name).write_bytes(_get(url))


# ── Places ───────────────────────────────────────────────────────────────────

def _key(text: str) -> str:
    folded = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode().lower()
    return re.sub(r"[^a-z]", "", folded.replace("saint ", "st ").replace("sainte ", "ste "))


def us_populations(path: Path, year: int) -> dict[str, int]:
    """'city|ST' key -> population, from the Census places rows (SUMLEV 162/170/172)."""
    with path.open(encoding="latin-1") as handle:
        rows = list(csv.DictReader(handle))
    fips = {row["STATE"]: _STATE_ABBR.get(row["STNAME"]) for row in rows if row["SUMLEV"] == "040"}
    populations: dict[str, int] = {}
    for row in rows:
        state = fips.get(row["STATE"])
        if row["SUMLEV"] not in ("162", "170", "172") or not state:
            continue
        key = f"{_key(_PLACE_SUFFIX.sub('', row['NAME']).strip())}|{state}"
        populations[key] = max(populations.get(key, 0), int(row[f"POPESTIMATE{year}"] or 0))
    return populations


def world_populations(path: Path) -> dict[str, list[tuple[int, float, float]]]:
    """'name|CC' key -> [(population, lat, lon)] from GeoNames cities1000, under main and other names."""
    places: dict[str, list[tuple[int, float, float]]] = defaultdict(list)
    with zipfile.ZipFile(path) as archive, archive.open("cities1000.txt") as handle:
        for line in io.TextIOWrapper(handle, encoding="utf-8"):
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 15 or parts[8] not in COUNTRIES or parts[8] == "US":
                continue
            entry = (int(parts[14] or 0), float(parts[4]), float(parts[5]))
            names = {parts[1], parts[2], *[n for n in parts[3].split(",") if len(n) > 2]}
            for key in {f"{_key(n)}|{parts[8]}" for n in names}:
                places[key].append(entry)
    return places


def _near(candidates, lat: float, lon: float, km: float = 30) -> int | None:
    """The largest population among same-named places within ``km`` of the postcode."""
    best = None
    for population, plat, plon in candidates:
        dy = (plat - lat) * 111
        dx = (plon - lon) * 111 * math.cos(math.radians(lat))
        if dx * dx + dy * dy <= km * km and (best is None or population > best):
            best = population
    return best


def build_places(folder: Path, code: str, populations: dict) -> list[dict]:
    config = COUNTRIES[code]
    with zipfile.ZipFile(folder / config["postal"]) as archive:
        member = next(n for n in archive.namelist() if n.endswith(".txt") and n != "readme.txt")
        text = archive.read(member).decode("utf-8")
    seen = set()
    places = []
    for line in text.splitlines():
        p = line.split("\t")
        if len(p) < 11 or not p[1] or not p[2] or not p[3]:  # no region: Guernsey, Clipperton, a few outliers
            continue
        if code == "US" and p[4] not in US_STATES:
            continue
        city = p[5] if config.get("city") == "admin2" and p[5] else p[2]
        if code == "JP":
            city = _JP_SUFFIX.sub("", city.strip())
        if code == "FR":
            if "cedex" in f"{p[1]} {city}".lower():  # business-only postcodes
                continue
            city = re.sub(r"\s+\d{1,2}(er|e)?$", "", city)  # "Paris 01" is Paris
        region = p[3] if config.get("region") == "name" or not re.fullmatch(r"[A-Z]{2,3}", p[4] or "") else p[4]
        if (p[1], city) in seen:
            continue
        seen.add((p[1], city))
        places.append({
            "postcode": p[1], "city": city, "region": region, "region_name": p[3],
            "county": p[5], "latitude": f"{float(p[9]):.4f}", "longitude": f"{float(p[10]):.4f}",
        })
    rng = random.Random(f"syda-{code}")
    if code != "US" and len(places) > KEEP_ROWS:
        places = rng.sample(places, KEEP_ROWS)
    # Each kept row gets its city's population, shared among the city's kept rows;
    # places with no population figure count as villages.
    city_key = (lambda p: f"{_key(p['city'])}|{p['region']}") if code == "US" else (lambda p: f"{_key(p['city'])}|{code}")
    rows_per_city = Counter(city_key(p) for p in places)
    matched = 0
    for place in places:
        if code == "US":
            population = populations.get(city_key(place))
        else:
            population = _near(populations.get(city_key(place), ()), float(place["latitude"]), float(place["longitude"]))
        matched += bool(population)
        place["weight"] = max(1, round((population or 800) / rows_per_city[city_key(place)]))
    places.sort(key=lambda p: (p["region"], p["city"], p["postcode"]))
    print(f"{code}: {len(places):,} postcodes, {matched:,} matched to a population")
    return places


# ── Names ────────────────────────────────────────────────────────────────────

def _latin(name: str) -> str:
    return unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()


def census_names(folder: Path) -> list[dict]:
    def read(name: str, limit: int | None = None) -> list[tuple[str, float]]:
        rows = []
        for line in (folder / name).read_text(encoding="latin-1").splitlines():
            parts = line.split()
            if len(parts) >= 2:
                rows.append((parts[0].title(), float(parts[1])))
        return rows[:limit] if limit else rows

    out = [{"kind": "first", "name": n, "latin": n, "sex": "F", "weight": w} for n, w in read("dist.female.first")]
    out += [{"kind": "first", "name": n, "latin": n, "sex": "M", "weight": w} for n, w in read("dist.male.first")]
    for n, w in read("dist.all.last", SURNAMES_KEPT):
        n = "Mc" + n[2:].capitalize() if n.startswith("Mc") and len(n) > 2 else n
        out.append({"kind": "last", "name": n, "latin": n, "sex": "", "weight": w})
    return out


def faker_names(locale: str) -> list[dict]:
    provider = importlib.import_module(f"faker.providers.person.{locale}").Provider
    attrs = provider.__dict__

    def weighted(values) -> list[tuple]:
        if isinstance(values, dict):
            total = sum(values.values()) or 1
            return [(k, v / total) for k, v in values.items()]
        values = list(dict.fromkeys(values))
        return [(v, 1 / len(values)) for v in values]

    out = []
    if locale == "ja_JP":  # (kanji, kana, romanized) pairs: the name in kanji, emails from the romanization
        for sex, key in (("F", "first_name_female_pairs"), ("M", "first_name_male_pairs")):
            pairs = list(attrs[key])
            out += [{"kind": "first", "name": k, "latin": r, "sex": sex, "weight": 1 / len(pairs)} for k, _, r in pairs]
        pairs = list(attrs["last_name_pairs"])
        out += [{"kind": "last", "name": k, "latin": r, "sex": "", "weight": 1 / len(pairs)} for k, _, r in pairs]
        return out
    for sex, key in (("F", "first_names_female"), ("M", "first_names_male")):
        out += [{"kind": "first", "name": n, "latin": _latin(n), "sex": sex, "weight": w} for n, w in weighted(attrs[key])]
    out += [{"kind": "last", "name": n, "latin": _latin(n), "sex": "", "weight": w} for n, w in weighted(attrs["last_names"])]
    return out


def build_names(folder: Path, code: str) -> list[dict]:
    config = COUNTRIES[code]["names"]
    if config == "census":
        return census_names(folder)
    merged: dict[tuple, dict] = {}
    for source, share in config:
        rows = census_names(folder) if source == "census" else faker_names(source)
        for kind in ("first", "last"):
            part = [r for r in rows if r["kind"] == kind]
            total = sum(r["weight"] for r in part) or 1
            for r in part:
                key = (r["kind"], r["name"], r["sex"])
                entry = merged.setdefault(key, {**r, "weight": 0.0})
                entry["weight"] += share * r["weight"] / total
    out = list(merged.values())
    for r in out:
        r["weight"] = f"{r['weight'] * 1e6:.3f}"
    return out


# ── Writing ──────────────────────────────────────────────────────────────────

def write(name: str, rows: list[dict]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    # mtime=0 keeps the file byte-for-byte the same when the data is.
    with gzip.GzipFile(OUT / name, "wb", mtime=0) as handle:
        handle.write(buffer.getvalue().encode("utf-8"))


_STATE_ABBR = {
    "Alabama": "AL", "Alaska": "AK", "Arizona": "AZ", "Arkansas": "AR", "California": "CA", "Colorado": "CO",
    "Connecticut": "CT", "Delaware": "DE", "District of Columbia": "DC", "Florida": "FL", "Georgia": "GA",
    "Hawaii": "HI", "Idaho": "ID", "Illinois": "IL", "Indiana": "IN", "Iowa": "IA", "Kansas": "KS",
    "Kentucky": "KY", "Louisiana": "LA", "Maine": "ME", "Maryland": "MD", "Massachusetts": "MA",
    "Michigan": "MI", "Minnesota": "MN", "Mississippi": "MS", "Missouri": "MO", "Montana": "MT",
    "Nebraska": "NE", "Nevada": "NV", "New Hampshire": "NH", "New Jersey": "NJ", "New Mexico": "NM",
    "New York": "NY", "North Carolina": "NC", "North Dakota": "ND", "Ohio": "OH", "Oklahoma": "OK",
    "Oregon": "OR", "Pennsylvania": "PA", "Rhode Island": "RI", "South Carolina": "SC", "South Dakota": "SD",
    "Tennessee": "TN", "Texas": "TX", "Utah": "UT", "Vermont": "VT", "Virginia": "VA", "Washington": "WA",
    "West Virginia": "WV", "Wisconsin": "WI", "Wyoming": "WY",
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sources", type=Path, default=ROOT / "build" / "ready_made_sources")
    parser.add_argument("--download", action="store_true", help="fetch the source files first")
    parser.add_argument("--countries", default=",".join(COUNTRIES), help="comma-separated country codes")
    args = parser.parse_args()
    if args.download:
        download(args.sources)
    year = census_year(args.sources, args.download)
    print(f"US populations: Census estimates for {year}")
    us = us_populations(args.sources / f"sub-est{year}.csv", year)
    world = world_populations(args.sources / "cities1000.zip")
    for code in [c.strip().upper() for c in args.countries.split(",") if c.strip()]:
        write(f"places_{code.lower()}.csv.gz", build_places(args.sources, code, us if code == "US" else world))
        write(f"names_{code.lower()}.csv.gz", build_names(args.sources, code))
    total = sum(p.stat().st_size for p in OUT.glob("*.csv.gz"))
    print(f"data: {total / 1e6:.1f} MB in {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
