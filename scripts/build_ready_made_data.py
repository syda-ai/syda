#!/usr/bin/env python3
"""Rebuild the data files behind syda's ready-made generators.

    python scripts/build_ready_made_data.py --download      # fetch the sources, then build
    python scripts/build_ready_made_data.py --sources DIR   # build from files already in DIR

Writes small gzipped CSVs to ``syda/ready_made/data/``. Run it when a newer
source comes out (the Census city estimates are published every year) and
commit the result; the generators read only the files in the package.

Sources
-------
* ``US.zip`` — GeoNames postal codes for the United States
  (https://download.geonames.org/export/zip/), CC BY 4.0: ZIP, city, state,
  county, latitude and longitude. Credit: GeoNames (https://www.geonames.org/).
* ``sub-est<year>.csv`` — US Census Bureau city and town population estimates
  (public domain), used so each city is picked in proportion to its population.
* ``dist.female.first``, ``dist.male.first``, ``dist.all.last`` — US Census
  Bureau 1990 name frequency lists (public domain).

Other countries: GeoNames publishes the same postal file for about 100
countries (``<CC>.zip``); a country's places would be built the same way into
``places_<cc>.csv.gz`` (weights from GeoNames city populations). Only the US is
bundled today.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import io
import re
import sys
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "syda" / "ready_made" / "data"
CENSUS_YEAR = 2024
SOURCES = {
    "US.zip": "https://download.geonames.org/export/zip/US.zip",
    f"sub-est{CENSUS_YEAR}.csv": (
        f"https://www2.census.gov/programs-surveys/popest/datasets/2020-{CENSUS_YEAR}/cities/totals/sub-est{CENSUS_YEAR}.csv"
    ),
    "dist.female.first": "https://www2.census.gov/topics/genealogy/1990surnames/dist.female.first",
    "dist.male.first": "https://www2.census.gov/topics/genealogy/1990surnames/dist.male.first",
    "dist.all.last": "https://www2.census.gov/topics/genealogy/1990surnames/dist.all.last",
}
SURNAMES_KEPT = 5000
# The 50 states and DC; territories and military "states" (AA, AE, AP) are left out.
STATES = set(
    "AL AK AZ AR CA CO CT DE DC FL GA HI ID IL IN IA KS KY LA ME MD MA MI MN MS MO MT NE NV NH NJ NM NY "
    "NC ND OH OK OR PA RI SC SD TN TX UT VT VA WA WV WI WY".split()
)
_PLACE_SUFFIX = re.compile(
    r"\s+(city|town|village|borough|township|CDP|municipality|plantation|"
    r"(unified|consolidated|metropolitan|urban county) government.*|city and borough|\(balance\)).*$",
    re.I,
)


def download(folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for name, url in SOURCES.items():
        print(f"downloading {url}")
        request = urllib.request.Request(url, headers={"User-Agent": "syda-data-build"})
        with urllib.request.urlopen(request, timeout=300) as response:
            (folder / name).write_bytes(response.read())


def _key(city: str, state: str) -> tuple[str, str]:
    return re.sub(r"[^a-z]", "", city.lower().replace("saint ", "st ")), state


def city_populations(path: Path) -> dict[tuple[str, str], int]:
    """(city, state) -> population, from the Census places rows (SUMLEV 162/170/172)."""
    abbreviations = {}
    populations: dict[tuple[str, str], int] = {}
    with path.open(encoding="latin-1") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        if row["SUMLEV"] == "040":
            abbreviations[row["STNAME"]] = row["STATE"]
    names = {fips: name for name, fips in abbreviations.items()}
    fips_to_abbr = {fips: _STATE_ABBR[name] for fips, name in names.items() if name in _STATE_ABBR}
    for row in rows:
        if row["SUMLEV"] not in ("162", "170", "172"):
            continue
        state = fips_to_abbr.get(row["STATE"])
        if not state:
            continue
        city = _PLACE_SUFFIX.sub("", row["NAME"]).strip()
        population = int(row[f"POPESTIMATE{CENSUS_YEAR}"] or 0)
        key = _key(city, state)
        populations[key] = max(populations.get(key, 0), population)
    return populations


def build_places(folder: Path) -> list[dict]:
    with zipfile.ZipFile(folder / "US.zip") as archive:
        text = archive.read("US.txt").decode("utf-8")
    places = []
    for line in text.splitlines():
        parts = line.split("\t")
        if len(parts) < 11 or parts[4] not in STATES or not parts[2]:
            continue
        places.append({
            "zip": parts[1], "city": parts[2], "state": parts[4], "state_name": parts[3],
            "county": parts[5], "latitude": parts[9], "longitude": parts[10],
        })
    populations = city_populations(folder / f"sub-est{CENSUS_YEAR}.csv")
    zips_per_city = Counter(_key(p["city"], p["state"]) for p in places)
    matched = 0
    for place in places:
        key = _key(place["city"], place["state"])
        population = populations.get(key)
        if population:
            matched += 1
        # A ZIP's share of its city's people; unmatched (unincorporated) places count as small towns.
        place["weight"] = max(1, round((population or 1500) / zips_per_city[key]))
    print(f"places: {len(places):,} ZIPs, {matched:,} matched to a Census population")
    return places


def build_names(folder: Path) -> tuple[list[dict], list[dict]]:
    def read(name: str, limit: int | None = None) -> list[tuple[str, float]]:
        rows = []
        for line in (folder / name).read_text(encoding="latin-1").splitlines():
            parts = line.split()
            if len(parts) >= 2:
                rows.append((parts[0].title(), float(parts[1])))
        return rows[:limit] if limit else rows

    first = [{"name": n, "sex": "F", "weight": f} for n, f in read("dist.female.first")]
    first += [{"name": n, "sex": "M", "weight": f} for n, f in read("dist.male.first")]
    last = [{"name": _surname(n), "weight": f} for n, f in read("dist.all.last", SURNAMES_KEPT)]
    print(f"names: {len(first):,} first names, {len(last):,} surnames")
    return first, last


def _surname(name: str) -> str:
    # The lists are upper case: put back the usual capitals of Mc/Mac/O' names.
    if name.startswith("Mc") and len(name) > 2:
        return "Mc" + name[2:].capitalize()
    return name


def write(name: str, rows: list[dict]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    # mtime=0 keeps the file byte-for-byte the same when the data is.
    with gzip.GzipFile(OUT / name, "wb", mtime=0) as handle:
        handle.write(buffer.getvalue().encode("utf-8"))
    print(f"wrote {OUT / name} ({(OUT / name).stat().st_size:,} bytes)")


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
    args = parser.parse_args()
    if args.download:
        download(args.sources)
    missing = [name for name in SOURCES if not (args.sources / name).exists()]
    if missing:
        print(f"missing in {args.sources}: {', '.join(missing)} (use --download)", file=sys.stderr)
        return 1
    write("us_places.csv.gz", build_places(args.sources))
    first, last = build_names(args.sources)
    write("us_first_names.csv.gz", first)
    write("us_last_names.csv.gz", last)
    return 0


if __name__ == "__main__":
    sys.exit(main())
