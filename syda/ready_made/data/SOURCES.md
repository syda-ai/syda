# Ready-made generator data

Built by `scripts/build_ready_made_data.py`; rerun it with `--download` to update.

- `us_places.csv.gz`: US ZIP codes with city, state, county and coordinates from the
  GeoNames postal code dataset (https://download.geonames.org/export/zip/), licensed
  CC BY 4.0, credit: GeoNames (https://www.geonames.org/). Weights from US Census
  Bureau city and town population estimates (public domain).
- `us_first_names.csv.gz`, `us_last_names.csv.gz`: US Census Bureau 1990 name
  frequency lists (public domain); the 5,000 most common surnames.
