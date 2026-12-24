# Ready-made generator data

Built by `scripts/build_ready_made_data.py`. A yearly GitHub workflow
(`.github/workflows/ready-made-data.yml`) reruns it with `--download` and opens a
pull request when anything changed.

For each country in `syda.ready_made.COUNTRIES`
(US, CA, GB, AU, NZ, DE, FR, ES, IT, NL, IN, MX, BR, JP):

- `places_<cc>.csv.gz`: postcodes with city, region, district and coordinates from the
  GeoNames postal code dataset (https://download.geonames.org/export/zip/); all US ZIP
  codes, up to 12,000 postcodes elsewhere. Weights are place populations: US Census
  Bureau city and town population estimates (public domain) for the US, GeoNames
  `cities1000` (https://download.geonames.org/export/dump/) elsewhere. GeoNames data is
  licensed CC BY 4.0, credit: GeoNames (https://www.geonames.org/).
- `names_<cc>.csv.gz`: first names (with sex) and last names with weights. US names
  (and most Canadian ones) come from the US Census Bureau 1990 name frequency lists
  (public domain; the 5,000 most common surnames). Other countries' names come from
  Faker (https://github.com/joke2k/faker), MIT licence, Copyright (c) 2012 Daniele
  Faraglia.
