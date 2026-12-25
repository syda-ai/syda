---
title: Ready-made Generators - Real Places, People and Codes | Syda Deep Dive
description: Fill address, name, email, phone, NPI, ICD-10, test card, IBAN and routing number columns from real reference data, so values are real and agree with each other.
keywords:
  - ready-made generators
  - realistic addresses
  - synthetic names and emails
  - postal codes
  - NPI
  - ICD-10
  - test card numbers
---

# Ready-made Generators

Asked for 50,000 addresses, a model tends to reuse a dozen cities and invent postcodes that don't belong to them. Asked for doctor IDs or diagnosis codes, it makes up numbers that fail their check digits. Ready-made generators fill such columns from real reference data instead, without asking the model, and fill related columns together so they agree: a row's city, region and postcode are one real place, its email is made from its name, and its phone has an area code of its state.

Name a generator for a column with `generator: "<group>.<field>"`:

```yaml
Member:
  member_id: {type: integer, primary_key: true}
  full_name: {type: text, generator: person.full_name}
  email:     {type: text, generator: person.email}
  phone:     {type: text, generator: person.phone}
  city:      {type: text, generator: us_address.city}
  state:     {type: text, generator: us_address.state}
  zip_code:  {type: text, generator: us_address.zip}
  notes:     {type: text, description: A short note about the member}  # written by the model
```

This works in dictionary, YAML and JSON schemas, in [scenarios](../scenario-engine.md), and in Studio's column editor. A name that isn't in the catalog is refused when the schema is checked, before anything is generated.

## Groups and fields

A group describes one thing per row. All columns of the same group in a table describe the same thing: `person.full_name` and `person.email` in one table are the same person on each row.

| Group | Fields | What you get |
| :--- | :--- | :--- |
| `us_address` | `street_address`, `city`, `state`, `state_name`, `zip`, `county`, `latitude`, `longitude`, `full_address` | A real US place per row, weighted by population: city, state, ZIP and county agree. |
| `address` | `country`, `country_name`, `street_address`, `city`, `region`, `postcode`, `county`, `latitude`, `longitude`, `full_address` | A real place in one of 14 countries (below), weighted by population: country, city, region and postcode agree. |
| `person` | `first_name`, `last_name`, `full_name`, `sex`, `email`, `phone` | A made-up person: names common in the row's country, an email made from the name, a phone in that country's format. |
| `npi` | `number` | A US National Provider Identifier: 10 digits with a valid check digit. |
| `icd10` | `code`, `description` | A common ICD-10-CM diagnosis; code and description agree. |
| `payment_card` | `number`, `brand`, `last4`, `expiry` | Published test card numbers only, which can't be charged; brand, last four and expiry agree. |
| `iban` | `number` | An IBAN with valid check digits (DE, GB, FR, NL, ES). |
| `us_routing_number` | `number` | Nine digits with a valid ABA checksum. |

List them in code with `syda.ready_made.catalog()`.

### Places

`us_address.*` covers every US ZIP code. `address.*` covers 14 countries: US, CA, GB, AU, NZ, DE, FR, ES, IT, NL, IN, MX, BR and JP, with up to 12,000 postcodes per country outside the US.

- **Weighted by population.** Big cities come up often and small towns now and then, as in real customer data.
- **Region** is the state, province or region as the country's postal data names it.
- **Street addresses** use the country's own form (`Gartenstraße 147`, `38 rue du Moulin`, `2-10-9` in Japan) with common street names and a made-up number, so the street itself isn't a real address.
- **`full_address`** puts the parts in the country's usual order.

Pick the countries with an allowed-values list (`enum`) on the `address.country` column. Codes and English names both work (`["DE", "FR"]` or `["Germany", "France"]`):

```yaml
Customer:
  country:  {type: text, generator: address.country, constraints: {enum: [DE, FR, IT]}}
  city:     {type: text, generator: address.city}
  postcode: {type: text, generator: address.postcode}
  name:     {type: text, generator: person.full_name}
  phone:    {type: text, generator: person.phone}
```

An `enum` on a `us_address.state` column limits US places to those states in the same way.

### People

`person.*` follows the place in the same table: a row in France gets a French name and a French phone format, and a row in Japan a Japanese name (`full_name` is family name first). Without an address group in the table, people are from the US. A `sex` value already set for the row picks a matching first name.

**Emails** are built from the name the way people pick an address for themselves: `first.last`, `flast`, `first_last`, a first name with a birth year or birthday (`regina1994`, `sebastien0301`), a short form of a long first name, or a few digits. Each person draws a pattern by how common it is; when that address is already taken in the table, they try their other patterns, as someone signing up would, and only then add more digits. So no two people in a table share an email, and only some emails have numbers. Accents become the letters people type (`José` → `jose`; in German, `Müller` → `mueller`), and Japanese names use their romanized form. The birth date behind an email is made up for the email only; it isn't linked to a date-of-birth column.

Emails always use the reserved `example.com`, `example.net` and `example.org` domains, so none can belong to a real person.

**Phones** use numbers set aside for fiction where the country has them: `555-0100` to `555-0199` with a real area code of the row's state or province in the US and Canada, Ofcom's drama range `07700 900xxx` in the UK, and ACMA's fictitious ranges in Australia. Elsewhere the number is the country code followed by `555 01xx`, which reads as made up.

## How values are chosen

- **New values each run.** Pass a seed to get the same values again.
- **Values already set are kept.** In a scenario, a value a path sets for a row (such as its state) stays, and the rest of the group is made to agree with it.
- **No repeats** for a column marked `unique` where the generator can avoid them.
- **The model doesn't write these columns.** In [scenarios](../scenario-engine.md) the model sees each row's ready-made values and writes the other columns to match (a note mentions the member's city), except where its text is reused across many rows. With `generate_for_schemas`, the ready-made columns are filled after the model writes the rest of the table.
- **Very large tables written straight to disk.** In direct mode with an `output_dir`, a table of more than 10,000 rows is streamed to disk in chunks and skips post-processing, so the model writes these columns too. Code-gen mode (the default for large tables) is not affected.

## In Studio

The column editor's **Values from** menu has **AI writes it** and every ready-made field, grouped as above. When a column's name matches one (`email`, `zip_code`, `npi`, `diagnosis_code` and so on), the editor offers **Use ready-made …** under it. A table with a `country` column is offered the any-country `address.*` fields instead of the US ones. The scenario chat also uses ready-made generators for such columns.

## In Python code

Fill columns directly, with no model call:

```python
from syda import ready_made

people = ready_made.fill(
    {"name": "person.full_name", "email": "person.email",
     "country": "address.country", "city": "address.city"},
    rows=5,
    seed=42,                                                 # leave out for a new draw
    constraints={"country": {"enum": ["DE", "FR", "US"]}},
)
# people["email"] -> ["zoe0812@example.com", "nicolea@example.net", ...]
```

Or use one as a [custom generator](custom_generators.md). Give columns that must describe the same person or place the same seed:

```python
custom_generators = {
    "Customer": {
        "full_name": ready_made.generator("person.full_name", seed=7),
        "email":     ready_made.generator("person.email", seed=7),
    }
}
```

As a custom generator, each row is made on its own, so values can repeat across rows. Use the schema form, or `fill`, when emails must not repeat. A `person.*` custom generator follows the row's `country` column when it has one.

## Data sources and updates

The reference data ships with the library in `syda/ready_made/data/`:

- **Places:** the [GeoNames](https://www.geonames.org/) postal code dataset, with populations from US Census Bureau city and town estimates (public domain) for the US and GeoNames `cities1000` elsewhere. GeoNames data is licensed [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- **Names:** US Census Bureau 1990 name frequency lists (public domain) for the US and most Canadian names, and [Faker](https://github.com/joke2k/faker) (MIT licence) for the other countries.

A scheduled workflow rebuilds the files every year from the latest sources (`python scripts/build_ready_made_data.py --download`) and proposes the update as a pull request.
