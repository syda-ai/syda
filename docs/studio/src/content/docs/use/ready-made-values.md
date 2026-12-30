---
title: Ready-made values
description: Fill addresses, names, emails, phones and codes from real reference data in Syda Studio, so they stay realistic and agree with each other.
---

Some columns are hard for an AI to fill well in big runs. Asked for 50,000 addresses, it repeats a dozen cities; asked for ZIP codes, it invents ones that don't belong to the city. **Ready-made values** fill such columns from bundled reference data instead, and fill related columns together so they agree.

## Use one

On the scenario editor's **Schema** tab, open a column's **Values from** menu and pick a ready-made value instead of **AI writes it**. The menu groups them: for example, **City** under **US address**.

When a column's name looks like one a ready-made value fits (`zip_code`, `email`, `npi`), a **Use ready-made …** link appears under the menu. Studio also warns in the side panel when a run of 1,000 or more instances would leave such a column to the AI, and a run's evaluation report lists columns that ended up with **Few different values**.

You can ask in the chat too: "use real US addresses for members".

## What's available

| Group | Fields | What you get |
| :--- | :--- | :--- |
| **US address** | Street, City, State (2 letters), State name, ZIP code, County, Latitude, Longitude, Full address | A real US place per row, weighted by population. City, state, ZIP and county agree. |
| **Address (any country)** | Country (2 letters), Country name, Street, City, Region / state, Postcode, District / county, Latitude, Longitude, Full address | A real place in one of 14 countries: US, CA, GB, AU, NZ, DE, FR, ES, IT, NL, IN, MX, BR and JP. Limit the country column to a list of allowed values to choose which. |
| **Person** | First name, Last name, Full name, Sex (F/M), Email, Phone | Names common in the row's country (the US unless an any-country address says otherwise). Emails are made from the name the way people pick one, never repeat, and use a reserved example domain. Phones use the country's format. |
| **NPI** | Number | A US National Provider Identifier: 10 digits with a valid check digit. |
| **ICD-10-CM diagnosis** | Code, Description | A common diagnosis; code and description agree. |
| **Payment card (test)** | Number, Brand, Last four, Expiry (MM/YY) | Published test card numbers only, which can't be charged. Brand, last four and expiry agree. |
| **IBAN** | Number | An IBAN with valid check digits, for DE, GB, FR, NL or ES. |
| **US bank routing number** | Number | Nine digits with a valid ABA checksum. |

## Columns that agree

Columns of the same group in one table describe the same thing in each row. If a table has city, state and ZIP columns all set to **US address**, every row gets one real place. If it also has an email set to **Person**, the email is made from that row's name.

## Where the data comes from

Places come from GeoNames postal codes and places (CC BY 4.0). Populations and US name lists come from the US Census Bureau (public domain), and other name lists from Faker (MIT).

Ready-made values are part of the Syda Python library too. To use them in code, see the [Syda for Python docs](https://docs.syda.ai/python/).
