# Syda - AI-Powered Synthetic Data Generation

[![PyPI version](https://badge.fury.io/py/syda.svg?v=1)](https://badge.fury.io/py/syda)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Documentation](https://img.shields.io/badge/docs-docs.syda.ai-brightgreen.svg)](https://docs.syda.ai/python/)
[![GitHub stars](https://img.shields.io/github/stars/syda-ai/syda.svg)](https://github.com/syda-ai/syda/stargazers)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.17345575.svg)](https://doi.org/10.5281/zenodo.17345575)


> **Generate realistic synthetic data with AI, with foreign keys that always point at real rows**

<p align="center">
  <a href="https://github.com/syda-ai/syda/blob/main/.github/media/syda-studio-demo.mp4"><img src="https://raw.githubusercontent.com/syda-ai/syda/main/.github/media/syda-studio-demo.gif" width="816" alt="Syda Studio: connect a database, start from its tables, describe the data, generate linked rows, test the write in the chat and export into the database"></a>
  <br>
  <a href="https://github.com/syda-ai/syda/blob/main/.github/media/syda-studio-demo.mp4">Watch the 65-second Syda Studio demo</a>
</p>

Syda generates realistic synthetic data with large language models: related
tables (CSV or JSON) and documents (PDF or HTML) filled from those tables. You
describe the tables as Python dicts, YAML or JSON files, SQLAlchemy models or an
existing database. Syda works out the order to generate them in, keeps every
foreign key pointing at a real parent row, and checks that after each run. Use
it for test data, demos, research and analytics, in healthcare, banking or
anywhere else, without copying real customer or patient records.

## Documentation

**For detailed documentation, examples, and API reference, visit: [https://docs.syda.ai/python/](https://docs.syda.ai/python/)**

## What's new in 1.0

- **Scenarios**: `ScenarioEngine` generates whole business processes across tables, with weighted paths, exact row counts, ordered dates and checks every row must pass. [Scenarios guide](https://docs.syda.ai/python/guides/scenarios/)
- **Ready-made values**: fill addresses, people, NPIs, ICD-10 codes, IBANs and test card numbers from bundled reference data instead of asking the model. [Ready-made values guide](https://docs.syda.ai/python/guides/ready-made-values/)
- **MCP server**: `pip install "syda[mcp]"` adds `syda-mcp`, so Claude Desktop, Cursor, Windsurf and other MCP clients can design schemas and have Syda generate the data. [MCP server reference](https://docs.syda.ai/python/reference/mcp-server/)
- **Syda Studio**: a self-hosted web app, in the `platform/` folder of this repository, where you describe a dataset in a chat, review and edit the scenario, generate it and download the tables. Start it with Docker Compose: `cd platform`, `cp .env.example .env`, set `POSTGRES_PASSWORD` in `.env`, then `docker compose up -d --build` and open `http://localhost:3000`. See `platform/README.md` for details.

## Quick Start

```bash
pip install syda
```

Syda needs Python 3.10 or newer. Put the API key for your model provider in a `.env` file (the examples below load it with `load_dotenv()`):
```bash
# .env
ANTHROPIC_API_KEY=your_anthropic_api_key_here
# OR
OPENAI_API_KEY=your_openai_api_key_here
# OR
GEMINI_API_KEY=your_gemini_api_key_here
# OR
GROK_API_KEY=your_grok_api_key_here
```

```python
"""
Syda Quick Start Example
Generates two related tables; every products.category_id points at a real categories.id
"""

from syda import SyntheticDataGenerator, ModelConfig
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

print("🚀 Starting Syda Quick Start...")

# Configure AI model
generator = SyntheticDataGenerator(
    model_config=ModelConfig(
        provider="anthropic", 
        model_name="claude-haiku-4-5-20251001"
    )
)

# Define schemas with rich descriptions for better AI understanding
schemas = {
    # Categories schema with table and column descriptions
    'categories': {
        '__table_description__': 'Product categories for organizing items in the e-commerce catalog',
        'id': {
            'type': 'number', 
            'description': 'Unique identifier for the category', 
            'primary_key': True
        },
        'name': {
            'type': 'text', 
            'description': 'Category name (Electronics, Home Decor, Sports, etc.)'
        },
        'description': {
            'type': 'text', 
            'description': 'Detailed description of what products belong in this category'
        }
    },

    # Products schema with table and column descriptions and foreign keys
    'products': {
        '__table_description__': 'Individual products available for purchase with pricing and category assignment',
        '__foreign_keys__': {
            'category_id': ['categories', 'id']  # products.category_id references categories.id
        },
        'id': {
            'type': 'number', 
            'description': 'Unique product identifier', 
            'primary_key': True
        },
        'name': {
            'type': 'text', 
            'description': 'Product name and title'
        },
        'category_id': {
            'type': 'foreign_key', 
            'description': 'Reference to the category this product belongs to'
        },
        'price': {
            'type': 'number', 
            'description': 'Product price in USD'
        }
    }
}

# Generate the data; tables are made in foreign-key order and checked afterwards
print("📊 Generating categories and products...")
results = generator.generate_for_schemas(
    schemas=schemas,
    sample_sizes={"categories": 5, "products": 20},
    output_dir="data"
)

print("✅ Done: every product's category_id points at a real category")
print("📂 Check the 'data' folder for categories.csv and products.csv")
```

`results` maps each table name to a pandas DataFrame. The `data/` folder gets `categories.csv`, `products.csv` and an HTML run report (`run_report_<timestamp>.html`).


## Why Developers Love Syda

| Feature | Benefit | Example |
|---------|---------|---------|
| **Multi-AI Provider** | No vendor lock-in | Anthropic Claude, OpenAI, Azure OpenAI, Google Gemini, xAI Grok, and any OpenAI-compatible API (such as Ollama) |
| **No Orphaned Records** | Foreign keys always point at real parent rows, checked after every run | `product.category_id` → `category.id` |
| **SQLAlchemy Native** | Use existing models directly | `Customer`, `Contact` classes → CSV data |
| **Multiple Schema Formats** | Flexible input options | SQLAlchemy, YAML, JSON, Dict |
| **Document Generation** | PDF or HTML documents filled from your tables | Product catalogs, receipts, contracts |
| **Custom Generators** | Your own Python for business rules | Totals, lookups in other tables, line items |
| **Large Tables** | Chunked model calls, or model-written Python that fills simple columns locally | `syda generate --schema patients.yaml --rows 5000` |
| **Ready-made Values** | Real places, people and codes without asking the model | `generator: us_address.city` |
| **Database Integration** | Read an existing database's tables, generate, write back | `DatabaseSchemaLoader("postgresql://...")` → generate → write back |
| **CLI** | No Python code needed | `syda generate --schema patients.yaml --rows 1000 --large-dataset` |
| **Cost Tracking** | Know what you're spending | Model calls, tokens and estimated cost per table and column in the HTML run report |


## Retail Example

### 1. Define your schemas

<details>
<summary><strong>Click to view schema files</strong> (category_schema.yml & product_schema.yml)</summary>

**category_schema.yml:**
```yaml
__description__: Retail product categories

id:
  type: integer
  description: Unique category ID
  constraints:
    primary_key: true
    not_null: true
    min: 1
    max: 1000

name:
  type: string
  description: Category name
  constraints:
    not_null: true
    length: 50
    unique: true

parent_id:
  type: integer
  description: Parent category ID for hierarchical categories, if it is a parent category, this field should be 0
  constraints:
    min: 0
    max: 1000

description:
  type: text
  description: Detailed category description
  constraints:
    length: 500

active:
  type: boolean
  description: Whether the category is active
  constraints:
    not_null: true
```

**product_schema.yml:**
```yaml
__description__: Retail products
__foreign_keys__:
  category_id: [Category, id]

id:
  type: integer
  description: Unique product ID
  constraints:
    primary_key: true
    not_null: true
    min: 1
    max: 10000

name:
  type: string
  description: Product name
  constraints:
    not_null: true
    length: 100
    unique: true

category_id:
  type: integer
  description: Category ID for the product
  constraints:
    not_null: true
    min: 1
    max: 1000

sku:
  type: string
  description: Stock Keeping Unit - unique product code
  constraints:
    not_null: true
    pattern: '^P[A-Z]{2}-\d{5}$'
    length: 10
    unique: true

price:
  type: float
  description: Product price in USD
  constraints:
    not_null: true
    min: 0.99
    max: 9999.99
    decimals: 2

stock_quantity:
  type: integer
  description: Current stock level
  constraints:
    not_null: true
    min: 0
    max: 10000

is_featured:
  type: boolean
  description: Whether the product is featured
  constraints:
    not_null: true
```

</details>

A few rules these files rely on:

- **Table names** come from the keys of the `schemas` dict you pass in step 2 (on the CLI, from the file names). `[Category, id]` points at the table you call `Category`.
- **Foreign keys** can be written as `[Category, id]`, `"Category.id"` or `{table: Category, column: id}`, under `__foreign_keys__` or as `references:` on the column.
- **Constraints** (`min`, `max`, `decimals`, `pattern`, `format`, `length`, `unique`, `enum`...) can go in a `constraints:` block, as here, or next to `type`, as in the catalog schema in step 3.
- **Unique columns**: when the model repeats a value in a `unique` column, Syda keeps the first copy and adds a number to the repeats (`Laptops`, `Laptops_7`). This holds across the whole table, also when it is made in several batches. Primary keys that are numbers are numbered 1, 2, 3...



### 2. Generate structured data

<details>
<summary><strong>🐍 Click to view Python code</strong></summary>

```python
from syda import SyntheticDataGenerator, ModelConfig
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# Configure your AI model
config = ModelConfig(
    provider="anthropic",
    model_name="claude-haiku-4-5-20251001"
)

# Create generator
generator = SyntheticDataGenerator(model_config=config)

# Table name -> schema file. The names are the ones the foreign keys use.
schemas = {
    "Category": "category_schema.yml",
    "Product": "product_schema.yml"
}

# Categories are generated first, then products that point at them
results = generator.generate_for_schemas(
    schemas=schemas,
    sample_sizes={"Category": 5, "Product": 20},
    output_dir="output",
    prompts = {
        "Category": "Generate retail product categories with hierarchical structure.",
        "Product": "Generate retail products with names, SKUs, prices, and descriptions. Ensure a good variety of prices and categories."
    }
)

print("✅ Generated categories and products with valid category_id values")
```

</details>

**Output** (file names are the table names in lower case):
```bash
output/
├── category.csv                    # 5 product categories with hierarchical structure
├── product.csv                     # 20 products, all with valid category_id references
└── run_report_<timestamp>.html     # model calls, tokens and estimated cost
```

### 3. Want to generate documents too? Add document templates!

To generate **documents** along with your tables, add a template schema and a Jinja HTML template. Each row of the template table becomes one document; its columns fill the template's `{{ ... }}` placeholders.

<details>
<summary><strong>Click to view document schema</strong> (product_catalog_schema.yml)</summary>

**product_catalog_schema.yml (Document Template):**
```yaml
__template__: true
__description__: Product catalog page template
__depends_on__: [Product, Category]
__foreign_keys__:
  product_name: [Product, name]
  category_name: [Category, name]
  product_price: [Product, price]
  product_sku: [Product, sku]
__template_source__: templates/product_catalog.html
__input_file_type__: html
__output_file_type__: pdf

# Product information (linked to Product table)
product_name:
  type: string
  length: 100
  description: Name of the featured product

category_name:
  type: string
  length: 50
  description: Category this product belongs to

product_sku:
  type: string
  length: 10
  description: Product SKU code

product_price:
  type: float
  decimals: 2
  description: Product price in USD

# Marketing content (AI-generated)
product_description:
  type: text
  length: 500
  description: Detailed marketing description of the product

key_features:
  type: text
  length: 300
  description: Bullet points of key product features

marketing_tagline:
  type: string
  length: 100
  description: Catchy marketing tagline for the product

availability_status:
  type: string
  enum: ["In Stock", "Limited Stock", "Out of Stock", "Pre-Order"]
  description: Current availability status
```

The three columns with foreign keys to `Product` take their values from one product row, so a page's name, SKU and price belong together. `category_name` is a separate foreign key to `Category`, so it is any category; step 4 ties it to the product. A relative `__template_source__` is read from the schema file's folder when the template is there, otherwise from the current folder.

</details>

<details>
<summary><strong>🎨 Click to view HTML template</strong> (templates/product_catalog.html)</summary>

**Create the Jinja HTML template** (`templates/product_catalog.html`):
```html
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <title>{{ product_name }} - Product Catalog</title>
    <style>
        body {
            font-family: 'Arial', sans-serif;
            max-width: 800px;
            margin: 0 auto;
            padding: 40px;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: #333;
        }
        .catalog-page {
            background: white;
            padding: 40px;
            border-radius: 15px;
            box-shadow: 0 10px 30px rgba(0,0,0,0.2);
        }
        .product-header {
            text-align: center;
            margin-bottom: 30px;
            border-bottom: 3px solid #667eea;
            padding-bottom: 20px;
        }
        .product-name {
            font-size: 36px;
            font-weight: bold;
            color: #2c3e50;
            margin-bottom: 10px;
        }
        .category-sku {
            font-size: 16px;
            color: #7f8c8d;
            margin-bottom: 15px;
        }
        .price {
            font-size: 32px;
            color: #e74c3c;
            font-weight: bold;
        }
        .tagline {
            font-style: italic;
            font-size: 18px;
            color: #34495e;
            text-align: center;
            margin: 20px 0;
            padding: 15px;
            background: #ecf0f1;
            border-radius: 8px;
        }
        .description {
            font-size: 16px;
            line-height: 1.6;
            margin: 25px 0;
            text-align: justify;
        }
        .features {
            background: #f8f9fa;
            padding: 20px;
            border-radius: 8px;
            margin: 25px 0;
        }
        .features h3 {
            color: #2c3e50;
            margin-top: 0;
        }
        .availability {
            text-align: center;
            font-size: 18px;
            font-weight: bold;
            padding: 15px;
            border-radius: 8px;
            margin-top: 30px;
        }
        .in-stock { background: #d4edda; color: #155724; }
        .limited-stock { background: #fff3cd; color: #856404; }
        .out-of-stock { background: #f8d7da; color: #721c24; }
        .pre-order { background: #d1ecf1; color: #0c5460; }
    </style>
</head>
<body>
    <div class="catalog-page">
        <div class="product-header">
            <div class="product-name">{{ product_name }}</div>
            <div class="category-sku">{{ category_name }} Category | SKU: {{ product_sku }}</div>
            <div class="price">${{ "%.2f"|format(product_price) }}</div>
        </div>
        
        <div class="tagline">"{{ marketing_tagline }}"</div>
        
        <div class="description">
            {{ product_description }}
        </div>
        
        <div class="features">
            <h3>KEY FEATURES:</h3>
            {{ key_features }}
        </div>
        
        <div class="availability {{ availability_status.lower().replace(' ', '-') }}">
            Availability: {{ availability_status }}
        </div>
    </div>
</body>
</html>
```

</details>

<details>
<summary><strong>🐍 Click to view updated Python code</strong> (with document generation)</summary>

```python
# Same setup as before...
from syda import SyntheticDataGenerator, ModelConfig
from dotenv import load_dotenv

load_dotenv()
config = ModelConfig(provider="anthropic", model_name="claude-haiku-4-5-20251001")
generator = SyntheticDataGenerator(model_config=config)

schemas = {
    "Category": "category_schema.yml",
    "Product": "product_schema.yml",
    # 🆕 Add the document template schema
    "ProductCatalog": "product_catalog_schema.yml"
}

# Generate both tables AND documents (documents need output_dir)
results = generator.generate_for_schemas(
    schemas=schemas,
    sample_sizes={
      "Category": 5,
      "Product": 20,
      "ProductCatalog": 10 # 🆕 Add this line
    },
    output_dir="output",
    prompts = {
        "Category": "Generate retail product categories with hierarchical structure.",
        "Product": "Generate retail products with names, SKUs, prices, and descriptions. Ensure a good variety of prices and categories.",
        "ProductCatalog": "Generate compelling product catalog pages with marketing descriptions, key features, and sales copy."  # 🆕 Add this line
    }
)

print("✅ Generated tables + product catalog PDFs!")
```

</details>

**Output:**
```bash
output/
├── category.csv             # 5 product categories with hierarchical structure
├── product.csv              # 20 products, all with valid category_id references
├── run_report_<timestamp>.html
└── ProductCatalog/          # one PDF per catalog row (the rows are not saved as CSV)
    ├── document_1.pdf       # name, SKU and price come from one row of product.csv
    ├── document_2.pdf
    ├── ...
    └── document_10.pdf
```



## See It In Action

### **Retail Data + Product Catalog PDFs**

Example output; the model writes different values on every run.

**Categories Table:**
```csv
id,name,parent_id,description,active
1,Electronics,0,Electronic devices and accessories,true
2,Smartphones,1,Mobile phones and accessories,true
3,Laptops,1,Portable computers and accessories,true
4,Clothing,0,Apparel and fashion items,true
5,Men's Clothing,4,Men's apparel and accessories,true
```

**Products Table (with matching category_id):**
```csv
id,name,category_id,sku,price,stock_quantity,is_featured
1,iPhone 15 Pro,2,PSM-12345,999.99,50,true
2,MacBook Air M3,3,PLA-67890,1299.99,25,true
3,Samsung Galaxy S24,2,PSA-11111,899.99,75,false
4,Dell XPS 13,3,PDE-22222,1099.99,30,false
5,Men's Cotton T-Shirt,5,PMC-33333,24.99,200,false
```

**Text of a generated catalog PDF (with the step 4 generators):**
```
iPhone 15 Pro
Smartphones Category | SKU: PSM-12345
$999.99

"Innovation that fits in your pocket"

Experience the future of mobile technology with the iPhone 15 Pro.
Featuring the powerful A17 Pro chip, this device delivers unprecedented
performance for both work and play. The titanium design combines
durability with elegance, while the advanced camera system captures
professional-quality photos and videos.

KEY FEATURES:
• A17 Pro chip with 6-core GPU • Pro camera system with 3x optical zoom
• Titanium design with Action Button • USB-C connectivity

Availability: In Stock
```

> 🎯 The product name, SKU and price on each page come from one row of `product.csv`; the tagline, description and features are written by the model.


### 4. Need custom business logic? Add custom generators!

A custom generator is a Python function that fills one column, row by row, after the model and the foreign keys have filled the rest. Here two generators make each catalog page agree with its product: the category becomes the product's own category, and the availability follows its stock.

<details>
<summary><strong>🔧 Click to view custom generators example</strong></summary>

```python
# A generator is called as fn(row, col_name), or fn(row, col_name, parent_dfs)
# when it takes three arguments. parent_dfs maps each table made so far to a
# complete DataFrame, also when output_dir is set.
def category_of_product(row, col_name, parent_dfs=None):
    """The category of the product this page is about."""
    products = parent_dfs["Product"]
    categories = parent_dfs["Category"]
    product = products[products["sku"] == row["product_sku"]].iloc[0]
    return categories.loc[categories["id"] == product["category_id"], "name"].iloc[0]

def availability_from_stock(row, col_name, parent_dfs=None):
    """In Stock, Limited Stock or Out of Stock, from the product's stock level."""
    products = parent_dfs["Product"]
    stock = products.loc[products["sku"] == row["product_sku"], "stock_quantity"].iloc[0]
    if stock == 0:
        return "Out of Stock"
    return "Limited Stock" if stock < 10 else "In Stock"

# Table name -> {column: generator}
custom_generators = {
    "ProductCatalog": {
        "category_name": category_of_product,
        "availability_status": availability_from_stock,
    }
}

# Same schemas, sample sizes and prompts as in step 3
results = generator.generate_for_schemas(
    schemas=schemas,
    sample_sizes={"Category": 5, "Product": 20, "ProductCatalog": 10},
    output_dir="output",
    custom_generators=custom_generators,  # 🆕 Add this line
    prompts={
        "Category": "Generate retail product categories with hierarchical structure.",
        "Product": "Generate retail products with names, SKUs, prices, and descriptions.",
        "ProductCatalog": "Generate compelling product catalog pages with marketing copy."
    }
)

print("✅ Generated catalog pages that match their products!")
```

</details>

> 🎯 **Custom generators let you:**
> - **Calculate fields** from other columns of the row (taxes, totals, discounts)
> - **Look up related data** in other tables via `parent_dfs`
> - **Apply business rules** (pricing logic, inventory rules)
> - **Return lists or dicts** for a template to loop over, such as receipt line items ([retail example](https://github.com/syda-ai/syda/tree/main/examples/structured_and_unstructured/retail_yml))
>
> A generator only fills columns that are in the table's schema. More in the [custom generators guide](https://docs.syda.ai/python/guides/custom-generators/).

### 5. Ready-made generators: real places, people and codes

Asked for 50,000 addresses, a model tends to reuse a dozen cities and invent ZIP codes that don't belong to them. Name a ready-made generator for a column and Syda fills it from real reference data instead, without asking the model. Shown here as a `schemas` dict written in YAML (table name, then its columns):

```yaml
Member:
  member_id: {type: integer, primary_key: true}
  full_name: {type: text, generator: person.full_name}
  email:     {type: text, generator: person.email, unique: true}
  phone:     {type: text, generator: person.phone}
  city:      {type: text, generator: us_address.city}
  state:     {type: text, generator: us_address.state}
  zip_code:  {type: text, generator: us_address.zip}
```

Columns of one group describe one thing per row: city, state, ZIP and county are one real US place (picked in proportion to population), the email is made from the name the way people pick one (first.last, initials, a birth year or birthday, a few digits; no two alike), and the phone has an area code of that state (with a fictional `555-01XX` number; emails use reserved `example.*` domains). Also available: `npi.number` (valid check digit), `icd10.code` / `icd10.description`, `payment_card.*` (published test numbers only), `iban.number` and `us_routing_number.number`. `syda.ready_made.catalog()` lists them all, and `syda.ready_made.generator("us_address.city", seed=7)` gives one as a custom generator (give columns that must agree the same seed). Each run draws new values. In scenarios the model still writes the other columns and sees each row's ready-made values, except where its text is reused across many rows. An `enum` on a state column limits the places to those states.

For places outside the US use `address.*` (country, city, region, postcode, county, street_address, full_address, latitude, longitude): a real place in one of 14 countries (US, CA, GB, AU, NZ, DE, FR, ES, IT, NL, IN, MX, BR, JP), and `person.*` columns in the same table then get names and phone formats from each row's country. An `enum` on the `address.country` column picks the countries (`["DE", "FR"]` or `["Germany", "France"]`):

```yaml
Customer:
  country:  {type: text, generator: address.country, constraints: {enum: [DE, FR, IT]}}
  city:     {type: text, generator: address.city}
  postcode: {type: text, generator: address.postcode}
  name:     {type: text, generator: person.full_name}
```

Data: postal codes from [GeoNames](https://www.geonames.org/) (CC BY 4.0), US Census Bureau population estimates and name lists (public domain), and names for other countries from [Faker](https://github.com/joke2k/faker) (MIT). A scheduled workflow reruns `python scripts/build_ready_made_data.py --download` every year and opens a pull request when the data changed. More in the [ready-made values guide](https://docs.syda.ai/python/guides/ready-made-values/).

## Works with Your Existing SQLAlchemy Models

Already using **SQLAlchemy**? Syda works directly with your existing models - no schema conversion needed!

<details>
<summary><strong>Click to view SQLAlchemy example</strong></summary>

```python
from sqlalchemy import Column, Integer, String, Float, ForeignKey, Boolean
from sqlalchemy.orm import declarative_base, relationship
from syda import SyntheticDataGenerator, ModelConfig
from dotenv import load_dotenv

load_dotenv()

Base = declarative_base()

# Your existing SQLAlchemy models
class Customer(Base):
    __tablename__ = 'customers'
    
    id = Column(Integer, primary_key=True)
    name = Column(String(100), nullable=False, comment='Customer organization name')
    industry = Column(String(50), comment='Industry sector')
    annual_revenue = Column(Float, comment='Annual revenue in USD')
    status = Column(String(20), comment='Active, Inactive, or Prospect')
    
    # relationship() is fine to keep; the ForeignKey column is what Syda reads
    contacts = relationship("Contact", back_populates="customer")

class Contact(Base):
    __tablename__ = 'contacts'
    
    id = Column(Integer, primary_key=True)
    customer_id = Column(Integer, ForeignKey('customers.id'), nullable=False)
    first_name = Column(String(50), nullable=False)
    last_name = Column(String(50), nullable=False)
    email = Column(String(100), nullable=False, unique=True)
    position = Column(String(100), comment='Job title')
    is_primary = Column(Boolean, comment='Primary contact for customer')
    
    customer = relationship("Customer", back_populates="contacts")

# Generate data directly from your models
config = ModelConfig(provider="anthropic", model_name="claude-haiku-4-5-20251001")
generator = SyntheticDataGenerator(model_config=config)

# Results, sample_sizes and prompts are keyed by __tablename__
results = generator.generate_for_sqlalchemy_models(
    sqlalchemy_models=[Customer, Contact],
    sample_sizes={"customers": 10, "contacts": 25},
    output_dir="crm_data"
)

print("✅ Generated CRM data; every contact points at a real customer")
```

</details>

**Output:**
```bash
crm_data/
├── customers.csv     # 10 companies
├── contacts.csv      # 25 contacts, all with valid customer_id references
└── run_report_<timestamp>.html
```

> 🎯 **No schema to write**: a column's `comment` becomes its description for the model, the class docstring becomes the table description, `ForeignKey` columns become foreign keys, and `nullable=False`, `unique=True` and `String(n)` lengths become constraints. `generate_for_sqlalchemy_models()` takes the same options as `generate_for_schemas()`, including `prompts`, `custom_generators`, `output_format`, `batch_size`, `cache_dir`, `max_workers` and `generation_mode`. More in the [SQLAlchemy example](https://docs.syda.ai/python/examples/from-sqlalchemy/).


## Generate Data From an Existing Database

Already have a database? `DatabaseSchemaLoader` connects to it and reads every table's schema (columns, types, primary keys, foreign keys, sizes, comments). You generate data from those schemas and can write it back, with no schema files to write by hand.

It reads the database through SQLAlchemy, so pass a SQLAlchemy connection string. Drivers for SQLite, PostgreSQL (`psycopg2-binary`) and MySQL (`pymysql`) come with Syda; for another database, install its SQLAlchemy driver.

### Option A — in-memory (no intermediate files)

```python
from syda import SyntheticDataGenerator, DatabaseSchemaLoader, ModelConfig
from dotenv import load_dotenv

load_dotenv()

loader    = DatabaseSchemaLoader("sqlite:///mydb.db")
schemas   = loader.load_schemas()          # infer schemas as dicts

generator = SyntheticDataGenerator(model_config=ModelConfig(
    provider="anthropic", model_name="claude-haiku-4-5-20251001"
))

results = generator.generate_for_schemas(
    schemas=schemas,
    sample_sizes={"patient": 10, "claim": 20},
    output_dir="output"
)

loader.write_to_database(results)          # write generated rows back
```

### Option B — file-based (inspect or version-control schemas first)

```python
loader = DatabaseSchemaLoader("postgresql+psycopg2://user:pass@localhost/mydb")

# Save one YAML file per table — edit them before generating if needed
schema_files = loader.save_schemas("schemas/", format="yaml")

results = generator.generate_for_schemas(schemas=schema_files, output_dir="output")

loader.write_to_database(results)
```

**Output:**
```bash
output/
├── patient.csv      # generated rows
├── provider.csv     # tables left out of sample_sizes get default_sample_size (10) rows
├── claim.csv        # all foreign keys reference valid parent rows
└── run_report_<timestamp>.html

schemas/             # (Option B only) editable YAML schema files
├── patient.yaml
├── provider.yaml
└── claim.yaml
```

> 🎯 **FK-safe writes**: `write_to_database()` inserts parent tables before their children, in one transaction. By default it appends rows; `if_exists="replace"` deletes the tables' rows first (tables and constraints are kept) and `if_exists="fail"` stops if a table already exists. More in the [databases guide](https://docs.syda.ai/python/guides/databases/).


## Use the CLI — No Python Code Required

Generate synthetic data directly from the terminal without writing a single line of Python.

```bash
pip install syda
export ANTHROPIC_API_KEY=your_key   # or OPENAI_API_KEY / GEMINI_API_KEY / GROK_API_KEY / AZURE_OPENAI_API_KEY
```

`syda generate` and `syda db generate` also read a `.env` file in the folder you run them from. Without `--provider`, the CLI uses the first provider whose key is set, in the order above. Each schema file is one table, named after the file (`patients.yaml` → `patients`).

### Validate schemas

```bash
syda validate --schema schemas/
#   [OK] appointment (schemas/appointment.yaml)
#   [OK] patient (schemas/patient.yaml)
#   [OK] provider (schemas/provider.yaml)
#
# All 3 schema(s) valid.
```

### Generate from a schema file

```bash
# Single table → CSV
syda generate --schema patients.yaml --rows 50 --output patients.csv

# Single table → JSON
syda generate --schema patients.yaml --rows 50 --output patients.json

# Multi-table directory → FK-safe CSV output
syda generate --schema schemas/ --rows 100 --output-dir ./data

# Chunked direct mode (3 model calls of 50 rows each)
syda generate --schema patients.yaml --rows 150 --batch-size 50 --output-dir ./data

# Code-gen mode (chosen automatically above 500 rows)
syda generate --schema schemas/ --rows 2000 --output-dir ./data

# Force code-gen for any row count
syda generate --schema schemas/ --rows 50 --large-dataset --output-dir ./data
```

### Database workflows

```bash
# Infer schemas from a live database
syda db infer --db-url sqlite:///mydb.db --output-dir schemas/

# Generate data from a database schema
syda db generate --db-url sqlite:///mydb.db --rows 50 --output-dir ./data

# Generate and write directly back into the database
syda db generate --db-url postgresql://user:pass@localhost/mydb \
  --rows 100 --write-back --if-exists replace
```

### CI / pipeline usage

```yaml
- name: Validate schemas
  run: syda validate --schema schemas/

- name: Generate test fixtures
  run: syda generate --schema schemas/ --rows 20 --output-dir tests/fixtures
  env:
    ANTHROPIC_API_KEY: ${{ secrets.ANTHROPIC_API_KEY }}
```

> 📖 Full CLI reference: [docs.syda.ai/python/reference/cli](https://docs.syda.ai/python/reference/cli/)


## Generate Large Datasets

Syda has two ways to make big tables: direct mode splits the work into many model calls, and code-gen mode has the model write Python that fills the simple columns locally.

### Direct mode — chunked LLM calls

Split generation into `batch_size`-row chunks with automatic retry on transient errors (rate limits, timeouts, server errors):

```python
generator = SyntheticDataGenerator(
    model_config=ModelConfig(
        provider="anthropic",
        model_name="claude-haiku-4-5-20251001",
        generation_mode="auto",  # direct up to 500 rows, codegen above (codegen_threshold)
        batch_size=50,           # rows per LLM call
        max_retries=3,
    )
)
results = generator.generate_for_schemas(schemas=schemas, sample_sizes={"products": 300}, output_dir="output")
# [syda] Generating chunk 1/6 (rows 1–50 of 300)...
# [syda] Generating chunk 2/6 (rows 51–100 of 300)...
# ...
```

Without `batch_size`, Syda picks one from the row count: one call for up to 50 rows, then 50, 100 or 200 rows per call as tables grow. With `output_dir` set, a direct-mode table of more than 10,000 rows is written to disk chunk by chunk instead of being kept in memory.

### Code-gen mode — LLM writes Python, runs locally

For tables of more than 500 rows (change it with `codegen_threshold`), or for every table with `generation_mode="codegen"`, the model first makes **one analysis call** per table that writes a Python function for each simple column (IDs, dates, enums, emails). Those functions fill every row locally, with no more model calls. Free-text columns (descriptions, notes) are still written by the model, in batches of up to 50 values per call.

```python
# 10,000 orders: one analysis call, then model calls only for the free-text columns
generator = SyntheticDataGenerator(
    model_config=ModelConfig(provider="grok", model_name="grok-4.3", max_tokens=16384)
)
generator.generate_for_schemas(schemas=schemas, sample_sizes={"orders": 10_000}, output_dir="output")
```

The generated functions are saved under `output_dir/.syda_cache/` (or `cache_dir`). A re-run with the same schema and prompt reuses them and skips the analysis call.

### force_llm column flag

Need specific columns to always use LLM generation in code-gen mode? Mark them `force_llm: true` in the schema:

```yaml
tagline:
  type: text
  description: Short marketing tagline (one punchy sentence)
  force_llm: true   # always LLM-generated, never replaced by a Python function
```

### Cost tracking

Every run keeps a report in `generator.last_report`, and with `output_dir` it is also saved as `run_report_<timestamp>.html`, with model calls, tokens and estimated cost per table and per column. `generator.last_report.print_summary()` prints the per-table numbers and totals in the terminal.

On the command line, the same options are `--batch-size`, `--rows` above 500 for code-gen, and `--large-dataset` to force code-gen (see the CLI section above and the [CLI reference](https://docs.syda.ai/python/reference/cli/)).

> 📖 Full guide: [docs.syda.ai/python/guides/large-datasets](https://docs.syda.ai/python/guides/large-datasets/)

---

## Use Any OpenAI-Compatible Model

Run Syda against **any server with an OpenAI-compatible chat completions API**, such as a local model in Ollama, LM Studio or vLLM, or a hosted service, using the `openai_compatible` provider. `base_url` is required:

```bash
# Install and start Ollama
brew install ollama && brew services start ollama
ollama pull llama3
```

```python
from syda import SyntheticDataGenerator, ModelConfig

generator = SyntheticDataGenerator(
    model_config=ModelConfig(
        provider="openai_compatible",
        model_name="llama3",           # any model your server supports
        temperature=0.7,
        max_tokens=2048,
        extra_kwargs={
            "base_url": "http://localhost:11434/v1",  # Ollama
            "api_key": "ollama",                       # any string for Ollama
        }
    )
)
```

Syda asks for rows as structured output (tool calls), so pick a model that supports tool calling. On the CLI: `syda generate --provider openai_compatible --base-url http://localhost:11434/v1 --model llama3 ...`. More on providers, keys and gateways in the [models guide](https://docs.syda.ai/python/guides/models/).

## Contributing

We would **love your contributions**! Syda is an open-source project that thrives on community involvement.

### Ways to Contribute

- **Report bugs** - Help us identify and fix issues
- **Suggest features** - Share your ideas for new capabilities  
- **Improve docs** - Help make our documentation even better
- **Submit code** - Fix bugs, add features, optimize performance
- **Add examples** - Show how Syda works in your domain
- **⭐ Star the repo** - Help others discover Syda

### How to Get Started

1. **Check our [Contributing Guide](https://github.com/syda-ai/syda/blob/main/CONTRIBUTING.md)** for detailed instructions
2. **Browse [open issues](https://github.com/syda-ai/syda/issues)** to find something to work on
3. **Join the conversation** in [GitHub Issues](https://github.com/syda-ai/syda/issues)
4. **Fork the repo** and submit your first pull request!

### Good First Issues

Looking for ways to contribute? Check out issues labeled:
- `good first issue` - Perfect for newcomers
- `help wanted` - We'd especially appreciate help here
- `documentation` - Help improve our docs

**Every contribution matters - from fixing typos to adding major features!** 🙏


**⭐ Star this repo** if Syda helps your workflow • **📖 [Read the docs](https://docs.syda.ai/python/)** for detailed guides • **🐛 [Report issues](https://github.com/syda-ai/syda/issues)** to help us improve


## Citation

If you use **SYDA** in your research, publications, or products, please cite it as follows:

**APA:**
> Lingamgunta, R. K. K. (2026). Syda - AI-Powered Synthetic Data Generation (v1.0.0). Zenodo. https://doi.org/10.5281/zenodo.17345575

**IEEE:**
> [1] R. K. K. Lingamgunta, “Syda - AI-Powered Synthetic Data Generation”, v1.0.0. Zenodo, 2026. doi: 10.5281/zenodo.17345575.

**BibTeX:**
```bibtex
@software{Lingamgunta_Syda_-_AI-Powered_2026,
author = {Lingamgunta, Rama Krishna Kumar},
doi = {10.5281/zenodo.17345575},
license = {MIT},
title = {{Syda - AI-Powered Synthetic Data Generation}},
url = {https://github.com/syda-ai/syda},
version = {1.0.0},
year = {2026}
}
```
