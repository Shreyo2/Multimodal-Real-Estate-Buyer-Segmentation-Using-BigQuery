# Multimodal Real Estate Buyer Segmentation Pipeline (BigQuery & Vertex AI)

An end-to-end data analytics and generative AI pipeline that combines structured property listings with unstructured listing photos to segment properties and generate actionable buyer personas.

---

## Project Overview

Traditional real estate segmentation relies solely on tabular attributes (price, square footage, location), missing visual cues that heavily influence buyer decisions. This project integrates **Google BigQuery**, **Vertex AI**, **Gemini**, and **Google Colab** to:
1. Profile and engineer features from raw property listing data.
2. Extract structured visual attributes directly from property photos using multimodal AI.
3. Group properties into distinct market segments using unsupervised clustering.
4. Translate cluster statistics and sample visuals into plain-English buyer profiles.

---

## Architecture & Workflow

```text
Raw Property Listings + Cloud Image References
                    │
                    ▼
   [1. BigQuery SQL: Data Prep & Feature Engineering]
   • Exploratory profiling via ML.DESCRIBE_DATA
   • Active-listing filtering & property_age calculation
                    │
                    ▼
   [2. BigQuery ML + Gemini: Multimodal Enrichment]
   • Remote Gemini model invoked via AI.GENERATE_TABLE
   • Extracts window counts, water proximity & visual descriptions
                    │
                    ▼
   [3. Vertex AI: Unsupervised Segmentation]
   • 3-Cluster K-Means model trained & registered in Vertex AI
                    │
                    ▼
   [4. Google Colab + Gemini: Generative Synthesis]
   • Joins cluster statistics with sample listing images
   • Generates natural-language buyer personas
```
## Key Analysis & Findings

### 1. Dataset & Enrichment Observations
* **Baseline Completeness & Scale:** `ML.DESCRIBE_DATA` across the initial 80 listings reported `0` nulls and `0` zeros across numeric and categorical fields:
  * **Price:** `$145,000` – `$1,500,000` (Mean: `$626,562.50`, Median: `$560,000`)
  * **Area (`sq_ft`):** `800` – `6,000` sq ft (Mean: `2,543.25` sq ft, Median: `2,250` sq ft)
  * **Lot Size (`acre_lot`):** `0.1` – `5.0` acres (Mean: `~1.07` acres)
  * **Build Year (`year_built`):** `1960` – `2024` (Mean: `~1994`)
* **Active Inventory Filter:** Out of 80 listings, 61 had `sale_status = 'For Sale'` (the remaining 19 were `'Sold'`), narrowing the modeling table to active market supply.
* **Rich Visual Context:** Enriching `image_ref` turned unstructured listing photos into queryable SQL columns—capturing architectural style, interior/exterior layout, natural light cues (`number_windows`), and water proximity (`near_water`) alongside structured tabular metrics.

### 2. Model Evaluation & Centroid Analysis
* **Clustering Metrics (`ML.EVALUATE`):**
  * **Davies-Bouldin Index:** `0.916353`
  * **Mean Squared Distance:** `2.127304`
  * These metrics indicate solid cluster separation and compactness across three broad price-and-age tiers.
* **Centroid Separation (`ML.CENTROIDS`):** Inspecting `price` and `property_age` across centroids shows a clear inverse relationship between property age and average price:

| Centroid (`cluster`) | Avg. `price` (Centroid) | Avg. `property_age` (Centroid) |
| :--- | :--- | :--- |
| **1** | ~$1,156,471 | ~8.47 years |
| **2** | ~$647,727 | ~26.05 years |
| **3** | ~$250,455 | ~54.91 years |

### 3. Segment Interpretations
Using aggregated cluster statistics from `ML.PREDICT` (`avg_price`, `avg_sq_ft`, `avg_year_built`, `avg_number_of_rooms`, `avg_number_of_baths`, `avg_acre_lot`, `avg_property_age`, `avg_number_windows`, and `cluster_size`), Gemini generated three commercial real estate buyer personas:

* **Cluster 1 — Modern Luxury Estates / Premier New Construction**
  * **Profile:** High-priced, newer builds (~`$1.17M` average in segment summary, ~`4,653` sq ft, ~`2018` build year, ~`9` rooms, ~`5` baths, ~`2.75`-acre lots, and ~`14+` windows).
  * **Target Audience:** Affluent buyers, executives, or large households prioritizing space, privacy, and modern finishes.
* **Cluster 2 — Upscale Suburban Family Residences / Modern Traditional Homes**
  * **Profile:** Mid-to-upper-tier established homes (~`$660k` average in segment summary, ~`2,616` sq ft, ~`2000` build year, ~`5.5` rooms, ~`3` baths, and ~`1`-acre lots).
  * **Target Audience:** Growing families and professionals seeking balanced indoor/outdoor living.
* **Cluster 3 — Affordable Starter Homes / Value-Focused Properties**
  * **Profile:** Older, compact, lower-priced listings (~`$250.5k` average, ~`1,155` sq ft, early-`1970s` build era, ~`2.5` rooms, ~`1.4` baths, and ~`0.25`-acre lots).
  * **Target Audience:** First-time homebuyers, budget-conscious households, or investors seeking rental or renovation value.

---

## Tech Stack & Tools
* **Data & ML Platform:** Google BigQuery, BigQuery ML (`ML.DESCRIBE_DATA`, `AI.GENERATE_TABLE`, `KMEANS`, `ML.EVALUATE`, `ML.CENTROIDS`, `ML.PREDICT`), Google Cloud Storage (`ObjectRef`), Vertex AI & Vertex AI Model Registry
* **Models & SDKs:** Gemini (`gemini-2.5-flash`), `google-genai` Python SDK, `%%bigquery` IPython magic, `pandas`, `seaborn`, `matplotlib`

---

## Prerequisites & Setup
1. **Google Cloud Project:** Enable the **BigQuery API**, **BigQuery Connection API**, **Cloud Storage API**, and **Vertex AI API**.
2. **Cloud Storage Assets:** Upload `housing-data.csv` and the corresponding property image files to a GCS bucket (`BUCKET_NAME`).
3. **IAM & Connections:**
   * Create a BigQuery Cloud resource connection (`us.ai_connection`).
   * Grant the connection's service account **Storage Object Viewer** (`roles/storage.objectViewer`) and **Vertex AI User** (`roles/aiplatform.user`).
4. **Configuration:** Update `PROJECT_ID` and `BUCKET_NAME` in the notebook environment variables before running the cells sequentially.

---

## Notes & Limitations
* **Sample Size:** The pipeline operates on a demonstration dataset of 80 listings (61 active for-sale properties), so cluster boundaries and persona figures reflect this specific snapshot rather than a full production real estate market.
* **Scope:** While the notebook's introductory overview mentions comparing the SQL workflow against a Data Science Agent-generated Python clustering model and vector search, the executed workflow focuses on SQL-native profiling (`ML.DESCRIBE_DATA`), `ObjectRef` creation, `AI.GENERATE_TABLE` multimodal enrichment, BQML K-means training/evaluation/prediction, visualization, and Gemini-assisted cluster profiling.
