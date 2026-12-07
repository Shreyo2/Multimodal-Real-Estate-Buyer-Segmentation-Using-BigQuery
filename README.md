# Multimodal Real Estate Buyer Segmentation Pipeline (BigQuery ML & Vertex AI)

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
