# Scripts

- `download_open_datasets.ps1`: downloads the open repository/data bundles listed
  as `auto_download` or `auto_download_code_only` in `data/datasets_manifest.json`.
- `download_vietnam_official_sources.ps1`: crawls a small whitelist of official
  Vietnam medical/public-health portals from `data/trusted_medical_sources.json`.
- `download_trusted_medical_sources.ps1`: wrapper for crawling Vietnam sources,
  international secondary sources, or both; use `-DryRun` before downloading.
- `curate_trusted_medical_sources.ps1`: deduplicates crawl output, rejects obvious
  noise, preserves provenance and creates a human-review queue.
- `audit_dataset_coverage.ps1`: reports category/source imbalance, missing dates,
  unknown superseded status and pending clinical review.
- `approve_medical_documents.ps1`: conservatively approves only professional
  medical/clinical/drug documents and rejects obvious administrative or
  navigation content; records the automated review reason and scope.
- `curate_vietnam_official_sources.ps1`: compatibility wrapper for the new
  provenance-aware trusted-source curator.
- `ingest_curated_vietnam_official_sources.ps1`: uploads the curated corpus to
  the running FastAPI backend using the admin token.
- `import_approved_corpus.py`: imports only `included` + `approved` records. If
  `backend/.env` selects `RETRIEVAL_BACKEND=qdrant_hybrid`, it also rebuilds and
  synchronizes an already-imported local corpus to Qdrant, and exits non-zero
  unless Qdrant reports `ready`.

Large or credentialed datasets are not downloaded automatically. Use the
manifest to open their official pages and complete access steps.
