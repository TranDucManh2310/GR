# Scripts

- `download_open_datasets.ps1`: downloads the open repository/data bundles listed
  as `auto_download` or `auto_download_code_only` in `data/datasets_manifest.json`.
- `download_vietnam_official_sources.ps1`: crawls a small whitelist of official
  Vietnam medical/public-health portals and downloads linked documents for a
  Vietnam-first RAG corpus.
- `curate_vietnam_official_sources.ps1`: copies clinically relevant official
  Vietnam files into an ingest-ready curated corpus and writes a curation
  manifest.
- `ingest_curated_vietnam_official_sources.ps1`: uploads the curated corpus to
  the running FastAPI backend using the admin token.

Large or credentialed datasets are not downloaded automatically. Use the
manifest to open their official pages and complete access steps.
