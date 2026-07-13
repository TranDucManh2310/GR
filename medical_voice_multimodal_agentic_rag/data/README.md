# Data Directory

This directory stores dataset metadata and local downloads for the medical voice
and multimodal agentic RAG project.

Tracked files:

- `datasets_manifest.json`: source catalog, access mode, and intended use.
- `vietnam_official_sources.md`: official Vietnam medical/public-health source
  catalog for production-style Vietnamese RAG.
- `downloaded_datasets.md`: local mirror status and which catalog entries still
  require manual or credentialed access.
- `trusted_medical_sources.json`: machine-readable whitelist, provenance tier,
  jurisdiction, topic coverage, seeds, and crawl rules for trusted sources.

Ignored local files:

- `raw/`: downloaded archives and extracted datasets.
- `processed/`: normalized documents, QA rows, speech manifests.
- `indexes/`: vector indexes and parent stores.

Run the PowerShell downloader from the project root:

```powershell
.\scripts\download_open_datasets.ps1
```

For Vietnam-first official sources:

```powershell
.\scripts\download_vietnam_official_sources.ps1
```

Preview or crawl the complete trusted-source catalog:

```powershell
.\scripts\download_trusted_medical_sources.ps1 -Scope All -DryRun
.\scripts\download_trusted_medical_sources.ps1 -Scope All -IncludeHtmlPages
```

Curate the downloaded Vietnam corpus before ingestion:

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\curate_vietnam_official_sources.ps1
```

For data produced by the trusted-source crawler, curate and audit with:

```powershell
.\scripts\curate_trusted_medical_sources.ps1
.\scripts\audit_dataset_coverage.ps1
```

Ingest the curated corpus after the backend is running:

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\ingest_curated_vietnam_official_sources.ps1 -AdminToken <ADMIN_TOKEN>
```

Some datasets are intentionally not auto-downloaded because they are very large
or require credentialed access. The manifest now mixes benchmark datasets with
authoritative retrieval corpora such as PubMed, PMC, and DailyMed so the
project can support both evaluation and source-grounded product retrieval.
