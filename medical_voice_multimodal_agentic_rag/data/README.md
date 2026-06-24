# Data Directory

This directory stores dataset metadata and local downloads for the medical voice
and multimodal agentic RAG project.

Tracked files:

- `datasets_manifest.json`: source catalog, access mode, and intended use.

Ignored local files:

- `raw/`: downloaded archives and extracted datasets.
- `processed/`: normalized documents, QA rows, speech manifests.
- `indexes/`: vector indexes and parent stores.

Run the PowerShell downloader from the project root:

```powershell
.\scripts\download_open_datasets.ps1
```

Some datasets are intentionally not auto-downloaded because they are very large
or require credentialed access.
