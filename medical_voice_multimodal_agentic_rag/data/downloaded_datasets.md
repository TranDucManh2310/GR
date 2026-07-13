# Downloaded Datasets

> Historical download record. The tracked repository does not contain the
> ignored `data/raw` and `data/processed` directories, so verify these counts on
> the machine that performed the download. New crawls write a row-level manifest
> to `data/raw/trusted_medical/crawl_manifest.csv`.

The open downloader has downloaded these local datasets/repositories:

| Dataset | Local Path | Files | Approx Size |
|---|---:|---:|---:|
| Vietnam official medical/public-health corpus | `data/raw/vietnam_official` | 267 HTML/PDF/DOC/JSON files | Review locally |
| PubMedQA | `data/raw/pubmedqa` | 7 | 2.48 MB |
| MedQA | `data/raw/medqa` | 34 | 0.10 MB |
| MedMCQA repository | `data/raw/medmcqa` | 14 | 0.73 MB |
| MultiMed / VietMed repository | `data/raw/multimed` | 45 | 19.51 MB |

Archives are stored in:

```text
data/raw/_archives/
```

Vietnam official source summary:

```text
data/vietnam_official_downloaded.md
```

The Vietnam corpus is the preferred production RAG corpus, but it must be
reviewed before ingestion. Keep official clinical guidelines, technical
procedures, drug-safety/pharmacovigilance documents, prevention guidance, and
vaccination materials. Exclude unrelated administrative pages, draft-law
consultation bundles, recruitment/exam notices, duplicate files, and outdated
documents unless they are deliberately tagged for historical context.

Manual or credentialed datasets still need separate access:

- BioASQ: registration required.
- MedMCQA full data: Google Drive download may need browser confirmation.
- MIMIC-IV, MIMIC-IV-Note, MIMIC-CXR, VinDr-CXR: PhysioNet credentialed access.
- SLAKE: author-hosted manual download.

These constraints are intentional. The project should not silently download
large or controlled clinical datasets without explicit access review.
