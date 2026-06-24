# Downloaded Datasets

The open downloader has downloaded these local datasets/repositories:

| Dataset | Local Path | Files | Approx Size |
|---|---:|---:|---:|
| PubMedQA | `data/raw/pubmedqa` | 7 | 2.48 MB |
| MedQA | `data/raw/medqa` | 34 | 0.10 MB |
| MedMCQA repository | `data/raw/medmcqa` | 14 | 0.73 MB |
| MultiMed / VietMed repository | `data/raw/multimed` | 45 | 19.51 MB |

Archives are stored in:

```text
data/raw/_archives/
```

Manual or credentialed datasets still need separate access:

- BioASQ: registration required.
- MedMCQA full data: Google Drive download may need browser confirmation.
- MIMIC-IV, MIMIC-IV-Note, MIMIC-CXR, VinDr-CXR: PhysioNet credentialed access.
- SLAKE: author-hosted manual download.

These constraints are intentional. The project should not silently download
large or controlled clinical datasets without explicit access review.
