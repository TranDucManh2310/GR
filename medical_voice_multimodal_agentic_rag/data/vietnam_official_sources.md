# Vietnam Official Medical Sources

The executable source whitelist now lives in `trusted_medical_sources.json`.
That catalog also contains WHO/NICE clinical guidance and DailyMed/FDA/EMA drug
sources as explicitly tagged international secondary evidence. Keep Vietnam
guidance at higher retrieval priority and never merge jurisdictions without
preserving provenance metadata.

This catalog is the preferred production corpus for a Vietnamese medical RAG
assistant. Benchmark datasets such as PubMedQA, MedQA, and MedMCQA are useful
for evaluation, but they should not be the primary knowledge base for Vietnamese
patient-facing answers.

## Primary Official Sources

| Source | Domain | Best Use | Notes |
|---|---|---|---|
| Bo Y te | `moh.gov.vn` | National health policy, official announcements, legal/document pages | Use only public documents and pages. |
| Cuc Quan ly Kham, chua benh | `kcb.vn` | Diagnosis/treatment guidelines, clinical management documents, ICD materials | Highest priority for clinical guideline RAG. |
| Cuc Quan ly Duoc | `dav.gov.vn` | Drug safety, drug administration announcements, official medication documents | Highest priority for medication safety RAG. |
| Cuc Phong benh / preventive health portal | `vncdc.gov.vn` | Communicable disease, prevention, outbreak guidance | Use for public-health and infectious-disease content. |
| Chuong trinh Tiem chung mo rong | `tiemchungmorong.vn` | Vaccination schedules and patient education | Use for immunization content. |
| Trung tam DI & ADR Quoc gia | `canhgiacduoc.org.vn` | Pharmacovigilance, adverse drug reaction guidance | Use for medication safety and ADR education. |
| Cong dich vu cong / drug lookup under DAV | `dichvucong.dav.gov.vn` | Drug registration lookup | Public search interfaces may not be easy to crawl; prefer exported official documents when available. |

## Bias And Coverage

The current downloaded benchmark corpus is not enough for a Vietnamese medical
assistant. It is biased toward English biomedical abstracts and medical-exam QA,
and it does not represent Vietnam-specific clinical guidance, drug regulation,
vaccination schedules, local disease burden, or Vietnamese patient language.

For production-style RAG, prioritize:

1. Vietnam Ministry of Health clinical guidelines and decisions.
2. Vietnam drug safety and pharmacovigilance documents.
3. Vietnam preventive-health and vaccination guidance.
4. Hospital-approved local protocols, only after legal/compliance review.
5. International sources only as secondary background where Vietnam guidance is
   absent or explicitly compatible.

## Download

Run from the project root:

```powershell
.\scripts\download_vietnam_official_sources.ps1
```

To include the tagged international secondary tier:

```powershell
.\scripts\download_trusted_medical_sources.ps1 -Scope All -DryRun
.\scripts\download_trusted_medical_sources.ps1 -Scope All -IncludeHtmlPages
.\scripts\curate_trusted_medical_sources.ps1
.\scripts\audit_dataset_coverage.ps1
```

Downloaded files go to:

```text
data/raw/vietnam_official/
```

After download, review the files and ingest only documents that are appropriate
for the product scope.
