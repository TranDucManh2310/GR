# Vietnam Official Sources Downloaded

Generated: 2026-06-30T14:05:19

| Source | Domain(s) | Downloaded | Failed | Local Path | Notes |
|---|---|---:|---:|---|---|
| Bo Y te | moh.gov.vn, www.moh.gov.vn | 0 docs, 1 pages | 0 | `data/raw/vietnam_official/bo_y_te_moh` | Vietnam Ministry of Health official portal. |
| Cuc Quan ly Kham, chua benh | kcb.vn, www.kcb.vn | 35 docs, 60 pages | 4 | `data/raw/vietnam_official/cuc_kham_chua_benh_kcb` | Clinical management and diagnosis/treatment guidance. |
| Cuc Quan ly Duoc | dav.gov.vn, www.dav.gov.vn | 26 docs, 60 pages | 0 | `data/raw/vietnam_official/cuc_quan_ly_duoc_dav` | Drug administration, medication safety, official announcements. |
| Cuc Phong benh / preventive health portal | vncdc.gov.vn, www.vncdc.gov.vn | 0 docs, 0 pages | 0 | `data/raw/vietnam_official/y_te_du_phong_vncdc` | Preventive health and public-health guidance. |
| Chuong trinh Tiem chung mo rong | tiemchungmorong.vn, www.tiemchungmorong.vn | 0 docs, 3 pages | 0 | `data/raw/vietnam_official/tiem_chung_mo_rong` | Official immunization education and schedule content. |
| Trung tam DI & ADR Quoc gia | canhgiacduoc.org.vn, www.canhgiacduoc.org.vn | 11 docs, 60 pages | 5 | `data/raw/vietnam_official/canh_giac_duoc_adr` | Pharmacovigilance and adverse drug reaction guidance. |

Review downloaded files before ingestion. Some official portals expose index/news pages; ingest only stable clinical documents, guidance pages, PDFs, DOC/DOCX, and XLS/XLSX tables that match product scope.

## Curated Corpus

The downloaded raw corpus has been curated into an ingest-ready subset:

```text
data/processed/vietnam_official_curated/
```

Current curated result:

| Category | Files |
|---|---:|
| Clinical guidelines / procedures | 56 |
| Medication safety / pharmacovigilance | 115 |
| Prevention / vaccination | 3 |

Total included: 174 files.

Excluded examples include draft/legal consultation bundles, recruitment/exam
notices, duplicate files, unsupported Office formats, and pages without clear
clinical keyword matches. See:

```text
data/processed/vietnam_official_curated/curation_manifest.csv
```
