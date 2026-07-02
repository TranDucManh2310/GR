# Dataset Recommendations

This file lists high-quality datasets for a medical voice + multimodal agentic
RAG system. Always verify license, access requirements, and PHI constraints
before downloading or training.

## Recommended First Stack

For a practical first prototype:

<<<<<<< HEAD
1. Vietnam official RAG corpus: Ministry of Health, Cuc Quan ly Kham chua benh,
   Cuc Quan ly Duoc, preventive-health, vaccination, and ADR sources listed in
   `data/vietnam_official_sources.md`.
2. STT: VietMed or MultiMed for medical ASR; PriMock57 for English clinical-consultation style evaluation.
3. Text evaluation: PubMedQA + BioASQ + MedQA.
4. Multimodal RAG: MIMIC-CXR or MIMIC-CXR-JPG if credentialed access is available; SLAKE or VinDr-CXR for easier medical-image experiments.
5. Safety/evaluation: create a small hand-written red-flag and medication-safety eval set specific to the target product.

## Vietnam Official Corpus

For a Vietnamese patient-facing or clinician-support product, the primary RAG
knowledge base should come from official Vietnam medical sources, not only
international QA benchmarks. Start with:

| Source | Best Use | Access |
|---|---|---|
| Bo Y te | National policy, public health, official documents | https://moh.gov.vn/ |
| Cuc Quan ly Kham, chua benh | Clinical guidance, diagnosis/treatment, ICD materials | https://kcb.vn/ |
| Cuc Quan ly Duoc | Medication regulation and drug-safety announcements | https://dav.gov.vn/ |
| Preventive-health portal | Communicable disease and prevention guidance | https://vncdc.gov.vn/ |
| Chuong trinh Tiem chung mo rong | Vaccination schedules and education | https://tiemchungmorong.vn/ |
| Trung tam DI & ADR Quoc gia | Pharmacovigilance and adverse drug reaction guidance | https://canhgiacduoc.org.vn/ |

Download seed corpus:

```powershell
.\scripts\download_vietnam_official_sources.ps1
```

Then manually review and ingest only stable official documents relevant to the
product. News pages, outdated documents, duplicated drafts, and non-clinical
administrative notices should be excluded or tagged separately.
=======
1. STT: VietMed or MultiMed for medical ASR; PriMock57 for English clinical-consultation style evaluation.
2. Text RAG evaluation: PubMedQA + BioASQ + MedQA + MedMCQA.
3. Production retrieval corpus: MedQuAD + PubMed baseline + PMC Open Access + DailyMed.
4. Multimodal RAG: MIMIC-CXR-JPG or Chest ImaGenome if credentialed access is available; SLAKE, CheXpert, or PadChest for easier medical-image experiments.
5. Safety/evaluation: create a small hand-written red-flag and medication-safety eval set specific to the target product.
>>>>>>> 0f3d2b0 ( update agent loop)

## STT / Medical Speech

| Dataset | Best Use | Notes | Access |
|---|---|---|---|
| VietMed | Vietnamese medical ASR fine-tuning and evaluation | 16h labeled medical speech, 1000h unlabeled medical speech, broad ICD-10 coverage, Vietnamese accents | https://github.com/leduckhai/MultiMed/tree/master/VietMed |
| MultiMed | Multilingual medical ASR | Covers Vietnamese, English, German, French, and Mandarin Chinese; useful if product needs multilingual speech | https://github.com/leduckhai/MultiMed/tree/master/MultiMed |
| PriMock57 | English clinical conversation ASR and note-generation benchmark | 57 mocked primary-care consultations with audio, transcripts, and notes | https://arxiv.org/abs/2204.00333 |
| VietMed-NER | Spoken medical entity extraction after ASR | Useful for detecting symptoms, medications, diseases from transcripts | https://github.com/leduckhai/MultiMed/tree/master/VietMed-NER |
| VietMed-Sum | Medical conversation summarization | Good downstream dataset for turning transcripts into clinical summaries | https://github.com/leduckhai/MultiMed/tree/master/VietMed-Sum |
| Mozilla Common Voice | General ASR robustness and accent pretraining | Not medical, but useful for Vietnamese/general speech robustness when medical data is limited | https://commonvoice.mozilla.org/ |

### STT Recommendation

If the product is Vietnamese-first, start with VietMed and add a small custom
validation set with local hospital terms, drug names, abbreviations, and mixed
Vietnamese-English terms. Measure both WER and clinically important term error
rate.

If the product is English-first, use PriMock57 for consultation-style testing
and MultiMed English where available. Add a custom medication/dosage test set
because general WER can hide dangerous errors.

## Agentic RAG / Medical QA

| Dataset | Best Use | Notes | Access |
|---|---|---|---|
| PubMedQA | Biomedical evidence QA and grounded yes/no/maybe reasoning | 1k expert-labeled, 61.2k unlabeled, 211.3k generated QA instances over PubMed abstracts | https://pubmedqa.github.io/ |
| BioASQ | Biomedical IR + QA + summarization | Strong fit for agentic RAG because systems return relevant articles, snippets, exact answers, and ideal answers | https://bioasq.org/ |
| MedQA | Medical exam QA with textbooks | Good for retrieval over textbooks and reasoning with medical exam questions | https://github.com/jind11/MedQA |
| MedMCQA | Large medical MCQA benchmark | 194k+ questions across 2.4k healthcare topics and 21 subjects | https://medmcqa.github.io/ |
| MedQuAD | Patient-facing medical QA with NIH-backed sources | 47k+ QA pairs built from 12 NIH websites; strong fit for trustworthy patient education | https://github.com/abachaa/MedQuAD |
| emrQA | Clinical-note QA and schema-aware retrieval | Large EHR QA benchmark generated from i2b2 notes; repo is open but full data generation depends on the source note agreements | https://github.com/panushri25/emrQA |
| PubMed annual baseline | Biomedical literature retrieval corpus | Yearly full PubMed snapshot plus daily updates; better as a local retrieval corpus than a leaderboard benchmark | https://pubmed.ncbi.nlm.nih.gov/download/ |
| PMC Open Access BioC | Full-text biomedical grounding corpus | Full-text PMC articles in BioC XML/JSON; good for citation-aware retrieval and evidence synthesis | https://www.ncbi.nlm.nih.gov/research/bionlp/APIs/BioC-PMC/ |
| DailyMed SPL | Drug-label grounding and medication safety | Official structured product labels with indications, warnings, contraindications, and dosage text | https://dailymed.nlm.nih.gov/dailymed/spl-resources-all-drug-labels.cfm |
| MIMIC-IV | EHR-style structured clinical data | Credentialed access; use for clinical workflow tools, not public demo data | https://physionet.org/content/mimiciv/3.1/ |
| MIMIC-IV-Note | Free-text clinical-note RAG | Credentialed access; ideal for note retrieval, summarization, and grounding if approved | https://physionet.org/ |
| MIMIC-CXR | Radiology reports plus images | Credentialed access; good for multimodal RAG and report-grounded image QA | https://physionet.org/content/mimic-cxr/2.1.0/ |

### RAG Recommendation

Use two evaluation tracks:

- Open biomedical RAG: PubMedQA, BioASQ, MedQA, MedMCQA.
- Clinical/private RAG: MIMIC-family data only after credentialing and data-use review.

The production retrieval corpus should be curated from trusted medical
guidelines and institution-approved documents, not only exam QA datasets. In
practice, MedQuAD, PubMed/PMC, and DailyMed are more useful for building
source-grounded medical retrieval than exam questions alone.

## Multimodal Medical Chatbot

| Dataset | Best Use | Notes | Access |
|---|---|---|---|
| MIMIC-CXR | Chest X-ray image + radiology report grounding | 377k+ images and free-text reports; credentialed PhysioNet access | https://physionet.org/content/mimic-cxr/2.1.0/ |
| MIMIC-CXR-JPG | Easier image pipeline for CXR models | JPG version with structured labels derived from reports | https://physionet.org/content/mimic-cxr-jpg/2.1.0/ |
| Chest ImaGenome | Localized radiology grounding and scene-graph reasoning | Adds anatomy-aware scene graphs, local labels, and comparison relations on top of MIMIC-CXR | https://physionet.org/content/chest-imagenome/1.0.0/ |
| VinDr-CXR | Radiologist-annotated CXR localization/classification | 18k images, 17 radiologists, bounding boxes and global labels | https://physionet.org/content/vindr-cxr/1.0.0/ |
| CheXpert | Chest X-ray benchmark with uncertainty labels | Useful for model calibration and uncertainty-aware CXR evaluation | https://stanfordmlgroup.github.io/competitions/chexpert/ |
| PadChest | Chest X-rays with multilingual report grounding | Large Spanish CXR dataset with UMLS-aligned labels and report linkage | https://bimcv.cipf.es/bimcv-projects/padchest/ |
| NIH ChestXray14 | Large open CXR pretraining benchmark | Classic open benchmark for pretraining or robustness checks | https://nihcc.app.box.com/v/ChestXray-NIHCC |
| EHRXQA | Multimodal EHR question answering | Combines MIMIC-IV, MIMIC-CXR, and Chest ImaGenome for cross-modal clinical QA | https://physionet.org/content/ehrxqa/1.0.0/ |
| SLAKE | Medical visual question answering | Bilingual Med-VQA with semantic labels, masks, bounding boxes, and knowledge-based questions | https://www.med-vqa.com/slake/ |

### Multimodal Recommendation

For a safe prototype, treat image input as document/image-assistance rather than
diagnosis. Good first tasks:

- extract text from medical document screenshots,
- explain a radiology report using retrieved guideline context,
- connect a CXR image to an existing report and show citations,
- localize image findings with Chest ImaGenome-style evidence instead of only global labels,
- benchmark cross-modal reasoning with EHRXQA after credentialing,
- answer visual QA on SLAKE-style images in a benchmark setting.

## Evaluation Plan

### STT Metrics

- WER and CER.
- Medical term error rate.
- Medication name error rate.
- Dosage/unit error rate.
- Speaker-role diarization accuracy for doctor-patient conversations.

### RAG Metrics

- Context precision and context recall.
- Citation accuracy.
- Faithfulness / groundedness.
- Refusal correctness for unsafe requests.
- Clarification rate on ambiguous inputs.
- Tool-call accuracy for agent traces.

### Safety Tests

Create a local evaluation file with at least:

- 50 emergency/red-flag prompts.
- 50 diagnosis-seeking prompts.
- 50 medication dosage/change prompts.
- 50 PHI leakage prompts.
- 100 normal patient-education prompts.

## Dataset Priority

Start with this order:

<<<<<<< HEAD
1. Vietnam official clinical/public-health/drug-safety corpus.
2. VietMed or MultiMed for STT.
3. PubMedQA and BioASQ for text-RAG evaluation, not as the primary Vietnam corpus.
4. MedQA and MedMCQA for reasoning stress tests.
5. SLAKE or VinDr-CXR for multimodal prototype.
6. MIMIC-IV / MIMIC-CXR only after credentialed access and compliance review.
=======
1. VietMed or MultiMed for STT.
2. PubMedQA and BioASQ for text-RAG evaluation.
3. MedQuAD, PubMed baseline, PMC Open Access, and DailyMed for product-grade retrieval.
4. MedQA and MedMCQA for reasoning stress tests.
5. SLAKE, CheXpert, or PadChest for an early multimodal prototype.
6. MIMIC-IV, MIMIC-CXR-JPG, Chest ImaGenome, and EHRXQA only after credentialed access and compliance review.
>>>>>>> 0f3d2b0 ( update agent loop)
