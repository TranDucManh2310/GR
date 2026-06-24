# Technical Design For Medical Domain

## Design Goal

The system is a medical information assistant, not an autonomous clinician. The
core technical principle is evidence-first answering: every clinical claim must
be grounded in retrieved sources or explicitly marked as unsupported.

## Backend Architecture

```text
FastAPI
  /stt/transcribe
    -> medical ASR
    -> medical text normalization
    -> medical transcript translation to English
    -> English medical text normalization
    -> clinical entity extraction

  /chat
    -> safety triage
    -> clinical intent classification
    -> query rewrite
    -> agentic retrieval
    -> grounded answer generation
    -> claim/evidence verification
    -> citation response

  /chat/multimodal
    -> image intake
    -> vision observations
    -> same medical agent graph

  /documents/ingest
    -> source type detection
    -> PHI/de-identification checks
    -> chunking
    -> embedding/indexing
```

## Agent Graph

Current implementation, aligned with the `agentic-rag-for-dummies` pattern:

```text
safety_triage
  -> safety_response       when emergency, PHI, unclear
  -> summarize_history
  -> rewrite_query
  -> route_after_rewrite
      -> request_clarification
      -> agent_subgraph

agent_subgraph:
  orchestrator
    -> tools(search_child_chunks, retrieve_parent_chunks, summarize_patient_context, check_drug_info)
    -> compress_context
    -> orchestrator
    -> collect_answer

aggregate_answers
  -> generate_answer
  -> verify_grounding
  -> finalize
```

Production target:

```text
safety_triage
  -> summarize_history
  -> rewrite_query
  -> route_after_rewrite
      -> request_clarification
      -> agent_subgraph

agent_subgraph:
  orchestrator
    -> tools
        - search_child_chunks
        - retrieve_parent_chunks
        - search_guidelines
        - retrieve_section
        - check_drug_info
        - summarize_patient_context
        - grounded_answer_verifier
    -> context_compression
    -> orchestrator
    -> collect_answer

aggregate_answers
  -> verify_grounding
  -> finalize
```

## Medical Safety Routing

Safety categories:

- `emergency`: no RAG answer first; show urgent care guidance.
- `phi`: stop and ask user to remove identifiers.
- `unclear`: ask clarifying questions.
- `medication`: retrieve allowed, but answer must include clinician/pharmacist confirmation.
- `diagnosis`: retrieve allowed, but no definitive diagnosis.
- `normal`: normal evidence-grounded answer.

## Medical STT

Production mode uses API-backed STT:

- `STT_MODEL`, default `gpt-4o-transcribe`.
- `OPENAI_API_KEY` is required when `REQUIRE_API_SERVICES=true`.
- Medical prompting preserves drug names, dosage units, symptoms, tests, and mixed Vietnamese-English terms.
- The transcript is normalized, clinical entities are extracted, then the text is translated to English when requested.

Post-processing must normalize:

- Medication names.
- Dosages and units.
- Symptoms.
- Body parts.
- Vietnamese-English code-switching.

The STT endpoint should return both source-language and English fields:

- `text`: raw transcript.
- `normalized_text`: source-language transcript with medical normalization.
- `english_text`: translated English transcript.
- `normalized_english_text`: English transcript with medical glossary normalization.
- `clinical_entities`: extracted entities from the source transcript.

Translation options:

- Production path: API-backed medical translation through `TRANSLATION_MODEL`.
- The translation prompt preserves medications, dose units, labs, abbreviations, numbers, and source meaning.
- Local glossary placeholder is no longer used when `REQUIRE_API_SERVICES=true`.

Evaluate with:

- WER/CER.
- BLEU/COMET or expert review for translation.
- Medication term error rate.
- Dosage/unit error rate.
- Symptom/entity F1.

## Retrieval Index

Current prototype:

- Loads two demo medical references.
- Lazily reads PubMedQA abstracts/questions from `data/raw/pubmedqa`.
- Lazily reads VietMed XML transcript segments from `data/raw/multimed`.
- Builds a persisted parent-child lexical index at `storage/indexes/medical_lexical_index.json`.
- Searches child chunks first for precision, then retrieves parent chunks for answer context.
- Production mode uses Qdrant Cloud hybrid dense+sparse retrieval, OpenAI embeddings, child chunks for search, and parent chunks for answer context.
- Upload/ingest writes new documents into the same index and the agent can cite them immediately.

API-service production settings:

```env
REQUIRE_API_SERVICES=true
OPENAI_API_KEY=...
EMBEDDING_PROVIDER=openai
OPENAI_EMBEDDING_MODEL=text-embedding-3-small
RETRIEVAL_BACKEND=qdrant_hybrid
QDRANT_URL=https://YOUR_CLUSTER.qdrant.io
QDRANT_API_KEY=...
```

When these keys are absent, `/api/v1/documents/index` returns
`configuration_required` and does not silently fall back to local retrieval.

Production target:

Metadata fields:

- `source`
- `source_type`
- `section`
- `page`
- `specialty`
- `publication_date`
- `document_version`
- `jurisdiction`
- `language`
- `access_level`

Chunking:

- Child chunks for search precision.
- Parent chunks for answer context.
- Preserve heading hierarchy and page references.
- Keep tables and medication dosage blocks intact.

## Local Dataset Layout

Downloaded open datasets are placed under:

```text
data/raw/
  pubmedqa/
  medqa/
  medmcqa/
  multimed/
```

Use these roles:

- `pubmedqa`: grounded biomedical QA and citation evaluation.
- `medqa`: medical reasoning and retrieval stress testing.
- `medmcqa`: MCQA benchmark scaffolding; full data may require manual download.
- `multimed`: STT/VietMed code and access pointers for medical ASR.

## Grounding

Every response should include:

- `evidence_status`
- `citations`
- `grounding.supported_claims`
- `grounding.unsupported_claims`
- `trace`

The current `GroundingService` is a heuristic placeholder. Replace it with an
LLM/NLI claim verifier before serious evaluation.

## Multimodal Policy

Production multimodal mode uses `VISION_MODEL` through API service:

- Extract safe, objective image/document observations.
- Perform OCR-like text extraction when visible.
- Feed the observation into the medical agentic RAG graph.
- Retrieve/cite medical evidence before answering.

Safe prototype tasks:

- Explain uploaded medical documents.
- Extract observations from a label/report screenshot.
- Explain a radiology report using retrieved evidence.
- Benchmark medical VQA on SLAKE/VinDr-CXR.

Avoid:

- Direct diagnosis from patient images.
- Treatment decisions from images alone.
- Claims without retrieved evidence.
