# Frontend Notes

Recommended starting point: use the HUST medical product shell in `src/App.tsx`.

## Medical Workspace Panels

- Source panel: medical documents, specialty filter, upload.
- Conversation panel: text input, audio-to-English STT input, and assistant responses.
- Evidence panel: citations, retrieved snippets, image/document preview.
- Safety panel: triage result, PHI warning, clinical-risk category.

## Run

```bash
npm.cmd install
npm.cmd run dev
```

The frontend defaults to `http://127.0.0.1:8090/api/v1`. Override with
`VITE_MEDICAL_API_BASE_URL` if the FastAPI backend runs elsewhere.

Docker builds the React app as static assets and serves it with Nginx on port
`5174` through the root `docker-compose.yml`.

## UI Copy Changes

Replace railway terms with:

- Documents
- Guidelines
- Clinical references
- Patient education
- Evidence
- Safety triage
- Multimodal input

Keep the interface operational and compact. This should feel like a clinical
support tool, not a marketing landing page.
