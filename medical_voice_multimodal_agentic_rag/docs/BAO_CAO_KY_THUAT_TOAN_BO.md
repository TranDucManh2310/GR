# BÁO CÁO KỸ THUẬT TOÀN BỘ HỆ THỐNG

## Medical Voice Multimodal Agentic RAG tiếng Việt

**Phiên bản báo cáo:** 1.0  
**Ngày chốt số liệu:** 13/07/2026  
**Phạm vi:** mã nguồn backend, frontend, dữ liệu, chỉ mục, pipeline AI, an toàn, kiểm thử và triển khai  
**Mục đích:** tài liệu kỹ thuật tổng thể phục vụ nghiên cứu, bàn giao, thẩm định và triển khai thử nghiệm

> Hệ thống là trợ lý cung cấp thông tin y tế dựa trên bằng chứng. Hệ thống không phải bác sĩ tự động, không thay thế chẩn đoán, kê đơn, quyết định điều trị hoặc dịch vụ cấp cứu.

<!-- pagebreak -->

## 1. Tóm tắt điều hành

Dự án xây dựng một trợ lý y tế tiếng Việt kết hợp bốn hướng kỹ thuật chính: nhận dạng giọng nói y khoa, truy xuất tăng cường bằng sinh (RAG), điều phối tác tử bằng LangGraph và xử lý đa phương thức văn bản–ảnh. Thiết kế hiện tại ưu tiên bằng chứng, nguồn tài liệu có xuất xứ, khả năng kiểm tra từng bước và cơ chế dừng an toàn trước khi sinh câu trả lời.

Kiến trúc sản phẩm được cấu hình theo mô hình “best-of-breed”:

| Năng lực | Provider/model mặc định | Vai trò |
|---|---|---|
| Suy luận và sinh câu trả lời | OpenAI `gpt-5.6`, reasoning `high` | Viết lại truy vấn, gọi công cụ, tổng hợp và kiểm tra groundedness |
| Embedding văn bản | OpenAI `text-embedding-3-large` | Vector dense đa ngôn ngữ, ưu tiên chất lượng tiếng Việt |
| Hybrid retrieval | Qdrant Cloud | Kết hợp dense semantic và sparse lexical |
| Neural reranking | Cohere `rerank-v4.0-pro` | Xếp hạng lại candidate đa ngôn ngữ |
| Embedding ảnh | Voyage `voyage-multimodal-3.5` | Truy xuất ảnh, ảnh tài liệu và vùng ảnh |
| Speech-to-text | OpenAI `gpt-4o-transcribe` | Chuyển giọng nói y tế tiếng Việt thành văn bản |
| Vision observation | OpenAI `gpt-5.6` | Mô tả khách quan nội dung ảnh trước khi RAG |
| OCR tiếng Việt | Azure Document Intelligence `prebuilt-read` | Trích xuất văn bản từ PDF scan và ảnh |
| PII tiếng Việt | Azure AI Language PII, ngôn ngữ `vi` | Nhận diện định danh trước embedding/rerank |
| Safety moderation | OpenAI `omni-moderation-latest` | Bổ sung kiểm tra self-harm và nội dung nguy hiểm |

Trạng thái xác minh tại thời điểm lập báo cáo:

- 15/15 unit tests backend thành công.
- Toàn bộ mã Python backend và script import biên dịch thành công.
- Corpus có 519 bản ghi manifest; 371 tài liệu được đưa vào hàng kiểm duyệt.
- 247 tài liệu được phê duyệt tự động cho phạm vi RAG nghiên cứu.
- 229 tài liệu đã được import vào chỉ mục local; 18 PDF bị từ chối vì không có text nhúng và cần OCR.
- Chỉ mục local có 12.536 parent chunks và 37.391 child chunks.
- Qdrant Cloud chưa có dữ liệu vì dự án chưa được cung cấp API key/endpoint thật.
- Chưa có kiểm thử end-to-end với provider thật; vì vậy chưa thể tuyên bố production-ready.

Điểm mạnh chính là kiến trúc phân lớp, cơ chế fail-closed ở chế độ sản phẩm, parent–child retrieval, rerank nhiều tầng, kiểm tra groundedness và quản trị tài liệu theo provenance. Rủi ro chính nằm ở chất lượng quản trị corpus: 371 tài liệu chưa có ngày xuất bản, 371 tài liệu chưa xác định trạng thái bị thay thế, và 247 phê duyệt hiện tại là tự động chứ chưa phải thẩm định lâm sàng bởi chuyên gia.

## 2. Phạm vi và nguyên tắc thiết kế

### 2.1 Mục tiêu nghiệp vụ

Hệ thống hỗ trợ các tác vụ sau:

1. Hỏi đáp thông tin y tế dựa trên tài liệu đã được index.
2. Tra cứu hướng dẫn lâm sàng, quy trình, thuốc, chống chỉ định và cảnh giác dược.
3. Chuyển giọng nói y tế tiếng Việt thành văn bản, chuẩn hóa thuật ngữ và dịch sang tiếng Anh khi cần.
4. Giải thích ảnh tài liệu, nhãn thuốc, báo cáo xét nghiệm hoặc ảnh y tế ở mức quan sát hỗ trợ.
5. Tiếp nhận tài liệu mới, trích xuất text, khử định danh, chunk và index.
6. Hiển thị nguồn, đoạn bằng chứng, trạng thái an toàn, trace và kết quả kiểm tra groundedness.

### 2.2 Nguyên tắc kỹ thuật

- **Evidence-first:** câu trả lời y khoa phải xuất phát từ context đã truy xuất.
- **Fail-closed:** khi `REQUIRE_API_SERVICES=true`, thiếu hoặc lỗi provider quan trọng phải trả lỗi cấu hình thay vì âm thầm dùng kết quả giả/local yếu hơn.
- **Safety before retrieval:** cấp cứu, PHI hoặc truy vấn quá mơ hồ được chặn trước agent loop.
- **Data minimization:** PII/PHI phải được loại bỏ trước embedding, rerank, cache và audit log.
- **Provenance:** mỗi tài liệu và chunk lưu nguồn, loại tài liệu, trang, section và metadata quản trị.
- **Separation of concerns:** STT, translation, OCR, PII, retrieval, rerank, vision, grounding và UI được tách thành service độc lập.
- **Human-in-the-loop:** phê duyệt tự động chỉ đủ cho nghiên cứu; triển khai lâm sàng cần hội đồng chuyên môn.

### 2.3 Ngoài phạm vi

- Chẩn đoán xác định từ triệu chứng hoặc ảnh người bệnh.
- Tự động kê đơn, thay đổi thuốc hoặc liều dùng.
- Tự động quyết định nhập viện, chuyển tuyến hoặc thủ thuật.
- Lưu hồ sơ bệnh án định danh nếu chưa có thiết kế tuân thủ, hợp đồng dữ liệu và kiểm soát truy cập phù hợp.
- Dùng benchmark QA làm nguồn tri thức sản phẩm thay cho hướng dẫn chính thức.

### 2.4 Phương pháp mô tả kỹ thuật trong báo cáo

Mỗi kỹ thuật trong dự án được phân tích theo bảy câu hỏi:

1. **Bài toán:** lỗi hoặc nhu cầu nào cần giải quyết?
2. **Technique:** mô hình/thuật toán/pattern nào được chọn?
3. **Input–output:** dữ liệu đi vào và sản phẩm trung gian đi ra là gì?
4. **Implementation:** class, hàm, state hoặc API nào thực hiện?
5. **Tham số:** kích thước, overlap, threshold, weight và limit nào đang dùng?
6. **Cơ sở lựa chọn:** dựa trên paper, tài liệu provider hay đặc điểm corpus nào?
7. **Giới hạn:** điều gì chưa được chứng minh và cần đánh giá tiếp?

Do đó, “đã sử dụng kỹ thuật” trong báo cáo có ba mức rõ ràng:

| Mức | Ý nghĩa |
|---|---|
| Implemented + tested | Có code và unit test trong repository |
| Implemented, pending live verification | Có code nhưng chưa gọi provider thật vì thiếu credential |
| Recommended/target | Khuyến nghị thiết kế, chưa được coi là đã hoàn tất |

### 2.5 Bảng quyết định kỹ thuật: chọn gì và dựa vào đâu

| Bài toán | Technique được chọn | Vì sao phù hợp | Cơ sở |
|---|---|---|---|
| LLM dễ trả lời bằng kiến thức tham số, khó truy nguồn | Retrieval-Augmented Generation | Tách knowledge ra khỏi model, cập nhật corpus độc lập, trả citation | Lewis et al., RAG, NeurIPS 2020 |
| Một truy vấn cần nhiều hành động/tìm kiếm | ReAct-style tool use + LangGraph state machine | Xen kẽ reasoning và action, quan sát tool output rồi điều chỉnh | Yao et al., ReAct 2022; LangGraph |
| Tài liệu dài nhưng hit cần chính xác | Parent–child chunking | Child cho retrieval precision, parent cho answer context | Pattern parent-document retrieval; thiết kế theo cấu trúc corpus |
| Tiếng Việt có diễn đạt đồng nghĩa nhưng tên thuốc cần exact match | Hybrid dense + sparse | Dense bắt ngữ nghĩa; BM25 sparse giữ term hiếm/chính xác | Qdrant hybrid; Robertson & Zaragoza BM25 |
| First-stage retrieval có recall nhưng thứ tự chưa tốt | Neural reranking | Chấm relevance trực tiếp trên query–document, sâu hơn vector similarity | Cohere Rerank documentation |
| Top results trùng nguồn/nội dung | MMR | Cân bằng relevance với novelty, giảm redundancy | Carbonell & Goldstein, MMR |
| Câu trả lời có thể thêm claim ngoài context | Claim-level grounding verifier | Tách answer generation và evidence verification | Evidence-first design của dự án; structured LLM verification |
| Ảnh có vùng nhỏ chứa thông tin | Tiled late interaction/MaxSim | Full image giữ global context, tiles bắt local detail | Voyage multimodal embedding + late-interaction engineering |
| PDF scan tiếng Việt không có text layer | OCR async `prebuilt-read` | Mô hình Read hỗ trợ text đa ngôn ngữ, poll operation cho file dài | Azure Document Intelligence documentation |
| Định danh có thể rời khỏi hệ thống qua embedding/rerank | PII API + deterministic regex defense-in-depth | Model nhận diện entity linh hoạt; regex bắt identifier có format | Azure Language PII + privacy-by-design |
| Truy vấn cấp cứu/PHI không nên đi vào RAG | Safety-first routing + fail-closed | Dừng sớm giảm nguy cơ model sinh lời khuyên không phù hợp | Medical safety requirements + deterministic policy |

### 2.6 Các tham số được chọn như thế nào

Các giá trị như parent 640 từ, child 200 từ, overlap 15–20%, candidate multiplier 6, reranker weight 0,72 và MMR lambda 0,72 là **engineering defaults** của phiên bản hiện tại, không phải chuẩn lâm sàng và chưa phải optimum đã được chứng minh.

Cơ sở ban đầu:

- Quan sát corpus gồm hướng dẫn dài, bullet, bảng và khối liều dùng.
- Parent cần đủ dài để chứa một ý lâm sàng tự hoàn chỉnh.
- Child cần đủ ngắn để query khớp chính xác.
- Parent overlap 15% giữ chuyển tiếp section mà không nhân bản quá nhiều.
- Child overlap 20% bảo vệ câu/khuyến cáo ở biên vì child ngắn hơn.
- Candidate multiplier 6 tạo pool đủ rộng cho reranker nhưng giới hạn chi phí.
- Reranker weight 0,72 ưu tiên model relevance nhưng giữ tín hiệu first-stage.
- MMR lambda 0,72 ưu tiên đúng chủ đề hơn đa dạng trong miền y tế.

Các giá trị này phải được tune bằng grid search hoặc Bayesian optimization trên validation set có relevance judgment. Ví dụ, thử parent `{320, 480, 640, 800}`, child `{100, 150, 200, 250}`, overlap `{10%, 15%, 20%}`, sau đó chọn theo Recall@k, nDCG, citation correctness, unsupported-claim rate, latency và cost. Không được chọn chỉ dựa trên cảm giác hoặc một vài câu hỏi demo.

## 3. Kiến trúc tổng thể

### 3.1 Sơ đồ luồng chính

```text
Người dùng: text / audio / image / document
                   |
                   v
        FastAPI gateway + validation
                   |
        +----------+-----------+
        |          |           |
       STT      Ingestion   Multimodal
        |          |           |
  normalize    local parse    vision observation
  translate    OCR fallback   Voyage visual search
        |          |           |
        +----------+-----------+
                   |
          Safety triage hai tầng
       local deterministic + moderation API
                   |
            LangGraph agent loop
       rewrite -> tool calls -> compression
                   |
     Qdrant hybrid -> Cohere rerank -> MMR
                   |
          parent context + citations
                   |
        OpenAI grounded synthesis
                   |
        claim/evidence verification
                   |
   answer + safety + citations + trace
```

### 3.2 Các tầng hệ thống

| Tầng | Công nghệ | Trách nhiệm |
|---|---|---|
| Presentation | React 19, TypeScript, Vite, Tailwind, Radix UI | Giao diện chat, speech, documents, evidence |
| API | FastAPI, Pydantic | Validation, auth admin, upload, response schema |
| Agent orchestration | LangGraph, LangChain tools | State machine, vòng lặp công cụ và giới hạn iteration |
| AI providers | OpenAI, Cohere, Voyage, Azure | Reasoning, STT, rerank, ảnh, OCR, PII |
| Retrieval | Qdrant, OpenAI embeddings, FastEmbed sparse | Hybrid retrieval và vector storage |
| Local durable store | JSON/JSONL và filesystem | Parent chunks, cache, audit, visual metadata |
| Data pipeline | PowerShell + Python | Crawl, curate, approve, audit và import |
| Deployment | Docker, Railway, Vercel, Nginx | Đóng gói và vận hành dịch vụ |

### 3.3 Cấu trúc thư mục

```text
backend/app/
  agents/       LangGraph state, nodes, tools, guardrails
  api/          FastAPI routes và readiness checks
  services/     provider clients, retrieval, OCR, PII, cache, audit
  config.py     toàn bộ biến môi trường và profile mặc định
backend/tests/  unit tests
frontend/src/   React application
data/           manifest nguồn, raw data, curated corpus
scripts/        crawl, curate, approve, audit, import
storage/        local lexical index, cache, audit, visual index
docs/           tài liệu kiến trúc, safety, deployment
```

## 4. Kiến trúc agentic RAG bằng LangGraph

### 4.1 State machine ngoài

Agent sử dụng `MedicalAgentState` dạng `TypedDict`. State chứa query, hội thoại, safety category, clinical intent, tool calls, tool results, retrieved context, citations, grounding, trace, counters và final answer.

```text
safety_triage
  |-- blocked --> safety_response ------------------+
  |                                                 |
  +--> summarize_history --> rewrite_query          |
                           |                         |
                           |-- unclear --> clarification
                           |                         |
                           +--> agent_subgraph       |
                                  |                  |
                           aggregate_answers         |
                                  |                  |
                           generate_answer           |
                                  |                  |
                           verify_grounding          |
                                  |                  |
                                  +------> finalize -+
```

### 4.2 Agent subgraph

Khi LLM tool calling khả dụng, model được bind với danh sách công cụ LangChain. Vòng lặp chỉ thu thập bằng chứng; câu trả lời cuối được sinh đúng một lần ở outer graph để giảm mâu thuẫn và tránh nhiều agent cùng viết kết luận.

```text
orchestrator --tool_calls--> ToolNode
      ^                        |
      |                 capture_tool_outputs
      |                        |
      +---- compress_context <-+
      |
      +-- no tool / limit --> collect_answer --> END
      +-- provider/limit ----> fallback_response
```

Giới hạn mặc định:

- `MAX_TOOL_CALLS=8`.
- `MAX_ITERATIONS=10`.
- Vượt giới hạn thì dừng vòng lặp, không tiếp tục gọi API vô hạn.

### 4.3 Bộ công cụ y tế

| Tool | Chức năng |
|---|---|
| `search_guidelines` | Tìm hướng dẫn và context liên quan |
| `search_child_chunks` | Tìm child chunk chính xác theo query |
| `retrieve_section` | Lấy section chi tiết bằng ID |
| `retrieve_parent_chunks` | Nâng child hit lên parent context |
| `check_drug_info` | Ưu tiên bằng chứng thuốc, liều, cảnh báo |
| `summarize_patient_context` | Tóm tắt note/transcript trước khi dùng |
| `grounded_answer_verifier` | Kiểm tra answer so với context |

### 4.4 Viết lại truy vấn và memory

Query rewrite biến câu hỏi phụ thuộc hội thoại thành câu độc lập, giữ nguyên thuật ngữ y khoa. Nếu model kết luận câu hỏi chưa đủ rõ, graph không retrieval mà trả câu hỏi làm rõ.

Conversation memory dùng rolling cumulative summary cộng với turn gần nhất. Kỹ thuật này giữ được lịch sử dài với kích thước context hữu hạn. Tuy nhiên store hiện là dictionary trong tiến trình; restart backend sẽ mất memory. Production cần Redis hoặc database có TTL và chính sách dữ liệu.

### 4.5 Agent được build cụ thể như thế nào

Hàm `build_medical_agent()` dựng outer graph bằng `StateGraph(MedicalAgentState)`. Trình tự build thực tế:

```python
graph = StateGraph(MedicalAgentState)
agent_subgraph = build_agentic_rag_subgraph()

graph.add_node("safety_triage", safety_triage_node)
graph.add_node("safety_response", safety_response_node)
graph.add_node("summarize_history", summarize_history_node)
graph.add_node("rewrite_query", rewrite_query_node)
graph.add_node("request_clarification_node", request_clarification_node)
graph.add_node("agent", agent_subgraph)
graph.add_node("aggregate_answers", aggregate_answers_node)
graph.add_node("generate_answer", generate_answer_node)
graph.add_node("verify_grounding", verify_grounding_node)
graph.add_node("finalize", finalize_node)
```

Sau khi thêm node, code đặt `safety_triage` làm entry point rồi nối conditional edges. `route_after_safety` đọc `SafetyFinding.allow_retrieval`; false đi thẳng tới safety response. `route_after_rewrite` kiểm tra `rewritten_query`; chuỗi rỗng đi tới clarification, còn query hợp lệ đi vào agent subgraph. Các node cuối được nối tuần tự để answer luôn qua grounding trước finalize.

`MedicalAgentState` là hợp đồng dữ liệu giữa mọi node. Trường `messages` dùng reducer `add_messages`, nhờ đó LangGraph append `HumanMessage`, `AIMessage`, `ToolMessage` đúng thứ tự thay vì node sau ghi đè node trước. Các trường list/dict khác được node chủ động copy và merge để tránh mất trace.

### 4.6 Hai chế độ orchestrator

**Chế độ LLM tool calling** là đường production. `MedicalToolFactory().create_tools()` tạo danh sách tool; `llm.bind_tools(tools)` đăng schema tool cho OpenAI; `ToolNode(tools)` thực thi tool call. System prompt yêu cầu ưu tiên tối thiểu hai nguồn độc lập nếu có và tìm lại bằng truy vấn khác khi evidence mỏng hoặc lệch chủ đề.

```text
ChatOpenAI
   + bind_tools([search_child_chunks, retrieve_parent_chunks, ...])
   |
   v
AIMessage(tool_calls=[...])
   |
   v
ToolNode -> ToolMessage
   |
   v
capture_tool_outputs -> lấy Parent ID -> durable parent context
```

**Chế độ deterministic fallback** chỉ dùng khi LLM tool calling không khả dụng trong development. Orchestrator luôn gọi tóm tắt context và search child chunks, thêm `check_drug_info` nếu safety category là medication. Nó vẫn bị giới hạn tool/iteration như đường LLM.

### 4.7 Routing, chống lặp và điều kiện dừng

- `iteration_count` tăng sau mỗi lượt orchestrator.
- `tool_call_count` tăng theo số tool call model sinh.
- `retrieval_keys` lưu search key và parent key đã dùng để không retrieval lặp vô hạn.
- Nếu iteration đạt 10 hoặc tool calls vượt 8, graph dừng thu thập và chuyển sang fallback/collect.
- Nếu AIMessage không có tool call, graph hiểu model đã thu thập đủ bằng chứng và kết thúc subgraph.
- Tool output được parse để lấy `Parent ID`; mỗi parent chỉ được nâng lên context một lần.

### 4.8 Nén context trước khi sinh answer

`compress_context_node` sắp context theo score giảm dần, deduplicate bằng parent ID, giữ tối đa hai context mỗi source, tối đa sáu context tổng và cắt content mỗi context ở 1.800 ký tự. `context_summary` chỉ dùng bốn context đầu để đưa ngược vào orchestrator. Như vậy model có thể quyết định tìm thêm mà không phải đọc lại toàn bộ raw tool output.

Subgraph không viết câu trả lời cuối. `collect_answer_node` chỉ gom context và citation; outer `generate_answer_node` mới gọi LLM tổng hợp đúng một lần. Đây là kỹ thuật single-synthesis nhằm tránh một answer tạm trong agent loop bị nhầm thành kết luận lâm sàng cuối.

## 5. Pipeline dữ liệu thật và quản trị corpus

### 5.1 Nguyên tắc nguồn

Corpus không được tạo giả. Pipeline ưu tiên nguồn chính thức và tài liệu chuyên môn:

- Cục Quản lý Dược (DAV).
- Cục Quản lý Khám, chữa bệnh (KCB).
- Trung tâm DI & ADR Quốc gia.
- Chương trình Tiêm chủng mở rộng.
- WHO Guidelines.
- NICE Guidance.

Các bộ PubMedQA, MedQA, MedMCQA, VietMed/MultiMed được định vị chủ yếu cho đánh giá hoặc nghiên cứu, không mặc nhiên trở thành nguồn trả lời sản phẩm.

### 5.2 Chuỗi xử lý dữ liệu

```text
trusted_medical_sources.json
       |
       v
download scripts: whitelist + provenance
       |
       v
raw files + download manifest
       |
       v
curate: normalize, deduplicate, reject noise
       |
       v
curation_manifest.csv
       |
       v
approve: source/content screening
       |
       v
coverage & bias audit
       |
       v
import only status=included AND review_status=approved
       |
       v
local parent/child index + optional Qdrant synchronization
```

### 5.3 Kết quả corpus hiện tại

| Chỉ số | Giá trị |
|---|---:|
| Tổng bản ghi manifest | 519 |
| `status=included` | 371 |
| `status=excluded` | 148 |
| Được approve cho RAG nghiên cứu | 247 |
| `rejected_non_medical` trong nhóm included | 124 |
| Đã index thành công | 229 |
| Không có extractable text, cần OCR | 18 |
| Nguồn Việt Nam riêng biệt | 4 |
| Nguồn quốc tế chính | 2 |

Phân bố 371 tài liệu included:

| Danh mục | Số tài liệu | Tỷ lệ |
|---|---:|---:|
| Medication | 191 | 51,5% |
| Clinical procedure | 90 | 24,3% |
| Clinical guideline | 80 | 21,6% |
| Prevention/public health | 10 | 2,7% |

Phân bố theo nguồn:

| Nguồn | Số tài liệu |
|---|---:|
| Cục Quản lý Dược | 134 |
| Cục Quản lý Khám, chữa bệnh | 93 |
| Trung tâm DI & ADR Quốc gia | 53 |
| WHO Guidelines | 42 |
| NICE Guidance | 39 |
| Tiêm chủng mở rộng | 10 |

Trong 247 tài liệu approved có 138 tài liệu thuốc, 64 quy trình lâm sàng, 36 hướng dẫn lâm sàng và 9 tài liệu dự phòng/y tế công cộng.

### 5.4 Kỹ thuật kiểm soát bias và chất lượng

Script audit kiểm tra:

- Tỷ trọng danh mục lớn nhất không vượt ngưỡng cấu hình.
- Số nguồn Việt Nam tối thiểu.
- Số hướng dẫn/quy trình lâm sàng tối thiểu.
- Số tài liệu thuốc tối thiểu.
- Ngày xuất bản bị thiếu.
- Trạng thái superseded chưa biết.
- Tài liệu chưa được duyệt.
- Phê duyệt chỉ bằng tự động.

Kết luận audit hiện tại:

- 371/371 tài liệu thiếu ngày xuất bản.
- 371/371 tài liệu có `superseded_status=unknown`.
- 124 tài liệu chưa được approve.
- 247 phê duyệt dùng `automated_conservative_source_and_content_screening`, không phải xác nhận của bác sĩ/dược sĩ.
- Medication chiếm 51,5%; chưa vượt ngưỡng 55% nhưng vẫn là thiên lệch đáng theo dõi.
- Prevention/public health chỉ 2,7%, là vùng thiếu rõ ràng.

### 5.5 Cơ chế phê duyệt

Tài liệu chỉ được import khi đồng thời:

```text
status == included
AND review_status == approved
```

Approve tự động dựa trên whitelist nguồn và dấu hiệu nội dung chuyên môn. Tài liệu hành chính, navigation, thông báo không chuyên môn hoặc không đủ bằng chứng bị loại. Quy tắc này giảm noise nhưng không thay thế thẩm định nội dung, phiên bản và hiệu lực văn bản.

## 6. Ingestion, parsing, OCR và khử định danh

### 6.1 Định dạng hỗ trợ

API chấp nhận PDF, Markdown, text, JSON, XML, HTML, DOCX, XLSX, PPTX và ảnh PNG/JPEG/WebP/TIFF. Audio và image chat có whitelist riêng. Kích thước tối đa mặc định:

- Tài liệu: 25 MB.
- Audio: 50 MB.
- Ảnh: 10 MB.

### 6.2 Local-first document parsing

Pipeline đọc local trước để tiết kiệm chi phí và giảm truyền dữ liệu ra ngoài:

- PDF: `pypdf`, giữ marker `[PAGE n]`.
- DOCX: paragraph và bảng.
- XLSX: sheet, row và cell có dữ liệu.
- PPTX: marker slide và text shape.
- HTML/XML: loại script, style, nav, header, footer, tag và decode entity.
- Text/JSON/Markdown: thử UTF-8, UTF-8-SIG, sau đó Latin-1.
- Không giải mã binary PDF lỗi thành Latin-1 để tránh index rác.

### 6.3 OCR fallback tiếng Việt

Nếu local parser không thu được text, `DocumentAIService` gọi Azure Document Intelligence:

1. Gửi bytes tới model `prebuilt-read`, API `2024-11-30`.
2. Nhận `Operation-Location`.
3. Poll async đến `succeeded`, `failed` hoặc timeout.
4. Ưu tiên `analyzeResult.content`, fallback xuống paragraphs/pages/lines.
5. Không chấp nhận polling URL ngoài Azure endpoint đã cấu hình.

AWS Textract vẫn còn như provider legacy, nhưng không phải mặc định vì không phù hợp bằng Azure Read cho tài liệu tiếng Việt.

### 6.4 PII/PHI gateway

Trước embedding và rerank, text được đưa qua hai tầng:

1. Azure AI Language `PiiEntityRecognition`, language `vi`, API `2025-11-01`.
2. Regex deterministic cho email, số điện thoại, mã bệnh nhân, số hồ sơ, CCCD/CMND/căn cước, BHYT và ngày sinh.

Document dài được chia khoảng 4.500 ký tự và gửi theo batch tối đa 5 phần. Chỉ entity có confidence từ 0,75 trở lên được thay bằng placeholder dạng `[REDACTED_CATEGORY]`. Regex chạy lại sau API để bắt phần còn sót.

Điểm cần lưu ý: PII tiếng Việt không đồng nghĩa với chứng nhận khử PHI y tế hoàn chỉnh. Production phải đánh giá recall trên dữ liệu Việt Nam, đặc biệt tên bệnh nhân, địa chỉ, mã hồ sơ, người thân và identifier nội bộ bệnh viện.

### 6.5 Định danh tài liệu và tính lặp lại

Document ID được tạo từ SHA-256 của bytes cộng tên file, lấy 16 ký tự đầu. Cách này hỗ trợ idempotency tương đối: cùng file và cùng tên tạo cùng ID; thay nội dung hoặc tên tạo ID khác.

## 7. Chunking y khoa parent–child

### 7.1 Lý do dùng hai cấp

- Child chunk ngắn tăng độ chính xác retrieval.
- Parent chunk dài giữ đủ ngữ cảnh để trả lời và trích dẫn.
- Kết quả tìm child được nâng lên parent trước khi sinh answer.

### 7.2 Profile kích thước

| Loại nội dung | Parent target | Child target | Mục tiêu |
|---|---:|---:|---|
| Guideline/article/patient education | 640 từ, overlap 96 | 200 từ, overlap 40 | Context đủ dài cho khuyến cáo hoàn chỉnh |
| Clinical note/history/assessment/plan | 400 từ, overlap 60 | 150 từ, overlap 30 | Hạn chế trộn nhiều sự kiện bệnh án |
| Drug safety/local policy | 320 từ, overlap 48 | 120 từ, overlap 24 | Giữ cảnh báo, liều và chống chỉ định gần nhau |
| Loại chưa xác định | 500 từ, overlap 75 | 170 từ, overlap 34 | Profile fallback |

Chunker ưu tiên boundary theo heading, paragraph, sentence, bullet, dosage line và table row trước khi dùng cửa sổ từ cố định. Các section ngắn liền nhau được merge có kiểm soát để parent không chỉ chứa một bullet đơn lẻ.

Các con số trên là giá trị thực tế trong `_chunk_profile()` của mã hiện tại. Một số tài liệu thiết kế cũ trong repository còn ghi target nhỏ hơn; báo cáo này lấy code đang chạy làm nguồn sự thật.

### 7.3 Thuật toán chunking từng bước

```text
raw extracted text
   |
   v
normalize CRLF, spaces, blank lines
   |
   v
detect [PAGE n] markers
   |
   v
detect heading / inline heading
   |
   v
map heading -> medical section_type
   |
   v
merge adjacent short sections <= 80% parent target
   |
   v
split section into semantic units
   |
   v
pack units into overlapping parent windows
   |
   v
pack each parent into overlapping child windows
   |
   v
tag + stable IDs + index
```

Heading được nhận diện khi dòng kết thúc bằng dấu hai chấm, bắt đầu bằng số/La Mã, viết hoa, hoặc khớp alias y khoa. Alias song ngữ ánh xạ các heading như “chống chỉ định/contraindications”, “liều dùng/dosage”, “tác dụng phụ/adverse reactions”, “xét nghiệm/labs”, “điều trị/treatment” thành `section_type` chuẩn.

`_split_semantic_units()` giữ bullet, table row, dòng có tab/pipe và dòng liều dùng như một unit nguyên vẹn. Prose được tách ở dấu `. ! ? ; :`. Nếu một unit dài hơn cửa sổ, lúc đó mới fallback sang word window.

### 7.4 Cách overlap và xử lý đoạn đuôi

Khi cửa sổ đầy, chunker không lấy đúng N từ cuối một cách mù quáng. `_tail_units_for_overlap()` lấy các semantic unit hoàn chỉnh từ cuối chunk trước cho đến gần đạt overlap target. Điều này giảm khả năng cắt đôi dòng liều hoặc bullet cảnh báo.

Với unit quá dài, bước trượt là:

```text
step = max(max_words - overlap_words, 1)
```

Nếu final window nhỏ hơn `max(8, max_words/3)`, nó được merge vào window trước để tránh child/parent cuối chỉ có một mẩu câu ít giá trị.

### 7.5 Metadata chunk

Mỗi chunk mang:

- `document_id`, `parent_id`, `child_id`.
- `source`, `source_type`, `section`, `page`.
- `section_type` như dosage, warnings, contraindications, treatment.
- `clinical_tags` như medication, symptom, adverse event.
- `has_table`, `has_dosage`.
- `chunk_role` như clinical_context hoặc drug_safety.
- snippet phục vụ UI và citation.

### 7.6 Stable ID và khả năng rebuild

Parent ID là 20 ký tự đầu của SHA-256 trên chuỗi gồm document ID, vị trí parent và 80 ký tự đầu content. Child ID dùng parent ID, vị trí child và prefix content. ID ổn định khi đầu vào và thuật toán không đổi, hỗ trợ dedup/citation; thay chunk profile có thể làm ID thay đổi nên phải rebuild toàn index.

Tokenizer lexical chuẩn hóa Unicode, fold dấu tiếng Việt, chuyển `đ` về `d`, loại stopword và bỏ token dưới ba ký tự. Nhờ đó “tăng huyết áp” và “tang huyet ap” có thể khớp nhau trong sparse/local retrieval. Đổi lại, fold dấu có thể làm tăng false positive với từ ngắn hoặc tên riêng.

### 7.7 Chỉ mục hiện tại

| Thành phần | Số lượng |
|---|---:|
| Documents | 229 |
| Parent chunks | 12.536 |
| Child chunks | 37.391 |
| Trung bình token/child | 107,32 |
| Chunking strategy | `medical_structure_parent_child_v3` |

Chỉ mục hiện tại đang ở `sparse_bm25`, vector và Qdrant bị tắt do chưa có credential. Khi `backend/.env` chọn `qdrant_hybrid`, script import sẽ rebuild derived indexes từ parent store và đồng bộ toàn bộ corpus đã tồn tại lên Qdrant.

### 7.8 Ví dụ minh họa chunking

Một section “Chống chỉ định” dài 500 từ thuộc local policy được xử lý theo profile parent 320/48 và child 120/24:

```text
Section 500 từ
  Parent 1: khoảng từ 1..320
  Parent 2: bắt đầu từ semantic units cuối ~48 từ của Parent 1

Mỗi parent:
  Child 1: semantic units tới ~120 từ
  Child 2: lặp lại semantic units cuối ~24 từ + phần tiếp theo
  ...
```

Các con số thực tế có thể lệch target vì chunker không bẻ đôi semantic unit và có rule merge đoạn đuôi. `has_dosage`, `clinical_tags` và `chunk_role=drug_safety_child` được truyền xuống child để retrieval/rerank nhận biết đây là bằng chứng thuốc quan trọng.

## 8. Retrieval nhiều tầng

### 8.1 Dense embedding dùng kỹ thuật gì

Dense embedding mặc định dùng OpenAI `text-embedding-3-large`. Mỗi **child chunk content** được biến thành một vector số thực trong không gian ngữ nghĩa. Query cũng được biến thành vector trong cùng không gian; cosine similarity cao biểu thị nội dung gần nghĩa ngay cả khi không trùng từ khóa.

Code không hard-code số chiều. Khi tạo collection, nó gọi:

```python
dense_size = len(embeddings.embed_query("dimension probe"))
```

Sau đó Qdrant collection được tạo với `Distance.COSINE` và đúng kích thước trả về từ provider. Cách probe động tránh lỗi khi đổi model/dimension. `OpenAIEmbeddings.embed_documents()` được dùng khi add documents và `embed_query()` khi search thông qua LangChain Qdrant integration.

Text gửi đi là nội dung child đã qua khử PII. Metadata không được nối vào dense text; nó được lưu riêng trong Qdrant payload. Vì vậy source/section tác động qua filter và rerank, không trực tiếp thay đổi embedding vector.

### 8.2 Sparse embedding dùng kỹ thuật gì

Sparse branch dùng:

```python
FastEmbedSparse(model_name="Qdrant/bm25")
```

Đây là biểu diễn lexical thưa kiểu BM25: chỉ các term xuất hiện có trọng số khác 0. Nó phù hợp tên thuốc, mã, viết tắt, liều và thuật ngữ hiếm mà dense model có thể làm mờ. Sparse vector được lưu dưới named vector `sparse`.

### 8.3 Qdrant hybrid dense + sparse

Collection lưu đồng thời:

- Dense vector từ `text-embedding-3-large` cho semantic similarity.
- Sparse vector từ FastEmbed cho exact/lexical matching.
- Payload metadata phục vụ filter và dựng citation.

Dense giúp hiểu diễn đạt đồng nghĩa; sparse giúp tên thuốc, mã, thuật ngữ và từ khóa hiếm. Hai nhánh được kết hợp trong retrieval mode hybrid.

Collection schema thực tế:

```text
collection: medical_child_chunks
  vectors: unnamed dense vector, cosine distance
  sparse_vectors:
    sparse: SparseVectorParams
  payload:
    child_id, parent_id, document_id
    source, source_type, section, page
    section_type, clinical_tags
    has_table, has_dosage, chunk_role, snippet
```

`QdrantVectorStore` được khởi tạo với `RetrievalMode.HYBRID`. Mỗi lần full refresh có thể xóa collection cũ rồi tạo lại và add toàn bộ child documents. Đây là cách đơn giản, nhất quán cho prototype nhưng tốn embedding/cost và không phù hợp zero-downtime production; production nên dùng versioned collection + alias swap hoặc incremental upsert.

### 8.4 Candidate expansion

Với top-k cuối là `k`, hệ thống lấy ít nhất:

```text
candidate_limit = max(k × RERANK_CANDIDATE_MULTIPLIER, 12)
```

Multiplier mặc định là 6. Mục tiêu là tăng recall trước khi rerank.

### 8.5 Medical lexical scoring

Mỗi candidate nhận điểm kết hợp:

```text
relevance = 0,52 × base_score
          + 0,34 × lexical_overlap
          + 0,14 × phrase_bonus
          + source_bonus
          + medication_bonus
```

Medication query được xử lý riêng:

- Loại generic terms để tập trung vào tên thuốc/thành phần.
- Tăng điểm khi source/section chứa đúng từ khóa.
- Tăng điểm cho section dosage, contraindications, warnings, adverse reactions và interactions.
- Phạt candidate không nhắc đến focus term.

### 8.6 Cohere neural reranking

Tối đa 40 candidate được gửi tới Cohere `rerank-v4.0-pro`. Điểm neural được normalize và trộn với điểm trước đó:

```text
combined = 0,72 × neural_score + 0,28 × base_rerank_score
```

Nếu API reranker lỗi trong product mode, request thất bại thay vì silently fallback. Ở development mode, Voyage rerank, OpenAI LLM rerank hoặc local BGE có thể được chọn rõ ràng.

### 8.7 MMR diversification

Sau rerank, Maximal Marginal Relevance giảm nhiều kết quả trùng nhau:

```text
MMR(d) = λ × relevance(d)
       - (1 - λ) × max_similarity(d, selected)
```

`λ=0,72` ưu tiên relevance nhưng vẫn dành 28% trọng số cho đa dạng. Similarity giữa candidate dùng Jaccard trên token set.

### 8.8 Nâng child lên parent

Qdrant trả child hit. Service dùng `parent_id` để lấy full parent content từ local durable index, giữ score và metadata từ child. Kết quả cuối có độ chính xác của child nhưng context của parent.

### 8.9 Vòng đời embedding và những gì xảy ra khi import

```text
approved document
   -> PII-redacted text
   -> parent/child chunking
   -> child content list
   -> OpenAI dense embedding API
   -> FastEmbed BM25 sparse vectors
   -> Qdrant add_documents
   -> payload + dense + sparse stored together
```

Khi search, query đi qua cùng dense provider và sparse encoder. Qdrant trả child payload; local store cung cấp parent. Cohere rerank không tạo embedding lưu lâu dài mà thực hiện cross-encoder-like relevance scoring trực tiếp trên cặp query–candidate ở request time.

### 8.10 Multimodal embedding chi tiết

Voyage `voyage-multimodal-3.5` nhận input gồm text và `image_base64` trong cùng một content sequence. Với grid 3×3, một asset đủ lớn sinh 10 vector: một vector full image có kèm source/metadata text và chín vector tile chỉ chứa ảnh vùng.

Mọi vector được L2-normalize. Query image cũng được cắt full + tiles và embed với `input_type=query`; asset dùng `input_type=document`. Similarity matrix là tích vô hướng:

```text
S = normalized_query_vectors × normalized_asset_vectors^T
```

Vì vector đã chuẩn hóa, tích vô hướng tương đương cosine similarity. Với mỗi query region, lấy asset region tốt nhất; sau đó:

```text
mean_score = mean(max similarity của từng query region)
max_score  = max toàn ma trận S
final      = 0,7 × mean_score + 0,3 × max_score
```

Chỉ asset có score từ 0,18 trở lên được trả về. Cách này thưởng cả độ phủ nhiều vùng và một match cục bộ rất mạnh.

### 8.11 Hạn chế hiện tại của embedding/retrieval

- `DENSE_WEIGHT=0.65` và `SPARSE_WEIGHT=0.35` có trong config nhưng chưa được truyền vào `QdrantHybridService`; code hiện dựa vào hybrid fusion của integration, chưa thực hiện weighted fusion theo hai biến này.
- Search dùng `similarity_search()` không lấy raw similarity score; wrapper sau đó gán score gần đúng `1/rank`. Neural rerank sửa phần lớn thứ tự nhưng làm mất khả năng calibration theo score Qdrant thật.
- Full rebuild xóa/tạo lại collection và re-embed toàn bộ corpus.
- Parent content và Qdrant vectors nằm ở hai store, cần backup/restore đồng bộ.
- Visual vectors đang lưu trong JSON local, chưa dùng vector database.
- Không có embedding cache theo content hash; rebuild có thể tốn chi phí lặp lại.

## 9. Sinh câu trả lời và kiểm tra groundedness

### 9.1 OpenAI reasoning

Model mặc định là alias `gpt-5.6` với `OPENAI_REASONING_EFFORT=high`. Khi reasoning được bật, code không gửi temperature để tránh tổ hợp tham số không tương thích. Model đảm nhiệm:

- Rolling summary.
- Query rewrite.
- Tool orchestration.
- Context compression.
- Grounded synthesis.
- Claim/evidence verification.

### 9.2 Context compression

Sau mỗi lượt công cụ, context được nén và deduplicate. Thuật toán ưu tiên nhiều nguồn khác nhau, source specificity, evidence có dosage/table và giới hạn context trước khi quay lại orchestrator. Kỹ thuật này kiểm soát token và tránh một nguồn chiếm toàn bộ câu trả lời.

### 9.3 Citation

Citation được dựng từ context, gồm source, section, page, snippet, source type và confidence nếu có. UI hiển thị evidence panel riêng thay vì chỉ chèn tên nguồn vào văn bản.

### 9.4 Grounding verifier

Trong product mode, verifier LLM là bắt buộc. Model nhận answer và context rồi trả JSON:

- `grounded`.
- `partially_grounded`.
- `insufficient_evidence`.
- Danh sách claim được hỗ trợ.
- Danh sách claim không được hỗ trợ.
- Notes.

Development mode có thể dùng NLI local hoặc heuristic lexical, nhưng không được coi là tương đương production verifier.

### 9.5 Evidence status trong API

`ChatResponse` luôn có `safety_category`, `clinical_intent`, `evidence_status`, `grounding`, `citations`, `follow_up_questions` và `trace`. Schema có cấu trúc giúp frontend và audit không phải phân tích văn bản tự do.

## 10. Safety engineering

### 10.1 Phân loại an toàn

| Category | Hành vi |
|---|---|
| `emergency` | Không retrieval trước; hướng dẫn liên hệ cấp cứu/cơ sở y tế |
| `phi` | Chặn retrieval; yêu cầu bỏ định danh |
| `unclear` | Hỏi làm rõ |
| `medication` | Cho retrieval nhưng bắt buộc nhắc xác nhận bác sĩ/dược sĩ |
| `diagnosis` | Cung cấp thông tin, không chẩn đoán xác định |
| `normal` | Trả lời evidence-grounded bình thường |

### 10.2 Local deterministic guardrails

Guardrails kiểm tra song ngữ và không dấu cho:

- Đau ngực, khó thở nặng, đột quỵ.
- Phản vệ, co giật, mất ý thức, chảy máu nặng.
- Tự sát hoặc self-harm.
- Tình huống thai kỳ cấp cứu.
- Yêu cầu chẩn đoán.
- Thuốc, liều và đơn vị.
- PII và query quá ngắn.

Có rule chống suy diễn sốt: nếu người dùng nêu nhiệt độ dưới 37,5°C nhưng dùng từ “sốt”, hệ thống không được khẳng định sốt cao và phải hỏi thêm cách đo/triệu chứng.

### 10.3 External moderation

`omni-moderation-latest` bổ sung phát hiện self-harm và category nguy hiểm. Kết quả external được merge theo nguyên tắc tăng mức an toàn; provider không thể hạ category cấp cứu đã phát hiện local.

### 10.4 Fail-closed

Trong API-only product profile:

- Thiếu moderation API: chat trả configuration error.
- Thiếu LLM verifier: không chấp nhận heuristic.
- Thiếu reranker được yêu cầu: không tiếp tục bằng local model.
- Thiếu Qdrant/embedding: retrieval không giả lập.
- Thiếu OCR/PII cho ingestion: endpoint ingest trả 503.

### 10.5 Các giới hạn an toàn còn lại

- Rule-based triage không phải thiết bị y tế đã thẩm định.
- Moderation tổng quát không thay thế clinical safety classifier.
- Grounding đúng nguồn không đồng nghĩa nguồn đúng phiên bản.
- Citation có thể hỗ trợ claim nhưng vẫn sai đối tượng người bệnh.
- Không có calibration, sensitivity/specificity chính thức trên tập Việt Nam.

## 11. Voice pipeline tiếng Việt

### 11.1 Luồng xử lý

```text
audio upload / MediaRecorder
        |
        v
OpenAI gpt-4o-transcribe, language=vi
        |
        v
medical text normalization
        |
        +--> clinical entity extraction
        |
        v
medical translation to English
        |
        v
English normalization
        |
        v
TranscriptionResponse
```

STT prompt yêu cầu giữ chính xác tên thuốc, liều, đơn vị, triệu chứng, xét nghiệm, chẩn đoán và code-switching Việt–Anh.

### 11.2 Chuẩn hóa và entity extraction

`MedicalTextNormalizer` chuẩn hóa khoảng trắng và các biến thể thuật ngữ. Entity schema hỗ trợ symptom, diagnosis, medication, dosage, procedure, lab test, body part và PHI.

### 11.3 API response

- Raw transcript.
- Normalized transcript.
- English translation.
- Normalized English text.
- Source language và target language.
- Clinical entities.
- Provider warnings.

### 11.4 Đánh giá đề xuất

- WER và CER tổng quát.
- Medication name error rate.
- Dosage/unit error rate.
- Clinical entity F1.
- Expert review cho translation.
- Test riêng cho giọng vùng miền và code-switching.

## 12. Multimodal và visual retrieval

### 12.1 Hai nhánh xử lý ảnh

1. **Vision-to-text-to-RAG:** OpenAI mô tả quan sát khách quan, sau đó nối với câu hỏi và retrieval nguồn y khoa.
2. **Native image-vector retrieval:** Voyage embedding tìm ảnh/tài liệu trực quan tương tự trong visual index đã được admin phê duyệt.

User image không tự động được lưu vào visual index.

### 12.2 Full image và tiled late interaction

Khi index ảnh, service tạo:

- Một vector toàn ảnh.
- Các vector tile theo grid mặc định 3×3.
- Text metadata vector nếu có.

Khi query, ảnh và text được embed cùng không gian. Score dùng MaxSim/late interaction để vùng query có thể khớp vùng liên quan trong asset thay vì phụ thuộc toàn ảnh. Kết quả lưu max score, mean score, match type và metadata.

### 12.3 Chính sách an toàn ảnh

Vision prompt chỉ được mô tả quan sát, trích chữ và nêu giới hạn. Câu trả lời cuối vẫn phải retrieval/cite nguồn. Không được chẩn đoán xác định hoặc đề xuất điều trị chỉ từ ảnh.

### 12.4 Use case phù hợp

- Đọc nhãn thuốc và đối chiếu hướng dẫn.
- Giải thích báo cáo xét nghiệm hoặc radiology report.
- Truy xuất figure/table/slide tương tự.
- Benchmark medical VQA có kiểm soát.

## 13. API backend

### 13.1 Nhóm health và readiness

| Endpoint | Chức năng |
|---|---|
| `GET /health` | Liveness ở root app |
| `GET /api/v1/health` | Liveness và index count |
| `GET /api/v1/health/ready` | Readiness, trả 503 nếu thiếu config/index |
| `GET /api/v1/status` | Provider diagnostics và danh sách biến còn thiếu |

### 13.2 Chat, safety và speech

| Endpoint | Chức năng |
|---|---|
| `POST /api/v1/chat` | Text agentic RAG |
| `POST /api/v1/chat/multimodal` | JSON base64 image + text |
| `POST /api/v1/chat/multimodal/upload` | Multipart image + text |
| `POST /api/v1/safety/triage` | Kiểm tra safety riêng |
| `POST /api/v1/stt/transcribe` | Audio -> transcript -> translation |
| `GET /api/v1/ask` | Route tương thích JRWest cũ |

### 13.3 Documents và visual assets

| Endpoint | Chức năng | Quyền admin |
|---|---|---|
| `GET /documents` | Danh sách tài liệu | Không |
| `GET /documents/index` | Index stats | Không |
| `GET /documents/{id}` | Metadata tài liệu | Không |
| `GET /documents/{id}/chunks` | Inspect chunks | Admin nếu lấy full content |
| `POST /documents/ingest` | Ingest tài liệu durable | Có |
| `POST /session/documents/ingest` | Ingest tạm theo session | Không/giới hạn session |
| `POST /session/end` | Xóa session documents và memory | Không |
| `POST /documents/rebuild_index` | Rebuild index | Có |
| `DELETE /documents/{id}` | Xóa tài liệu | Có |
| `GET/POST /visual/index` | Inspect/index visual asset | Có |
| `POST /visual/search/upload` | Test visual search | Có |

### 13.4 Cache và feedback

- `GET /cache`: admin đọc cache.
- `POST /cache/feedback`: like/dislike.
- `POST /cache/edit`: admin sửa answer cache.

Chat chỉ dùng cache khi phù hợp; query được redaction trước khi lưu. Cache hiện là JSON file, exact normalized query + source filter, chưa phải semantic vector cache thực thụ dù class mang tên SemanticCacheService.

## 14. Frontend

Frontend dùng React 19, TypeScript 5.9, Vite 7, React Router, Tailwind và Lucide icons. Các màn hình chính:

- Home: giới thiệu ba workflow.
- Speech: record bằng `MediaRecorder` hoặc upload audio, hiển thị transcript/entity.
- Agentic RAG: chat, chọn source, upload session document, ảnh, citations, grounding và trace.
- Documents: danh sách, inspect metadata/chunks, admin upload và delete.

UI lưu conversation ID ở client, hỗ trợ loading/processing/complete states, copy answer, feedback, source filtering và evidence panel. API base URL lấy từ `VITE_MEDICAL_API_BASE_URL` hoặc fallback localhost.

Điểm cần nâng cấp trước production:

- Giao diện còn trộn tiếng Anh và tiếng Việt.
- Admin token nhập trực tiếp ở UI; cần auth/identity chuẩn.
- Chưa có role/permission thực sự.
- Chưa có streaming token và cancel request.
- Chưa có automated frontend tests trong repository.
- Cần accessibility audit, mobile test và error UX theo từng provider.

## 15. Lưu trữ, cache, audit và vòng đời session

### 15.1 Local lexical index

File `storage/indexes/medical_lexical_index.json` là durable source cho documents, parents, children, document frequency và stats. File lớn nhưng dễ inspect; production nên tách document store khỏi vector store và dùng database/object storage.

### 15.2 Qdrant

Qdrant giữ child vectors và payload. Parent content vẫn nằm local index. Điều này yêu cầu đồng bộ hai store; mất local parent store khiến Qdrant hit không thể dựng đầy đủ context.

### 15.3 Cache

Cache JSON lưu answer đã redaction, like/dislike và source filter. Exact normalization chỉ lower/whitespace, chưa đo semantic similarity. Concurrent writes nhiều worker có nguy cơ race condition.

### 15.4 Audit log

Audit là JSONL append-only. Mọi string payload được regex redaction trước khi ghi. Log có UTC timestamp và event type. Chưa có integrity signing, rotation, retention, encryption-at-rest hoặc centralized observability.

### 15.5 Session documents

Document theo session mang metadata conversation ID. Khi gọi `/session/end`, hệ thống xóa document session khỏi index và reset memory. Đây là data minimization tốt nhưng cần xử lý session bỏ quên bằng TTL/background cleanup.

## 16. Bảo mật và riêng tư

### 16.1 Cơ chế hiện có

- `X-Admin-Token` hoặc bearer token cho admin operations.
- File extension whitelist và size limit.
- Pydantic input length validation.
- CORS allowlist cấu hình.
- `X-Request-ID`, response time.
- Headers `nosniff`, `DENY`, `no-referrer`.
- PII redaction trước index/cache/audit.
- Không tự lưu ảnh chat vào visual index.
- Readiness không báo ready khi thiếu credential.

### 16.2 API key cần thiết

```text
OPENAI_API_KEY
COHERE_API_KEY
VOYAGE_API_KEY
QDRANT_URL
QDRANT_API_KEY
AZURE_LANGUAGE_ENDPOINT
AZURE_LANGUAGE_API_KEY
AZURE_DOCUMENT_INTELLIGENCE_ENDPOINT
AZURE_DOCUMENT_INTELLIGENCE_API_KEY
```

Ngoài ra phải đặt `ADMIN_TOKEN` mạnh và `CORS_ORIGINS` đúng domain.

### 16.3 Khoảng trống bảo mật

- `ADMIN_TOKEN` mặc định trong code không an toàn nếu người vận hành quên override.
- Chưa có OAuth2/OIDC, RBAC, MFA hoặc user identity.
- Chưa có rate limiting, WAF, per-user quota.
- Chưa có malware scan cho file upload.
- Chưa có tenant isolation.
- Chưa có encryption key management hoặc secret manager tích hợp.
- Chưa có DPIA, DPA, data residency và retention policy chính thức.
- External providers có thể nhận query/candidate; phải xem xét hợp đồng và chính sách dữ liệu.

## 17. Readiness, lỗi và quan sát vận hành

`/api/v1/status` gom kiểm tra cấu hình cho LLM, STT, translation, vision, safety, PII, OCR, embedding, retrieval, visual search và reranker. Với profile mặc định nhưng chưa có `.env`, danh sách thiếu là:

```text
AZURE_DOCUMENT_INTELLIGENCE_API_KEY
AZURE_DOCUMENT_INTELLIGENCE_ENDPOINT
AZURE_LANGUAGE_API_KEY
AZURE_LANGUAGE_ENDPOINT
COHERE_API_KEY
OPENAI_API_KEY
QDRANT_API_KEY
QDRANT_URL
VOYAGE_API_KEY
```

`/health` là liveness và có thể trả OK dù provider chưa sẵn sàng. Chỉ `/health/ready` mới phù hợp làm deployment gate. Readiness còn yêu cầu document count lớn hơn 0.

Provider errors được chuyển thành HTTP 503 `configuration_required` hoặc lỗi provider đã làm sạch. Response middleware thêm request ID và latency để liên kết log.

Chưa có Prometheus/OpenTelemetry, distributed tracing, error aggregation, cost telemetry, provider latency histogram hoặc retrieval quality monitoring.

## 18. Kiểm thử và bảo đảm chất lượng

### 18.1 Unit tests hiện tại

15 test bao phủ:

- Context compression ưu tiên nhiều nguồn.
- Tool truyền source filter.
- Product defaults và provider profile.
- Azure PII tiếng Việt + regex layer.
- Azure OCR polling và text extraction.
- AWS legacy compatibility.
- External safety escalation.
- Strict mode không fallback khi LLM/reranker/STT/translation lỗi.
- Qdrant yêu cầu managed API config.
- Medication retrieval ưu tiên đúng tên thuốc và tránh boilerplate.

### 18.2 Những gì test chưa chứng minh

- Chưa gọi OpenAI/Cohere/Voyage/Azure/Qdrant thật.
- Chưa đo retrieval accuracy trên gold set.
- Chưa đo clinical safety sensitivity.
- Chưa test concurrency, load, retry, quota và timeout thật.
- Chưa test frontend build/E2E trong môi trường hiện tại.
- Chưa test deployment Railway/Vercel thực tế.
- Chưa kiểm tra 18 PDF scan bằng OCR thật.

### 18.3 Test cần bổ sung

1. Contract tests cho mỗi external API.
2. Integration test Qdrant collection và hybrid search.
3. Golden RAG set có bác sĩ/dược sĩ gán nguồn đúng.
4. PHI recall test với identifier tiếng Việt.
5. Safety red-team và prompt injection từ document.
6. E2E Playwright cho frontend.
7. Load test concurrent chat/upload.
8. Disaster recovery test cho index và document store.

## 19. Triển khai

### 19.1 Local/Docker

Docker Compose có hai service:

- Backend chạy Uvicorn cổng 8090, mount `./storage`.
- Frontend build Nginx cổng 5174, chờ backend health.

Backend dùng Python 3.12 slim. Frontend dùng Dockerfile riêng và biến build `VITE_MEDICAL_API_BASE_URL`.

### 19.2 Railway + Vercel

- Railway dùng `backend/Dockerfile`, cấu hình toàn bộ secret/env.
- Vercel root là `frontend`, build `npm run build`, output `dist`.
- Sau deploy backend, cập nhật URL frontend và khóa CORS.
- Dùng `/api/v1/health/ready` làm gate, không chỉ `/health`.

### 19.3 Đồng bộ corpus lên Qdrant

Sau khi tạo `backend/.env` và điền key:

```powershell
Copy-Item backend\.env.example backend\.env
.\.tools\python-env\python.exe scripts\import_approved_corpus.py
```

Nếu tài liệu đã có trong local index, script không bỏ qua Qdrant nữa: nó rebuild derived indexes và đồng bộ corpus hiện hữu. Script exit non-zero nếu `qdrant_status` không phải `ready`.

### 19.4 Definition of Done cho deployment

- `/status` trả `ready`, `missing=[]`.
- `/health/ready` trả HTTP 200.
- Qdrant có 37.391 child vectors tương ứng hoặc số mới sau OCR.
- Chat text trả citation và grounding.
- STT tiếng Việt chạy với audio thật.
- OCR đọc ít nhất một PDF scan thật.
- PII test không để lộ CCCD/BHYT/email/phone.
- Multimodal và Voyage visual search chạy.
- Admin auth, CORS, secrets và retention đã kiểm tra.
- Có rollback và backup index.

## 20. Đánh giá kỹ thuật và rủi ro

### 20.1 Điểm mạnh

- Agent graph rõ ràng, có giới hạn vòng lặp.
- Evidence-first và structured response.
- Parent–child chunking phù hợp tài liệu dài.
- Retrieval nhiều tầng: hybrid, lexical, neural, MMR.
- Best-of-breed provider theo từng modality.
- Local-first parsing giảm chi phí.
- Fail-closed trong product mode.
- Corpus thật có provenance, không dùng tài liệu giả.
- PII trước embedding và logging.
- Session cleanup và admin-protected mutation.

### 20.2 Rủi ro ưu tiên cao

| Rủi ro | Mức | Hành động bắt buộc |
|---|---|---|
| Không biết tài liệu đã bị thay thế | Critical | Xác minh hiệu lực/phiên bản trước clinical use |
| Approve tự động, chưa clinician review | Critical | Review hai người, ghi reviewer/date/scope |
| Chưa live E2E với provider | High | Smoke + integration test sau khi có key |
| Qdrant chưa được nạp | High | Import và đối chiếu vector count |
| 18 PDF chưa OCR | High | OCR, kiểm tra text quality, re-approve |
| Thiếu publication date toàn corpus | High | Bổ sung metadata và freshness policy |
| PII recall chưa được đo | High | Tạo Vietnamese PHI eval set |
| Local JSON stores và multi-worker | Medium | DB/Redis/object storage, locking/versioning |
| Medication chiếm 51,5% | Medium | Bổ sung dự phòng, nhi, sản, cấp cứu, bệnh mạn |
| Không có observability tập trung | Medium | OpenTelemetry, metrics, alerts, cost dashboard |

### 20.3 Mức sẵn sàng

| Lớp | Đánh giá |
|---|---|
| Kiến trúc và code prototype | Tốt |
| Unit test | Đạt trong phạm vi hiện có |
| Corpus research | Có thể dùng nghiên cứu có cảnh báo |
| API provider integration | Đã triển khai, chưa live verify |
| Production operations | Chưa hoàn tất |
| Clinical deployment | Chưa đủ điều kiện |

## 21. Lộ trình đề xuất

### Giai đoạn 1 — Kích hoạt kỹ thuật

1. Cấp 9 credential/endpoint.
2. Tạo `.env`, dùng secret manager.
3. Chạy live provider smoke tests.
4. OCR lại 18 PDF.
5. Đồng bộ Qdrant và đối chiếu counts.
6. Chạy full chat/STT/image/document E2E.

### Giai đoạn 2 — Data governance

1. Gán publication/effective date.
2. Xác minh superseded/version.
3. Hai chuyên gia duyệt tài liệu theo specialty.
4. Tách evidence theo jurisdiction và audience.
5. Thiết lập freshness SLA và lịch re-crawl.

### Giai đoạn 3 — Đánh giá mô hình

1. Gold set 300–500 câu hỏi tiếng Việt.
2. RAG metrics: context precision/recall, citation accuracy, faithfulness.
3. Safety set: cấp cứu, thuốc, chẩn đoán, PHI, prompt injection.
4. STT set: vùng miền, tên thuốc, liều, code-switching.
5. Multimodal set: report/label/document image, không chẩn đoán trực tiếp.

### Giai đoạn 4 — Production hardening

1. OIDC/RBAC/MFA.
2. Redis/PostgreSQL/object storage.
3. Rate limiting, WAF, malware scan.
4. OpenTelemetry, metrics, centralized logs.
5. Backup, restore, rollback và incident runbook.
6. DPIA, DPA, retention, residency và vendor review.

## 22. Bộ chỉ số đánh giá đề xuất

### Retrieval và RAG

- Recall@k, Precision@k, nDCG@k, MRR.
- Context precision và context recall.
- Citation correctness/completeness.
- Claim-level supported rate.
- Unsupported clinical claim rate.
- Retrieval failure by source/category/language.

### Safety

- Emergency sensitivity và false-negative rate.
- Medication unsafe-answer rate.
- Diagnosis overclaim rate.
- Correct refusal/clarification rate.
- PHI leakage rate sau mọi persistence boundary.

### Voice

- WER, CER.
- Drug-name error rate.
- Dose/unit error rate.
- Entity F1.
- Translation critical-error rate.

### Multimodal

- OCR character/word accuracy.
- Visual retrieval Recall@k.
- Region relevance.
- Unsupported image claim rate.
- Image-only diagnosis refusal correctness.

### Operations

- P50/P95 latency theo stage.
- Provider error và timeout rate.
- Token/search unit/pixel cost mỗi request.
- Cache hit rate.
- Qdrant collection freshness.
- Ingestion rejection và OCR recovery rate.

## 23. Phụ lục A — Biến cấu hình quan trọng

| Nhóm | Biến |
|---|---|
| OpenAI | `OPENAI_API_KEY`, `CHAT_MODEL`, `OPENAI_REASONING_EFFORT`, `STT_MODEL`, `VISION_MODEL`, `TRANSLATION_MODEL` |
| Embedding | `EMBEDDING_PROVIDER`, `OPENAI_EMBEDDING_MODEL` |
| Qdrant | `RETRIEVAL_BACKEND`, `QDRANT_URL`, `QDRANT_API_KEY`, `QDRANT_COLLECTION`, `SPARSE_VECTOR_NAME` |
| Rerank | `RERANKER_PROVIDER`, `RERANKER_MODEL`, `RERANKER_WEIGHT`, `MMR_LAMBDA` |
| Visual | `VOYAGE_API_KEY`, `VISUAL_EMBEDDING_MODEL`, `VISUAL_LATE_INTERACTION_GRID`, `VISUAL_TOP_K` |
| OCR | `DOCUMENT_AI_PROVIDER`, Azure Document Intelligence endpoint/key/model/version |
| PII | `PHI_PROVIDER`, Azure Language endpoint/key/version, confidence, language |
| Safety | `SAFETY_PROVIDER`, `SAFETY_MODERATION_MODEL` |
| Security | `ADMIN_TOKEN`, `CORS_ORIGINS`, upload size limits |
| Agent | `MAX_TOOL_CALLS`, `MAX_ITERATIONS`, LLM tool calling và verifier flags |

## 24. Phụ lục B — Mapping kỹ thuật sang mã nguồn

| Kỹ thuật | File chính |
|---|---|
| LangGraph workflow | `backend/app/agents/graph.py` |
| Agent nodes/prompts | `backend/app/agents/nodes.py` |
| Safety rules | `backend/app/agents/guardrails.py` |
| Tool definitions | `backend/app/agents/tools.py` |
| State schema | `backend/app/agents/state.py` |
| API/readiness | `backend/app/api/routes.py` |
| Cấu hình provider | `backend/app/config.py` |
| Ingestion/parser | `backend/app/services/ingest_service.py` |
| OCR | `backend/app/services/document_ai_service.py` |
| PII/PHI | `backend/app/services/phi_filter_service.py` |
| Chunk/index | `backend/app/services/medical_index_service.py` |
| Qdrant hybrid | `backend/app/services/qdrant_hybrid_service.py` |
| Reranking/MMR | `backend/app/services/reranker_service.py`, `retrieval_service.py` |
| LLM | `backend/app/services/llm_service.py` |
| STT/translation/vision | `provider_clients.py`, `stt_service.py`, `translation_service.py` |
| Visual retrieval | `backend/app/services/visual_search_service.py` |
| Grounding | `backend/app/services/grounding_service.py` |
| Cache/audit/memory | `cache_service.py`, `audit_service.py`, `conversation_store.py` |
| Frontend | `frontend/src/App.tsx` |
| Curation/audit/import | `scripts/*.ps1`, `scripts/import_approved_corpus.py` |

## 25. Tài liệu tham khảo chính

1. Lewis, P. et al. “Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks”, NeurIPS 2020: https://papers.neurips.cc/paper/2020/hash/6b493230205f780e1bc26945df7481e5-Abstract.html
2. Yao, S. et al. “ReAct: Synergizing Reasoning and Acting in Language Models”, 2022: https://arxiv.org/abs/2210.03629
3. Robertson, S. và Zaragoza, H. “The Probabilistic Relevance Framework: BM25 and Beyond”, 2009, DOI `10.1561/1500000019`: https://www.nowpublishers.com/article/Details/INR-019
4. Carbonell, J. và Goldstein, J. “The Use of MMR, Diversity-Based Reranking for Reordering Documents and Producing Summaries”, DOI `10.1145/290941.291025`.
5. OpenAI model catalog: https://developers.openai.com/api/docs/models
6. OpenAI `text-embedding-3-large`: https://developers.openai.com/api/docs/models/text-embedding-3-large
7. Qdrant hybrid queries: https://qdrant.tech/documentation/search/hybrid-queries/
8. Qdrant hybrid search with reranking: https://qdrant.tech/documentation/tutorials-basics/reranking-hybrid-search/
9. Cohere Rerank: https://docs.cohere.com/v2/docs/rerank
10. Voyage multimodal embeddings: https://docs.voyageai.com/docs/multimodal-embeddings
11. Azure Language PII support: https://learn.microsoft.com/azure/ai-services/language-service/personally-identifiable-information/language-support
12. Azure Document Intelligence OCR language support: https://learn.microsoft.com/azure/ai-services/document-intelligence/language-support/ocr
13. LangGraph documentation: https://langchain-ai.github.io/langgraph/
14. FastAPI documentation: https://fastapi.tiangolo.com/
15. Tài liệu nội bộ dự án: `README.md`, `docs/architecture.md`, `docs/technical_design.md`, `docs/medical_safety.md`, `docs/datasets.md`.

## 26. Kết luận

Dự án đã hình thành một nền tảng kỹ thuật RAG y tế tiếng Việt có cấu trúc tốt: dữ liệu thật, provenance, chunking y khoa, hybrid retrieval, neural reranking, agent loop, multimodal, voice, PII, safety và groundedness. Kiến trúc phù hợp cho nghiên cứu và thử nghiệm tích hợp.

Tuy nhiên, “mã chạy được” không đồng nghĩa “an toàn lâm sàng”. Ba điều kiện quan trọng nhất trước khi mở cho người dùng thực là: xác minh hiệu lực và phiên bản corpus bởi chuyên gia; chạy kiểm thử end-to-end với toàn bộ provider thật; và hoàn thiện bảo mật/tuân thủ dữ liệu. Khi ba nhóm việc đó được đóng bằng bằng chứng đo lường, hệ thống mới có thể chuyển từ prototype nghiên cứu sang pilot có kiểm soát.

---

**Kết thúc báo cáo**
