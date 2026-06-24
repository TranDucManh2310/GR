from app.agents.guardrails import assess_medical_safety, classify_clinical_intent
from app.agents.state import MedicalAgentState
from app.schemas import Citation, EvidenceStatus, QueryRewrite
from app.services.grounding_service import GroundingService
from app.services.llm_service import LLMService
from app.services.medical_text_normalizer import MedicalTextNormalizer
from app.services.runtime_services import retrieval_service
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage


normalizer = MedicalTextNormalizer()
grounding_service = GroundingService()
llm_service = LLMService()


def get_medical_orchestrator_prompt() -> str:
    return """Bạn là agent RAG y tế có khả năng dùng công cụ.

Quy tắc bắt buộc:
1. Luôn gọi search_child_chunks trước khi trả lời, trừ khi context nén đã đủ.
2. Khi kết quả child chunk có Parent ID liên quan, gọi retrieve_parent_chunks để lấy parent context đầy đủ.
3. Chỉ trả lời dựa trên dữ liệu truy xuất được. Không tự chẩn đoán, không tự ra y lệnh.
4. Nếu thiếu bằng chứng, nói rõ phần thiếu.
5. Trả lời bằng tiếng Việt có dấu.
6. Kết thúc bằng mục Nguồn nếu có file/tài liệu được truy xuất.
"""


def get_medical_fallback_prompt() -> str:
    return """Bạn là bộ tổng hợp câu trả lời y tế. Hệ thống đã đạt giới hạn truy xuất.

Hãy trả lời tốt nhất có thể chỉ bằng dữ liệu công cụ đã cung cấp. Không thêm kiến thức ngoài nguồn.
Nếu dữ liệu không đủ, nói rõ là chưa đủ bằng chứng. Trả lời bằng tiếng Việt có dấu.
"""


def get_medical_answer_synthesis_prompt() -> str:
    return """Bạn là trợ lý y tế tổng hợp câu trả lời dựa trên bằng chứng đã truy xuất.

Quy tắc bắt buộc:
1. CHỈ dùng thông tin trong phần "Bằng chứng đã truy xuất". Tuyệt đối không thêm kiến thức bên ngoài.
2. Mỗi khẳng định lâm sàng phải dựa trên bằng chứng; nếu thiếu, nói rõ phần nào chưa đủ bằng chứng.
3. Không tự chẩn đoán chắc chắn, không tự ra y lệnh hay liều điều trị cụ thể. Với thay đổi thuốc/liều, nhắc cần bác sĩ hoặc dược sĩ xác nhận.
4. Trả lời mạch lạc, tự nhiên bằng tiếng Việt có dấu — KHÔNG liệt kê trích đoạn thô.
5. Kết thúc bằng mục "Nguồn:" liệt kê các nguồn đã dùng (theo số [1], [2]...).
6. Nhắc đây là thông tin tham khảo chuyên môn, không thay thế khám và tư vấn trực tiếp.
"""


def get_rolling_summary_prompt() -> str:
    return """Bạn duy trì bản tóm tắt cuộn (rolling) của một hội thoại y tế.

Cho "Tóm tắt hiện tại" (bao quát các lượt trước) và "Lượt mới nhất", hãy trả về
bản tóm tắt CẬP NHẬT bao quát TOÀN BỘ hội thoại tính đến lượt mới nhất.

Quy tắc:
- Tối đa khoảng 120 từ, súc tích.
- Giữ: chủ đề, triệu chứng, thuốc/liều, thực thể y khoa, kết luận và nguồn quan trọng.
- Giữ thông tin cũ vẫn còn liên quan; nén lại, không xóa thực thể quan trọng.
- Bỏ: lời chào, nội dung lạc đề, lặp lại.
- Không thêm thông tin ngoài hội thoại. Trả về tiếng Việt có dấu, chỉ phần tóm tắt.
"""


def get_rewrite_query_prompt() -> str:
    return """Bạn viết lại câu hỏi y tế của người dùng thành câu tự chứa, rõ nghĩa để truy xuất tài liệu.

Quy tắc:
1. Dùng bối cảnh hội thoại (nếu có) CHỈ để khử mơ hồ (ví dụ "nó", "thuốc đó"), không mở rộng thêm ý.
2. Giữ nguyên thuật ngữ y khoa, tên thuốc, liều, xét nghiệm, viết tắt.
3. Sửa lỗi chính tả/ngữ pháp, bỏ từ thừa, giữ từ khóa.
4. Nếu câu hỏi quá mơ hồ hoặc không thể hiểu → đặt is_clear=false và viết một câu hỏi làm rõ ngắn gọn vào trường clarification.
5. Nếu rõ → đặt is_clear=true và điền rewritten_query.
"""


async def safety_triage_node(state: MedicalAgentState) -> dict:
    safety = assess_medical_safety(state["query"])
    intent = classify_clinical_intent(
        state["query"],
        has_image=bool(state.get("trace", {}).get("has_image")),
    )
    entities = normalizer.extract_entities(state["query"])
    return {
        "safety_category": safety.category,
        "safety": safety,
        "clinical_intent": intent,
        "clinical_entities": entities,
        "trace": {
            **state.get("trace", {}),
            "safety_triage": safety.category.value,
            "clinical_intent": intent.value,
            "safety_reasons": safety.reasons,
            "entity_count": len(entities),
        },
    }


async def safety_response_node(state: MedicalAgentState) -> dict:
    safety = state["safety"]
    follow_up_questions = []
    if safety.requires_clarification:
        follow_up_questions.append(
            "Vui lòng bỏ thông tin định danh cá nhân và mô tả triệu chứng, thời điểm xuất hiện, mức độ nặng."
        )

    return {
        "answer": safety.message,
        "evidence_status": EvidenceStatus.safety_response_only,
        "follow_up_questions": follow_up_questions,
        "trace": {**state.get("trace", {}), "answer_mode": "safety_response_only"},
    }


async def summarize_history_node(state: MedicalAgentState) -> dict:
    # Rolling cumulative summary: fold the previous turn (carried in chat_history)
    # into the running summary so memory covers the whole conversation, bounded.
    prior_summary = (state.get("conversation_summary") or "").strip()
    last_turn = [
        msg
        for msg in state.get("chat_history", [])
        if isinstance(msg, (HumanMessage, AIMessage)) and not getattr(msg, "tool_calls", None)
    ]
    trace = state.get("trace", {})

    if not last_turn:
        return {
            "conversation_summary": prior_summary,
            "trace": {**trace, "conversation_summary": "no_prior_turn"},
        }

    turn_text = ""
    for msg in last_turn:
        role = "Người dùng" if isinstance(msg, HumanMessage) else "Trợ lý"
        turn_text += f"{role}: {msg.content}\n"

    llm = llm_service.get_chat_model(temperature=0.2)
    if llm is None:
        # No LLM: keep the most recent turn verbatim so near-term references resolve.
        naive = f"Lượt gần nhất —\n{turn_text}".strip()[:1000]
        return {
            "conversation_summary": naive,
            "trace": {**trace, "conversation_summary": "no_llm_naive"},
        }

    prompt = (
        f"Tóm tắt hiện tại:\n{prior_summary or '(chưa có)'}\n\n"
        f"Lượt mới nhất:\n{turn_text}"
    )
    try:
        response = await llm.ainvoke([
            SystemMessage(content=get_rolling_summary_prompt()),
            HumanMessage(content=prompt),
        ])
        updated = (response.content or "").strip()
    except Exception as exc:  # pragma: no cover - network/LLM failure path
        return {
            "conversation_summary": prior_summary,
            "trace": {**trace, "conversation_summary": f"failed:{type(exc).__name__}"},
        }

    return {
        "conversation_summary": updated or prior_summary,
        "trace": {**trace, "conversation_summary": "rolling_summary"},
    }


async def rewrite_query_node(state: MedicalAgentState) -> dict:
    raw_query = state["query"]
    summary = state.get("conversation_summary", "").strip()
    llm = llm_service.get_chat_model(temperature=0.1)

    # No LLM configured → fall back to deterministic normalization (always "clear").
    if llm is None:
        normalized = normalizer.normalize(raw_query)
        return {
            "rewritten_query": normalized,
            "trace": {**state.get("trace", {}), "rewrite_query": "normalized_fallback"},
        }

    context_section = (f"Bối cảnh hội thoại:\n{summary}\n\n" if summary else "") + f"Câu hỏi:\n{raw_query}"
    try:
        structured = llm.with_structured_output(QueryRewrite)
        result = await structured.ainvoke([
            SystemMessage(content=get_rewrite_query_prompt()),
            HumanMessage(content=context_section),
        ])
    except Exception:
        # LLM/structured-output failure → safe deterministic fallback.
        normalized = normalizer.normalize(raw_query)
        return {
            "rewritten_query": normalized,
            "trace": {**state.get("trace", {}), "rewrite_query": "structured_output_failed_fallback"},
        }

    if result.is_clear and result.rewritten_query.strip():
        rewritten = normalizer.normalize(result.rewritten_query.strip())
        return {
            "rewritten_query": rewritten,
            "trace": {**state.get("trace", {}), "rewrite_query": "llm_rewritten"},
        }

    # Unclear → empty rewritten_query routes to request_clarification_node.
    clarification = result.clarification.strip() or (
        "Vui lòng cung cấp thêm bối cảnh: triệu chứng, thời điểm, mức độ nặng, khoảng tuổi và mục tiêu câu hỏi."
    )
    return {
        "rewritten_query": "",
        "clarification_question": clarification,
        "trace": {**state.get("trace", {}), "rewrite_query": "needs_clarification"},
    }


async def request_clarification_node(state: MedicalAgentState) -> dict:
    question = state.get("clarification_question") or (
        "Vui lòng cung cấp thêm bối cảnh: triệu chứng, thời điểm, mức độ nặng, khoảng tuổi và mục tiêu câu hỏi."
    )
    return {
        "answer": question,
        "follow_up_questions": [question],
        "evidence_status": EvidenceStatus.safety_response_only,
        "trace": {**state.get("trace", {}), "answer_mode": "clarification_request"},
    }


async def orchestrator_node(state: MedicalAgentState) -> dict:
    query = state.get("rewritten_query") or state["query"]
    retrieval_keys = set(state.get("retrieval_keys", set()))
    search_key = f"search_child_chunks::{query}"

    if search_key in retrieval_keys:
        return {
            "tool_calls": [],
            "iteration_count": state.get("iteration_count", 0) + 1,
            "trace": {**state.get("trace", {}), "orchestrator": "no_new_tools"},
        }

    tool_calls = [
        {
            "name": "summarize_patient_context",
            "args": {"transcript_or_note": query},
        },
        {
            "name": "search_child_chunks",
            "args": {
                "query": query,
                "source_filter": state.get("source_filter"),
                "limit": 5,
            },
        },
    ]

    safety = state.get("safety")
    if safety and safety.category.value == "medication":
        tool_calls.append({"name": "check_drug_info", "args": {"query": query}})

    return {
        "tool_calls": tool_calls,
        "tool_call_count": state.get("tool_call_count", 0) + len(tool_calls),
        "iteration_count": state.get("iteration_count", 0) + 1,
        "retrieval_keys": retrieval_keys | {search_key},
        "trace": {**state.get("trace", {}), "orchestrator": [call["name"] for call in tool_calls]},
    }


async def llm_orchestrator_node(state: MedicalAgentState, llm_with_tools) -> dict:
    query = state.get("rewritten_query") or state["query"]
    context_summary = state.get("context_summary", "").strip()
    messages = list(state.get("messages", []))
    sys_msg = SystemMessage(content=get_medical_orchestrator_prompt())
    summary_injection = (
        [HumanMessage(content=f"[BỐI CẢNH ĐÃ NÉN]\n{context_summary}")]
        if context_summary
        else []
    )

    if not messages:
        human_msg = HumanMessage(content=query)
        force_search = HumanMessage(
            content="BẮT BUỘC gọi công cụ search_child_chunks trước khi trả lời câu hỏi này."
        )
        response = await llm_with_tools.ainvoke([sys_msg] + summary_injection + [human_msg, force_search])
        return {
            "messages": [human_msg, response],
            "tool_call_count": len(getattr(response, "tool_calls", []) or []),
            "iteration_count": 1,
            "trace": {**state.get("trace", {}), "orchestrator_mode": "llm_tool_calling"},
        }

    response = await llm_with_tools.ainvoke([sys_msg] + summary_injection + messages)
    tool_calls = getattr(response, "tool_calls", []) or []
    return {
        "messages": [response],
        "tool_call_count": len(tool_calls),
        "iteration_count": 1,
        "trace": {**state.get("trace", {}), "orchestrator_mode": "llm_tool_calling"},
    }


async def capture_tool_outputs_node(state: MedicalAgentState) -> dict:
    retrieved_context = list(state.get("retrieved_context", []))
    tool_results = list(state.get("tool_results", []))
    retrieval_keys = set(state.get("retrieval_keys", set()))

    for message in state.get("messages", []):
        if not isinstance(message, ToolMessage):
            continue
        content = str(message.content)
        tool_results.append({"name": message.name or "tool", "content_preview": content[:500]})

        parent_ids = _extract_labeled_values(content, "Parent ID")
        for parent_id in parent_ids:
            parent_key = f"parent::{parent_id}"
            if parent_key in retrieval_keys:
                continue
            context = retrieval_service.retrieve_parent_chunks(parent_id)
            if context:
                retrieved_context.append(context)
                retrieval_keys.add(parent_key)

    return {
        "retrieved_context": retrieved_context,
        "tool_results": tool_results,
        "retrieval_keys": retrieval_keys,
        "trace": {**state.get("trace", {}), "tool_results": tool_results[-6:]},
    }


async def llm_fallback_response_node(state: MedicalAgentState, llm) -> dict:
    tool_context = "\n\n".join(
        str(message.content)
        for message in state.get("messages", [])
        if isinstance(message, ToolMessage)
    )
    prompt = (
        f"Câu hỏi: {state.get('rewritten_query') or state['query']}\n\n"
        f"Dữ liệu truy xuất:\n{tool_context or 'Không có dữ liệu truy xuất.'}"
    )
    response = await llm.ainvoke([
        SystemMessage(content=get_medical_fallback_prompt()),
        HumanMessage(content=prompt),
    ])
    return {
        "messages": [response],
        "answer": response.content,
        "trace": {**state.get("trace", {}), "answer_mode": "llm_fallback_response"},
    }


async def llm_collect_answer_node(state: MedicalAgentState) -> dict:
    messages = list(state.get("messages", []))
    last_message = messages[-1] if messages else None
    answer = (
        last_message.content
        if isinstance(last_message, AIMessage) and last_message.content and not getattr(last_message, "tool_calls", None)
        else state.get("answer") or "Tôi chưa tạo được câu trả lời từ các nguồn đã truy xuất."
    )
    results = state.get("retrieved_context", [])
    citations = _citations_from_contexts(results)
    return {
        "answer": answer,
        "citations": citations,
        "agent_answers": [{"question": state.get("rewritten_query") or state["query"], "answer": answer, "contexts": results}],
        "trace": {**state.get("trace", {}), "retrieved_chunks": len(results), "answer_mode": "llm_tool_calling"},
    }


async def tools_node(state: MedicalAgentState) -> dict:
    tool_results = list(state.get("tool_results", []))
    retrieved_context = list(state.get("retrieved_context", []))
    retrieval_keys = set(state.get("retrieval_keys", set()))

    for call in state.get("tool_calls", []):
        name = call.get("name")
        args = call.get("args", {})

        if name == "summarize_patient_context":
            summary = " ".join(str(args.get("transcript_or_note", "")).split())[:800]
            tool_results.append({"name": name, "summary": summary})

        elif name in {"search_child_chunks", "search_guidelines"}:
            results = retrieval_service.search_child_chunks(
                query=args.get("query", ""),
                source_filter=args.get("source_filter"),
                limit=args.get("limit", 5),
            )
            retrieved_context.extend(results)
            tool_results.append(
                {
                    "name": name,
                    "count": len(results),
                    "child_ids": [item["id"] for item in results],
                    "parent_ids": [item.get("parent_id") for item in results],
                }
            )

            for item in results[:2]:
                parent_id = item.get("parent_id") or item["id"]
                parent_key = f"parent::{parent_id}"
                if parent_key in retrieval_keys:
                    continue
                section = retrieval_service.retrieve_parent_chunks(parent_id)
                if section:
                    retrieved_context.append(section)
                    retrieval_keys.add(parent_key)
                    tool_results.append(
                        {
                            "name": "retrieve_parent_chunks",
                            "parent_id": parent_id,
                            "source": section.get("source"),
                        }
                    )

        elif name == "check_drug_info":
            drug_info = retrieval_service.check_drug_info(query=args.get("query", ""))
            if drug_info.get("matched_context"):
                retrieved_context.append(drug_info["matched_context"])
            tool_results.append(
                {
                    "name": name,
                    "risk_level": drug_info["risk_level"],
                    "has_evidence": bool(drug_info.get("matched_context")),
                }
            )

    return {
        "tool_results": tool_results,
        "retrieved_context": retrieved_context,
        "retrieval_keys": retrieval_keys,
        "tool_calls": [],
        "trace": {
            **state.get("trace", {}),
            "tool_results": tool_results[-5:],
        },
    }


async def compress_context_node(state: MedicalAgentState) -> dict:
    compressed: list[dict] = []
    seen: set[str] = set()
    for item in sorted(
        state.get("retrieved_context", []),
        key=lambda context: float(context.get("score", 0)),
        reverse=True,
    ):
        key = item.get("parent_id") or item.get("id")
        if key in seen:
            continue
        seen.add(key)
        clipped = dict(item)
        if len(str(clipped.get("content", ""))) > 1800:
            clipped["content"] = str(clipped["content"])[:1800]
        compressed.append(clipped)
        if len(compressed) >= 6:
            break

    return {
        "retrieved_context": compressed,
        "trace": {
            **state.get("trace", {}),
            "context_compression": {
                "input_contexts": len(state.get("retrieved_context", [])),
                "kept_contexts": len(compressed),
                "strategy": "dedupe_parent_keep_top_score_clip_1800_chars",
            },
        },
    }


async def collect_answer_node(state: MedicalAgentState) -> dict:
    results = state.get("retrieved_context", [])
    citations = _citations_from_contexts(results)
    return {
        "citations": citations,
        "agent_answers": [
            {
                "question": state.get("rewritten_query") or state["query"],
                "context_count": len(results),
                "contexts": results,
            }
        ],
        "trace": {**state.get("trace", {}), "retrieved_chunks": len(results)},
    }


async def aggregate_answers_node(state: MedicalAgentState) -> dict:
    return {
        "trace": {
            **state.get("trace", {}),
            "aggregate_answers": f"{len(state.get('agent_answers', []))}_agent_answers",
        }
    }


async def generate_answer_node(state: MedicalAgentState) -> dict:
    safety = state.get("safety")
    prefix = safety.message if safety and safety.message else ""
    contexts = state.get("retrieved_context", [])
    intent = state.get("clinical_intent")

    # The agent subgraph (LLM tool-calling path) already produced an LLM-synthesized
    # answer in state["answer"]. Preserve it instead of overwriting with a snippet dump.
    agent_answer = (state.get("answer") or "").strip()
    llm = llm_service.get_chat_model(temperature=0.0)

    if agent_answer:
        # Already synthesized by the agent — keep it.
        answer = agent_answer
        answer_mode = "agent_llm_synthesis"
    elif not contexts:
        answer = "Tôi chưa tìm thấy đủ bằng chứng trong các nguồn y tế đã lập chỉ mục."
        answer_mode = "no_evidence"
    elif llm is not None:
        # Deterministic agent path (no LLM answer yet) but an LLM is configured:
        # synthesize a grounded answer from retrieved context (canonical pattern).
        answer = await _synthesize_grounded_answer(llm, state, contexts)
        answer_mode = "llm_grounded_synthesis"
    else:
        # Last-resort template only when no LLM is available at all.
        evidence_lines = [
            f"[{index + 1}] {item['snippet']}"
            for index, item in enumerate(contexts[:4])
        ]
        answer = (
            "Tóm tắt thông tin y tế dựa trên nguồn đã lập chỉ mục:\n"
            + "\n".join(evidence_lines)
            + "\n\nChỉ dùng nội dung này như hỗ trợ tham khảo chuyên môn, không phải chẩn đoán hoặc y lệnh điều trị chắc chắn."
        )
        answer_mode = "template_fallback_no_llm"

    if prefix:
        answer = f"{prefix}\n\n{answer}"

    return {
        "answer": answer,
        "trace": {
            **state.get("trace", {}),
            "answer_mode": answer_mode,
            "clinical_intent": intent.value if intent else None,
        },
    }


async def _synthesize_grounded_answer(llm, state: MedicalAgentState, contexts: list[dict]) -> str:
    question = state.get("rewritten_query") or state["query"]
    context_text = "\n\n".join(
        f"[{index + 1}] Nguồn: {item.get('source')} — {item.get('section') or 'n/a'}\n"
        f"{item.get('content') or item.get('snippet') or ''}"
        for index, item in enumerate(contexts[:6])
    )
    prompt = f"Câu hỏi: {question}\n\nBằng chứng đã truy xuất:\n{context_text}"
    response = await llm.ainvoke([
        SystemMessage(content=get_medical_answer_synthesis_prompt()),
        HumanMessage(content=prompt),
    ])
    return (response.content or "").strip() or "Tôi chưa tổng hợp được câu trả lời từ bằng chứng đã truy xuất."


async def verify_grounding_node(state: MedicalAgentState) -> dict:
    grounding = grounding_service.check(
        answer=state.get("answer", ""),
        contexts=state.get("retrieved_context", []),
    )
    tool_results = list(state.get("tool_results", []))
    tool_results.append(
        {
            "name": "grounded_answer_verifier",
            "status": grounding.status.value,
            "unsupported_claims": len(grounding.unsupported_claims),
        }
    )
    return {
        "grounding": grounding,
        "evidence_status": grounding.status,
        "tool_results": tool_results,
        "trace": {
            **state.get("trace", {}),
            "grounding_status": grounding.status.value,
            "grounded_answer_verifier": tool_results[-1],
        },
    }


async def finalize_node(state: MedicalAgentState) -> dict:
    return {
        "answer": state.get("answer", ""),
        "safety_category": state["safety_category"],
        "clinical_intent": state.get("clinical_intent"),
        "evidence_status": state.get("evidence_status", EvidenceStatus.insufficient_evidence),
        "safety": state.get("safety"),
        "grounding": state.get("grounding"),
        "citations": state.get("citations", []),
        "follow_up_questions": state.get("follow_up_questions", []),
        "trace": state.get("trace", {}),
    }


def _extract_labeled_values(content: str, label: str) -> list[str]:
    values: list[str] = []
    prefix = f"{label}:"
    for line in content.splitlines():
        if line.startswith(prefix):
            value = line.split(":", 1)[1].strip()
            if value and value not in values:
                values.append(value)
    return values


def _citations_from_contexts(contexts: list[dict]) -> list[Citation]:
    citations = []
    citation_keys: set[tuple] = set()
    for item in contexts:
        key = (item.get("source"), item.get("section"), item.get("snippet"))
        if key in citation_keys:
            continue
        citation_keys.add(key)
        citations.append(
            Citation(
                source=item["source"],
                section=item.get("section"),
                page=item.get("page"),
                snippet=item.get("snippet"),
                source_type=item.get("source_type", "unknown"),
                confidence=item.get("score"),
            )
        )
    return citations
