from functools import partial

from langgraph.graph import END, StateGraph
from langgraph.prebuilt import ToolNode

from app.agents.tools import MedicalToolFactory
from app.config import get_settings
from app.agents.nodes import (
    aggregate_answers_node,
    capture_tool_outputs_node,
    collect_answer_node,
    compress_context_node,
    finalize_node,
    generate_answer_node,
    llm_fallback_response_node,
    llm_orchestrator_node,
    orchestrator_node,
    request_clarification_node,
    rewrite_query_node,
    safety_response_node,
    safety_triage_node,
    summarize_history_node,
    tools_node,
    verify_grounding_node,
)
from app.agents.state import MedicalAgentState
from app.services.llm_service import LLMService


def route_after_safety(state: MedicalAgentState) -> str:
    safety = state.get("safety")
    if safety and not safety.allow_retrieval:
        return "safety_response"
    return "summarize_history"


def route_after_rewrite(state: MedicalAgentState) -> str:
    if not state.get("rewritten_query", "").strip():
        return "request_clarification"
    return "agent"


def route_after_orchestrator(state: MedicalAgentState) -> str:
    settings = get_settings()
    if state.get("iteration_count", 0) >= settings.max_iterations:
        return "collect_answer"
    if state.get("tool_call_count", 0) > settings.max_tool_calls:
        return "collect_answer"
    if state.get("tool_calls"):
        return "tools"
    return "collect_answer"


def route_after_llm_orchestrator(state: MedicalAgentState) -> str:
    settings = get_settings()
    iteration = state.get("iteration_count", 0)
    tool_count = state.get("tool_call_count", 0)
    if iteration >= settings.max_iterations or tool_count > settings.max_tool_calls:
        return "fallback_response"

    messages = state.get("messages", [])
    last_message = messages[-1] if messages else None
    tool_calls = getattr(last_message, "tool_calls", None) or []
    if tool_calls:
        return "tools"
    return "collect_answer"


def build_agentic_rag_subgraph():
    settings = get_settings()
    llm = LLMService().get_chat_model(temperature=0.0)
    if settings.use_llm_tool_calling and llm is not None:
        return build_llm_tool_calling_subgraph(llm)

    agent_builder = StateGraph(MedicalAgentState)
    agent_builder.add_node("orchestrator", orchestrator_node)
    agent_builder.add_node("tools", tools_node)
    agent_builder.add_node("compress_context", compress_context_node)
    agent_builder.add_node("collect_answer", collect_answer_node)

    agent_builder.set_entry_point("orchestrator")
    agent_builder.add_conditional_edges(
        "orchestrator",
        route_after_orchestrator,
        {
            "tools": "tools",
            "collect_answer": "collect_answer",
        },
    )
    agent_builder.add_edge("tools", "compress_context")
    agent_builder.add_edge("compress_context", "orchestrator")
    agent_builder.add_edge("collect_answer", END)
    return agent_builder.compile()


def build_llm_tool_calling_subgraph(llm):
    tools = MedicalToolFactory().create_tools()
    llm_with_tools = llm.bind_tools(tools)
    tool_node = ToolNode(tools)

    agent_builder = StateGraph(MedicalAgentState)
    agent_builder.add_node("orchestrator", partial(llm_orchestrator_node, llm_with_tools=llm_with_tools))
    agent_builder.add_node("tools", tool_node)
    agent_builder.add_node("capture_tool_outputs", capture_tool_outputs_node)
    agent_builder.add_node("compress_context", compress_context_node)
    agent_builder.add_node("fallback_response", partial(llm_fallback_response_node, llm=llm))
    # Single synthesis: the loop only gathers evidence; the outer generate_answer_node
    # writes the final answer. collect_answer_node intentionally does NOT set "answer".
    agent_builder.add_node("collect_answer", collect_answer_node)

    agent_builder.set_entry_point("orchestrator")
    agent_builder.add_conditional_edges(
        "orchestrator",
        route_after_llm_orchestrator,
        {
            "tools": "tools",
            "fallback_response": "fallback_response",
            "collect_answer": "collect_answer",
        },
    )
    agent_builder.add_edge("tools", "capture_tool_outputs")
    agent_builder.add_edge("capture_tool_outputs", "compress_context")
    agent_builder.add_edge("compress_context", "orchestrator")
    agent_builder.add_edge("fallback_response", "collect_answer")
    agent_builder.add_edge("collect_answer", END)
    return agent_builder.compile()


def build_medical_agent():
    graph = StateGraph(MedicalAgentState)
    agent_subgraph = build_agentic_rag_subgraph()

    graph.add_node("safety_triage", safety_triage_node)
    graph.add_node("safety_response", safety_response_node)
    graph.add_node("summarize_history", summarize_history_node)
    graph.add_node("rewrite_query", rewrite_query_node)
    graph.add_node(request_clarification_node)
    graph.add_node("agent", agent_subgraph)
    graph.add_node("aggregate_answers", aggregate_answers_node)
    graph.add_node("generate_answer", generate_answer_node)
    graph.add_node("verify_grounding", verify_grounding_node)
    graph.add_node("finalize", finalize_node)

    graph.set_entry_point("safety_triage")
    graph.add_conditional_edges(
        "safety_triage",
        route_after_safety,
        {
            "safety_response": "safety_response",
            "summarize_history": "summarize_history",
        },
    )
    graph.add_edge("safety_response", "finalize")
    graph.add_edge("summarize_history", "rewrite_query")
    graph.add_conditional_edges(
        "rewrite_query",
        route_after_rewrite,
        {
            "request_clarification": "request_clarification_node",
            "agent": "agent",
        },
    )
    graph.add_edge("request_clarification_node", "finalize")
    graph.add_edge("agent", "aggregate_answers")
    graph.add_edge("aggregate_answers", "generate_answer")
    graph.add_edge("generate_answer", "verify_grounding")
    graph.add_edge("verify_grounding", "finalize")
    graph.add_edge("finalize", END)

    return graph.compile()
