import logging
from typing import Literal, TypedDict

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph

from agent.grader import grade_documents
from agent.web_search import search_web
from ingestion.config import IngestionSettings
from ingestion.retriever import retrieve_documents

logger = logging.getLogger(__name__)

class AgentState(TypedDict, total=False):
    query: str
    namespace: str | None
    source: str | None
    retrieved_docs: list[Document]
    context_docs: list[Document]
    max_score: float
    needs_web_search: bool
    used_web_search: bool
    answer: str
    citations: list[str]

ANSWER_SYSTEM_PROMPT = """You are an IT support assistant.
Answer the user's question using ONLY the provided context snippets.
Cite supporting snippets inline like [1], [2].
If the context does not contain enough information to answer confidently, say what is missing instead of guessing."""

ANSWER_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", ANSWER_SYSTEM_PROMPT),
        ("human", "Question:\n{query}\n\nContext:\n{context}")
    ]
)

def _format_context(docs: list[Document]) -> tuple[str, list[str]]:
    """Format Documents into numbered context blocks and extract source citations."""
    blocks: list[str] = []
    citations: list[str] = []

    for idx, doc in enumerate(docs, start=1):
        origin = doc.metadata.get("origin", "unknown")
        source = str(doc.metadata.get("source", "unknown"))
        page = doc.metadata.get("page")
        label = f"{source} (page {page})" if page is not None else source

        blocks.append(f"[{idx}] ({origin}) {label}\n{doc.page_content}")
        citations.append(f"[{idx}] {label}")

    return "\n\n---\n\n".join(blocks), citations

def build_graph(settings: IngestionSettings | None = None):
    """Compile the Corrective RAG LangGraph workflow"""
    cfg = settings or IngestionSettings()

    answer_llm = ChatOpenAI(
        model=cfg.answer_model,
        api_key=cfg.openai_api_key.get_secret_value(),
        temperature=0.2,
        streaming=True,
        max_retries=cfg.embedding_max_retries,
        timeout=cfg.embedding_timeout_seconds,
    )
    answer_chain = ANSWER_PROMPT | answer_llm

    def retrieve_node(state: AgentState) -> AgentState:
        docs = retrieve_documents(
            query=state["query"],
            settings=cfg,
            namespace=state.get("namespace"),
            source=state.get("source")
        )
        return {"retrieved_docs": docs, "used_web_search": False}

    def grade_node(state: AgentState) -> AgentState:
        result = grade_documents(
            query=state["query"],
            docs=state.get("retrieved_docs", []),
            settings=cfg,
        )
        return {
            "context_docs": result.passing_docs,
            "max_score": result.max_score,
            "needs_web_search": result.needs_web_search,
        }
    
    def web_search_node(state: AgentState) -> AgentState:
        web_docs = search_web(query=state["query"], settings=cfg)
        return {
            "context_docs": web_docs,  # replaces low-scoring Qdrant chunks
            "used_web_search": True,
        }
    def generate_node(state: AgentState) -> AgentState:
        docs = state.get("context_docs", [])
        if not docs:
            return {
                "answer": "I could not find relevant information in the knowledge base or web search.",
                "citations": [],
            }

        context_text, citations = _format_context(docs)
        response = answer_chain.invoke(
            {"query": state["query"], "context": context_text}
        )
        return {"answer": response.content, "citations": citations}
    def route_after_grading(
        state: AgentState,
    ) -> Literal["web_search", "generate"]:
        if state.get("needs_web_search"):
            return "web_search"
        return "generate"

    builder = StateGraph(AgentState)
    builder.add_node("retrieve", retrieve_node)
    builder.add_node("grade", grade_node)
    builder.add_node("web_search", web_search_node)
    builder.add_node("generate", generate_node)

    builder.add_edge(START, "retrieve")
    builder.add_edge("retrieve", "grade")
    builder.add_conditional_edges(
        "grade",
        route_after_grading,
        {"web_search": "web_search", "generate": "generate"},
    )
    builder.add_edge("web_search", "generate")
    builder.add_edge("generate", END)

    return builder.compile()

def run_agent(
    query: str,
    settings: IngestionSettings | None = None,
    *,
    namespace: str | None = None,
    source: str | None = None,
) -> AgentState:
    """Run the full Corrective-RAG agent on a single query."""
    graph = build_graph(settings)
    return graph.invoke(
        {
            "query": query,
            "namespace": namespace,
            "source": source,
        }
    )

if __name__ == "__main__":
    import sys

    logging.basicConfig(
        level="INFO",
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )
    test_query = (
        sys.argv[1]
        if len(sys.argv) > 1
        else "How does the Node.js event loop work?"
    )
    final_state = run_agent(test_query)
    print(f"\nused_web_search={final_state.get('used_web_search')} max_score={final_state.get('max_score')}")
    print("\n--- Answer ---\n")
    print(final_state.get("answer", ""))
    print("\n--- Citations ---")
    for cite in final_state.get("citations", []):
        print(" ", cite)

