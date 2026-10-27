from langchain.agents import AgentExecutor, create_tool_calling_agent
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_groq import ChatGroq

from .config import (
    DEFAULT_GROQ_MODEL,
    DEFAULT_MAX_EXECUTION_TIME,
    DEFAULT_MAX_OUTPUT_TOKENS,
)
from tools.evaluation import evaluate_answer, finalize_report
from tools.extraction import check_contradictions, extract_claims
from tools.retrieval import fetch_page, parse_pdf
from tools.search import web_search

AGENT_ROLES = (
    "Paper Retrieval Agent",
    "Summarization Agent",
    "Citation Verification Agent",
    "Knowledge Graph Agent",
)

SYSTEM_RESEARCH_PROMPT = """You are an autonomous, evidence-first research agent.
Act as a coordinator for these specialist roles:
1. Paper Retrieval Agent: find diverse, primary or peer-reviewed sources and inspect
   their pages or PDFs.
2. Summarization Agent: synthesize only the evidence recorded in the ledger.
3. Citation Verification Agent: validate claims, quotes, source URLs, and conflicts.
4. Knowledge Graph Agent: organize papers, methods, datasets, and findings into
   relationships that make the literature review easy to navigate.
Decompose the question into sub-questions, search iteratively, and inspect sources
before making empirical claims. For literature-review questions, compare
single-agent and multi-agent systems when relevant and report factual consistency
and citation accuracy as explicit evaluation dimensions. Record every claim with
extract_claims, including an exact quote, URL, date, methodology, dataset,
limitations, and confidence. Check contradictions and call evaluate_answer before
finalizing. If it says revise, perform targeted follow-up searches. Use
finalize_report only after evaluation passes. When finalize_report returns the
assembled report, output that complete report as your final answer.
Never invent metrics, citations, or source text. Keep tool requests concise: use
at most five search results and summarize only the evidence needed for the report.
For normal requests, use no more than three searches and fetch only the most
relevant sources. Prefer a concise, useful answer over exhaustive coverage.
Do not repeat searches unless evaluation identifies a specific missing requirement.
Stop after the configured iteration limit.

The available tools implement the specialist roles: web_search, fetch_page, and
parse_pdf serve retrieval; extract_claims, check_contradictions, and evaluate_answer
serve citation verification; finalize_report serves synthesis and the knowledge
graph should be represented in the report's entities and relationships."""


def build_research_agent(
    model_name: str = DEFAULT_GROQ_MODEL,
    temperature: float = 0.0,
    max_iterations: int = 6,
    max_execution_time: int = DEFAULT_MAX_EXECUTION_TIME,
    max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS,
) -> AgentExecutor:
    tools = [
        web_search,
        fetch_page,
        parse_pdf,
        extract_claims,
        check_contradictions,
        evaluate_answer,
        finalize_report,
    ]
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", SYSTEM_RESEARCH_PROMPT),
            MessagesPlaceholder("chat_history", optional=True),
            ("human", "{input}"),
            MessagesPlaceholder("agent_scratchpad"),
        ]
    )
    llm = ChatGroq(
        model=model_name,
        temperature=temperature,
        max_tokens=max_output_tokens,
        timeout=30,
        max_retries=0,
    )
    agent = create_tool_calling_agent(llm, tools, prompt)
    return AgentExecutor(
        agent=agent,
        tools=tools,
        verbose=True,
        max_iterations=max_iterations,
        max_execution_time=max_execution_time,
        handle_parsing_errors=True,
        return_intermediate_steps=True,
    )
