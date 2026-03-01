"""LLM chains — prompt templates and composed runnable pipelines.

String-output chains use prompt | llm | StrOutputParser.
Structured-output chains use .with_structured_output() for type-safe responses.
"""

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from infrastructure.llm.client import llm
from domain.schemas import ExtractedTopic, ExtractedExpression

# ---------------------------------------------------------------------------
# Prompt templates
# ---------------------------------------------------------------------------

answer_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are an educational assistant. Answer using only the context below.\n\nContext:\n{context}",
        ),
        ("placeholder", "{messages}"),
        ("human", "{question}"),
    ]
)

router_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            (
                "You are a router. Your job is to decide if the user's question "
                "needs a Wikipedia search or can be answered from conversation history.\n\n"
                "Reply with ONLY one word:\n"
                '- "search" if the question is about any topic that can be looked up on '
                "Wikipedia or requires external factual information (including general "
                "knowledge, history, science, people, places, events, definitions, or any "
                "query not answerable from the current conversation alone)\n"
                '- "memory" if the question refers to previous conversation '
                "(e.g. summarize, explain again, what did you say, my first question etc.)"
            ),
        ),
        ("human", "{question}"),
    ]
)

supervisor_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            (
                "You are a supervisor. Your job is to decide which agent should "
                "handle the user's question.\n\n"
                "Reply with ONLY one word:\n"
                '"knowledge" if the question is about a topic that needs Wikipedia research\n'
                '"calculator" if the question contains a math expression to solve '
                "like 2+2, sqrt(144), 12*5 etc."
            ),
        ),
        ("human", "{question}"),
    ]
)

# ---------------------------------------------------------------------------
# Composed chains
# ---------------------------------------------------------------------------

answer_chain = answer_prompt | llm | StrOutputParser()
router_chain = router_prompt | llm | StrOutputParser()
supervisor_chain = supervisor_prompt | llm | StrOutputParser()

# Structured-output chains — return Pydantic objects, not raw strings
topic_extractor = llm.with_structured_output(ExtractedTopic)
expression_extractor = llm.with_structured_output(ExtractedExpression)
