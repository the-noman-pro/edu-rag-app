"""Answer generator node — produces an answer from retrieved context using the LLM."""

from langchain_core.runnables import RunnableLambda
from langchain_core.messages import HumanMessage, AIMessage

from workflow.dependencies import deps
from core.logger import get_logger

logger = get_logger(__name__)


def _generate_answer(state: dict) -> dict:
    """Generate an answer using the LLM with retrieved context."""
    answer = deps.answer_chain.invoke(
        {
            "question": state["question"],
            "context": state.get("context", ""),
            "messages": state.get("messages", []),
        }
    )
    return {
        "answer": answer,
        "messages": [
            HumanMessage(content=state["question"]),
            AIMessage(content=answer),
        ],
    }


answer_generator_node = RunnableLambda(_generate_answer)
