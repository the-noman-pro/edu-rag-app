"""Math solver node — evaluates math expressions safely and explains the result."""

from langchain_core.runnables import RunnableLambda
from langchain_core.messages import HumanMessage, AIMessage

from workflow.dependencies import deps
from workflow.nodes.safe_eval import safe_eval  # ty:ignore[unresolved-import]
from core.logger import get_logger

logger = get_logger(__name__)


def _math_solve(state: dict) -> dict:
    """Extract a math expression via structured output, evaluate safely, and explain."""
    # Structured output — returns a Pydantic object, not a raw string
    from infrastructure.llm.chains import expression_extractor

    extracted = expression_extractor.invoke(
        f"Extract the mathematical expression from this question: {state['question']}"
    )
    expression = extracted.expression
    logger.debug(f"Extracted math expression: {expression}")

    # Evaluate safely (no eval())
    try:
        result = safe_eval(expression)
    except ValueError as exc:
        logger.warning(f"Could not evaluate expression '{expression}': {exc}")
        result = "Could not evaluate the expression"

    # Explain the result via LLM
    answer = deps.answer_chain.invoke(
        {
            "question": f"The math expression was {expression} and the result is {result}. Explain this briefly.",
            "context": f"Math expression: {expression}\nResult: {result}",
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


math_node = RunnableLambda(_math_solve)
