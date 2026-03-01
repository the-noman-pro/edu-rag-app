"""Entry point for the educational RAG Q&A application."""

import uuid
from workflow import app
from core.logger import get_logger

logger = get_logger(__name__)


def main():
    """Run the interactive Q&A loop."""
    print("Educational Q&A — Wikipedia + Gemini")
    print("Type 'quit' to exit.\n")

    thread_id = str(uuid.uuid4())
    config = {"configurable": {"thread_id": thread_id}}
    logger.debug(f"Session started with thread_id={thread_id}")

    while True:
        try:
            question = input("Your question: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nGoodbye!")
            break

        if question.lower() == "quit":
            break

        if not question:
            continue

        try:
            result = app.invoke(
                {"question": question},
                config=config,
            )

            print("\n" + "─" * 50)
            print(result["answer"])
            print("─" * 50 + "\n")
        except Exception:
            logger.exception("Error processing question")
            print("\nSomething went wrong. Please try again.\n")


if __name__ == "__main__":
    main()
