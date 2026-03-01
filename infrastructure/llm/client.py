"""LLM client — Google Generative AI model instantiation."""

from langchain_google_genai import ChatGoogleGenerativeAI

from core.config import settings

llm = ChatGoogleGenerativeAI(
    model=settings.llm_model, temperature=settings.llm_temperature
)
