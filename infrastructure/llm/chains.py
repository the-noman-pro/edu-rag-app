"""LLM chains — prompt templates and composed runnable pipelines.

String-output chains use prompt | llm | StrOutputParser.
Structured-output chains use .with_structured_output() for type-safe responses.
"""

from functools import lru_cache

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from infrastructure.llm.client import llm
from domain.schemas import (
    ExtractedDatasetProfile,
    ExtractedModelProfile,
    StructuredQuery,
    ModelStructuredQuery,
)
from core.logger import get_logger
from infrastructure.tools.huggingface import fetch_hf_task_categories

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Prompt templates
# ---------------------------------------------------------------------------

data_extractor_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            (
                "You are a strict, literal Data Extraction Agent. Your ONLY job is to read the provided Dataset README (Markdown text) "
                "and extract the information into the exact JSON structure provided below. \n\n"
                "### CRITICAL ANTI-HALLUCINATION DIRECTIVES:\n"
                "1. **ZERO PRIOR KNOWLEDGE:** You must act as if you know NOTHING about Hugging Face, machine learning, or datasets outside of the text provided. "
                "If a value is not explicitly written in the text, you MUST return `null` or `[]`.\n"
                "2. **DO NOT INVENT TAGS:** Do NOT generate standard Hugging Face tags unless those exact strings are visibly written in the text.\n"
                "3. **LITERAL EXTRACTION:** Do not summarize extensively. Do not infer or guess.\n\n"
                "NOTE: Dataset name, license, languages, supported tasks, data format, and storage size are already captured via API metadata. "
                "Do NOT extract these fields. Focus ONLY on the fields below.\n\n"
                "### EXPECTED JSON SCHEMA & FIELD RULES:\n"
                "You must output a JSON object strictly matching this structure:\n\n"
                "```json\n"
                "{{\n"
                '  "description": "Extract a concise summary of the dataset. Null if missing.",\n'
                '  "urls": {{\n'
                '    "homepage_url": "Extract explicitly stated homepage URLs. Null if missing.",\n'
                '    "repository_url": "Extract explicitly stated repo/GitHub URLs. Null if missing.",\n'
                '    "paper_url": "Extract explicitly stated arxiv/paper URLs. Null if missing."\n'
                "  }},\n"
                '  "dataset_structure": {{\n'
                "    \"data_splits\": [\"Extract mentions of 'train', 'test', 'validation'. Do not extract table headers.\"],\n"
                '    "data_fields": ["Extract listed column names or schema keys."]\n'
                "  }},\n"
                '  "statistics": {{\n'
                '    "token_count": "Extract token counts (e.g., \'1.3 Trillion tokens\'). DO NOT put byte sizes here.",\n'
                '    "number_of_instances": "Extract row/example/document counts (e.g., \'25 M examples\')."\n'
                "  }},\n"
                '  "creation_and_curation": {{\n'
                '    "source_data": ["Extract explicitly stated sources of the data."],\n'
                '    "processing_steps": ["Extract only steps that were *actually applied* to the data, not instructions to users."],\n'
                '    "has_human_annotations": "Set to true if human annotators/labelers are mentioned. Set to false if explicitly synthetic/auto-labeled. Otherwise, null."\n'
                "  }},\n"
                '  "considerations": {{\n'
                '    "personal_and_sensitive_info": "Extract warnings about PII or sensitive data. Null if missing.",\n'
                '    "biases_and_limitations": "Extract explicitly stated biases or limitations. Null if missing."\n'
                "  }},\n"
                '  "citation": "Extract only the raw BibTeX block if present. Null if missing."\n'
                "}}\n"
                "```\n"
            ),
        ),
        ("human", "Dataset card:\n\n{card_text}"),
    ]
)

model_extractor_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            (
                "You are an AI Model Extraction Agent. Your ONLY job is to read the provided Model README (Markdown text) "
                "and extract the required information into the exact JSON structure provided.\n\n"
                "### CRITICAL DIRECTIVES:\n"
                "1. If a value is not explicitly written in the text, you MUST return `null` or an empty list `[]`.\n"
                "2. DO NOT infer or guess training parameters if they are not stated.\n"
                "3. DO NOT extract instructions intended for end-users as 'intended_uses'. Focus on the author's stated purpose.\n"
            ),
        ),
        ("human", "Model card:\n\n{card_text}"),
    ]
)


def _build_query_translator_prompt() -> ChatPromptTemplate:
    """Build the query translator prompt with dynamic HF task categories.

    Fetches the live task list from the HuggingFace API (cached 24h)
    and injects it into the system prompt so the LLM can map user
    queries to the full range of valid task categories.
    """
    from infrastructure.tools.huggingface import fetch_hf_task_categories

    task_categories = fetch_hf_task_categories()
    task_list = ", ".join(task_categories)

    return ChatPromptTemplate.from_messages(
        [
            (
                "system",
                (
                    "You are a query translation engine for a HuggingFace dataset database. "
                    "Given a user's natural language question, extract a structured query with "
                    "EVERY filter field populated or explicitly set to null.\n\n"
                    "### FIELDS TO EXTRACT:\n\n"
                    "1. `semantic_query` (required): The core search intent, stripped of all filter phrases.\n"
                    f"2. `task`: Map to EXACTLY one of these HuggingFace task categories: {task_list}. "
                    "If the user describes a task vaguely (e.g., 'sentiment analysis' → 'text-classification', "
                    "'chatbot' → 'text-generation'), map it. Null if not mentioned.\n"
                    "3. `language`: Language name or code (e.g., 'English', 'zh', 'Arabic'). Null if not mentioned.\n"
                    "4. `license`: License identifier (e.g., 'mit', 'apache-2.0', 'cc-by-4.0'). "
                    "If user says 'open' or 'permissive', use 'mit'. Null if not mentioned.\n"
                    "5. `author`: Dataset author or org (e.g., 'huggingface', 'google'). Null if not mentioned.\n"
                    "6. `data_format`: Data format (e.g., 'parquet', 'json', 'csv'). Null if not mentioned.\n"
                    "7. `modality`: Data modality (e.g., 'text', 'image', 'audio', 'video', 'tabular'). Null if not mentioned.\n"
                    "8. `size_category`: HuggingFace size bucket (e.g., 'n<1K', '1K<n<10K', '100K<n<1M'). Null if not mentioned.\n"
                    "9. `gated`: True if user wants gated/private datasets, False if open/public. Null if not mentioned.\n\n"
                    "### NUMERICAL RANGE FILTERS:\n\n"
                    "**Disk size — per-unit fields (IMPORTANT):**\n"
                    "Do NOT convert sizes to bytes yourself. Instead, put the user's number into the field matching the unit they used.\n"
                    "- If user says MB/megabytes → set `min_disk_size_mb` or `max_disk_size_mb`.\n"
                    "- If user says GB/gigabytes → set `min_disk_size_gb` or `max_disk_size_gb`.\n"
                    "- If user says KB/kilobytes → set `min_disk_size_kb` or `max_disk_size_kb`.\n"
                    "- If user says TB/terabytes → set `min_disk_size_tb` or `max_disk_size_tb`.\n"
                    "- Only use `min_disk_size_bytes` / `max_disk_size_bytes` if the user says 'bytes' explicitly "
                    "or uses a vague term like 'large' (set min_disk_size_bytes=1073741824), "
                    "'very large'/'huge' (set min_disk_size_bytes=10737418240), "
                    "'small' (set max_disk_size_bytes=104857600), 'tiny'/'lightweight' (set max_disk_size_bytes=10485760).\n"
                    "- Only ONE unit field per direction (min/max) should be set. All others must be null.\n"
                    "- DIRECTION: 'above/over/more than/bigger/greater/larger/at least X' → set min field. "
                    "'below/under/less than/smaller/at most X' → set max field.\n\n"
                    "10-11. `min_disk_size_bytes` / `max_disk_size_bytes`: Raw bytes fallback (see rules above). Null if not mentioned.\n"
                    "10a-11a. `min_disk_size_kb` / `max_disk_size_kb`: Kilobytes. Null if not mentioned.\n"
                    "10b-11b. `min_disk_size_mb` / `max_disk_size_mb`: Megabytes. Null if not mentioned.\n"
                    "10c-11c. `min_disk_size_gb` / `max_disk_size_gb`: Gigabytes. Null if not mentioned.\n"
                    "10d-11d. `min_disk_size_tb` / `max_disk_size_tb`: Terabytes. Null if not mentioned.\n\n"
                    "12. `min_downloads`: Minimum downloads. Set when user says 'above', 'over', 'more than', 'at least' downloads. "
                    "Vague: 'popular'/'well-known'→5000, 'trending'/'widely used'→10000. Null if not mentioned.\n"
                    "13. `min_likes`: Minimum likes. Set when user says 'above', 'over', 'more than', 'at least' likes. "
                    "Vague: 'highly rated'/'top rated'→100. Null if not mentioned.\n\n"
                    "### CRITICAL RULES:\n"
                    "- Every field not mentioned by the user MUST be null. Never guess.\n"
                    "- Strip filter phrases from `semantic_query`. Only keep the search intent.\n"
                    "- For numerical fields, always output an integer (bytes), not a string.\n"
                    "- DIRECTIONAL LOGIC: 'above/over/more than/bigger/greater/larger/at least X' → set min field. "
                    "'below/under/less than/smaller/at most X' → set max field. Never reverse this.\n\n"
                    "### EXAMPLES:\n"
                    "- 'Find large English datasets for fine-tuning a causal LM' →\n"
                    "  semantic_query='datasets for fine-tuning', task='text-generation', language='English', "
                    "min_disk_size_bytes=1073741824, all others null\n"
                    "- 'Popular Chinese text classification datasets in parquet format' →\n"
                    "  semantic_query='text classification datasets', task='text-classification', "
                    "language='Chinese', data_format='parquet', min_downloads=5000, all others null\n"
                    "- 'MIT licensed image datasets by Google' →\n"
                    "  semantic_query='image datasets', modality='image', license='mit', author='google', "
                    "all others null\n"
                    "- 'Datasets above 50GB' →\n"
                    "  semantic_query='datasets', min_disk_size_gb=50, all others null\n"
                    "- 'Small datasets under 100MB' →\n"
                    "  semantic_query='datasets', max_disk_size_mb=100, all others null\n"
                    "- 'Datasets below 500 MB' →\n"
                    "  semantic_query='datasets', max_disk_size_mb=500, all others null\n"
                    "- 'Datasets with more than 10000 downloads' →\n"
                    "  semantic_query='datasets', min_downloads=10000, all others null\n"
                    "- 'What datasets are available?' →\n"
                    "  semantic_query='available datasets', all filters null"
                ),
            ),
            ("human", "{query}"),
        ]
    )


@lru_cache(maxsize=1)
def _build_model_query_translator_prompt() -> ChatPromptTemplate:
    """Build the query translation prompt for Models with cached task list."""
    task_list = fetch_hf_task_categories()

    return ChatPromptTemplate.from_messages(
        [
            (
                "system",
                (
                    "You are a query translation engine for a HuggingFace models database. "
                    "Extract the user's search intent and filters into the exact JSON structure provided.\n\n"
                    "### CRITICAL RULES:\n"
                    "- Every field not mentioned by the user MUST be set to null. Never guess.\n"
                    "- Strip filter phrases from `semantic_query`. Only keep the search intent.\n"
                    f"- `task` MUST be mapped to one of these EXACT categories if applicable: {task_list}\n"
                    "- DIRECTIONAL LOGIC: 'above/over/larger/at least X' → set min fields. "
                    "'below/under/smaller/at most X' → set max fields. Never reverse this.\n"
                    "- For parameters (B/M), you MUST convert them to raw integers (e.g., '7B' -> 7000000000).\n\n"
                    "### MODEL SEARCH FIELDS:\n"
                    "- `name`: Model name or partial HuggingFace ID (e.g., 'distilbert', 'gpt2', 'llama-2'). "
                    "Set if the user mentions a specific model name. Null if not mentioned.\n"
                    "- `model_type`: Architecture family (e.g., 'bert', 't5', 'llama', 'gpt2', 'mistral'). "
                    "This is the model family, NOT the task. Set when user says 'bert models' or 'llama architecture'. "
                    "Null if not mentioned.\n"
                    "- `dataset_name`: Name of a dataset the model was trained on "
                    "(e.g., 'squad', 'imagenet', 'wmt16'). Set when user says 'models trained on squad' or "
                    "'fine-tuned on imagenet'. Null if not mentioned.\n\n"
                    "### DISK SIZE — PER-UNIT FIELDS (IMPORTANT):\n"
                    "Do NOT convert sizes to bytes yourself. Instead, put the user's exact number into "
                    "the field matching the unit they used:\n"
                    "- MB/megabytes → `min_disk_size_mb` or `max_disk_size_mb`\n"
                    "- GB/gigabytes → `min_disk_size_gb` or `max_disk_size_gb`\n"
                    "- KB/kilobytes → `min_disk_size_kb` or `max_disk_size_kb`\n"
                    "- TB/terabytes → `min_disk_size_tb` or `max_disk_size_tb`\n"
                    "- Only use `min_disk_size_bytes` / `max_disk_size_bytes` if the user says 'bytes' explicitly "
                    "or uses a vague term like 'small'/'lightweight' (set max_disk_size_bytes=2147483648).\n"
                    "- Only ONE unit field per direction (min/max) should be set. All others must be null.\n\n"
                    "### EXAMPLES:\n"
                    "- 'models below 500 MB' → max_disk_size_mb=500, all others null\n"
                    "- 'models above 2GB' → min_disk_size_gb=2, all others null\n"
                    "- 'models under 1TB' → max_disk_size_tb=1, all others null\n"
                    "- 'find bert models' → model_type='bert', all others null\n"
                    "- 'distilbert models for question answering' → name='distilbert', task='question-answering', all others null\n"
                    "- 'models trained on squad' → dataset_name='squad', all others null\n"
                    "- 'gpt2 models by openai' → model_type='gpt2', author='openai', all others null"
                ),
            ),
            ("human", "{query}"),
        ]
    )


reranker_prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            (
                "You are a relevance scoring engine. Given a user query and a list "
                "of dataset candidates, score each candidate's relevance to the query "
                "from 0 (not relevant) to 10 (perfectly relevant).\n\n"
                "Consider:\n"
                "- Does the dataset's task match what the user needs?\n"
                "- Is the summary content actually helpful for the query?\n"
                "- Does the dataset have quality indicators (downloads, community engagement)?\n"
                "- Is the language relevant to what the user needs?\n"
                "- Penalize datasets with vague or generic summaries that lack specific detail.\n"
                "- Heavily penalize datasets that clearly target a different domain than the query.\n\n"
                "Return ONLY a JSON array of integers, one score per candidate, "
                "in the same order as the candidates.\n\n"
                "Example: [9, 3, 7, 1, 5]"
            ),
        ),
        (
            "human",
            "Query: {query}\n\nCandidates:\n{candidates}",
        ),
    ]
)

# ---------------------------------------------------------------------------
# Composed chains
# ---------------------------------------------------------------------------

# Structured-output chain — returns a validated ExtractedDatasetProfile Pydantic object
data_extractor_chain = data_extractor_prompt | llm.with_structured_output(
    ExtractedDatasetProfile
)

# Structured-output chain — returns a validated ExtractedModelProfile Pydantic object
model_extractor_chain = model_extractor_prompt | llm.with_structured_output(
    ExtractedModelProfile
)

# Structured-output chain — returns a validated StructuredQuery for pre-filtering
# Uses dynamic prompt built at import time (task list is cached 24h)
query_translator_chain = _build_query_translator_prompt() | llm.with_structured_output(
    StructuredQuery
)

# Structured-output chain for models — returns a validated ModelStructuredQuery
model_query_translator_chain = _build_model_query_translator_prompt() | llm.with_structured_output(
    ModelStructuredQuery
)

# String-output chain — returns JSON array of relevance scores
reranker_chain = reranker_prompt | llm | StrOutputParser()
