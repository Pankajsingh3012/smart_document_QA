from openai import APIError, APITimeoutError, OpenAI, RateLimitError
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from app.core.config import get_settings
from app.models.conversation import Message
from app.services.vector_store import RetrievedChunk


class LLMUnavailableError(Exception):
    pass


def build_prompt(question: str, history: list[Message], chunks: list[RetrievedChunk]) -> str:
    history_text = "\n".join(f"{message.role.value}: {message.content}" for message in history[-8:])
    context_text = "\n\n".join(
        f"[chunk {item.chunk.id}; page {item.chunk.page_number or 'n/a'}; score {item.score:.3f}]\n{item.chunk.text}"
        for item in chunks
    )
    return (
        "Conversation history:\n"
        f"{history_text or '(none)'}\n\n"
        "Retrieved document context:\n"
        f"{context_text or '(none)'}\n\n"
        f"Question: {question}"
    )


def answer_with_openai(question: str, history: list[Message], chunks: list[RetrievedChunk]) -> str:
    settings = get_settings()
    if not settings.openai_api_key or settings.openai_api_key == "replace-me":
        raise LLMUnavailableError("OPENAI_API_KEY is not configured.")

    client = OpenAI(api_key=settings.openai_api_key)
    system = (
        "You are a document question-answering assistant. Answer only from the retrieved document context. "
        "Use the conversation history only to understand follow-up questions. If the context does not contain "
        "the answer, say: \"I don't know based on this document.\" Do not use outside knowledge. "
        "Cite supporting chunks inline like [chunk 12]."
    )
    try:
        response = _create_response(client, settings.openai_model, system, build_prompt(question, history, chunks))
    except (APIError, APITimeoutError, RateLimitError) as exc:
        raise LLMUnavailableError("OpenAI request failed after retries.") from exc
    except Exception as exc:
        raise LLMUnavailableError(str(exc)) from exc

    answer = getattr(response, "output_text", None)
    if answer:
        return answer.strip()
    return "I don't know based on this document."


@retry(
    retry=retry_if_exception_type((APIError, APITimeoutError, RateLimitError)),
    wait=wait_exponential(multiplier=1, min=1, max=6),
    stop=stop_after_attempt(3),
    reraise=True,
)
def _create_response(client: OpenAI, model: str, system: str, prompt: str):
    return client.responses.create(
        model=model,
        input=[
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ],
        max_output_tokens=700,
    )
