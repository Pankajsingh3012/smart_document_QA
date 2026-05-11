from functools import lru_cache

from openai import APIConnectionError, APIError, APITimeoutError, OpenAI, RateLimitError
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from app.core.config import get_settings
from app.models.conversation import Message
from app.services.vector_store import RetrievedChunk


class LLMUnavailableError(Exception):
    pass


def build_prompt(question: str, history: list[Message], chunks: list[RetrievedChunk]) -> str:
    history_text = "\n".join(f"{message.role.value}: {message.content}" for message in history[-8:])
    context_text = build_context_text(chunks)
    return (
        "Conversation history:\n"
        f"{history_text or '(none)'}\n\n"
        "Retrieved document context:\n"
        f"{context_text or '(none)'}\n\n"
        f"Question: {question}"
    )


def build_context_text(chunks: list[RetrievedChunk]) -> str:
    return "\n\n".join(
        (
            f"Source [chunk {item.chunk.id}; vector {item.chunk.vector_id}; "
            f"page {item.chunk.page_number or 'n/a'}; relevance {item.score:.3f}]\n"
            f"{item.chunk.text}"
        )
        for item in chunks
    )


def answer_with_openai(question: str, history: list[Message], chunks: list[RetrievedChunk]) -> str:
    settings = get_settings()
    try:
        if settings.answer_backend.lower() == "openai":
            return _answer_with_openai_prompt(question, history, chunks)
        return _answer_with_dspy(question, history, chunks)
    except LLMUnavailableError as exc:
        if settings.opencode_fallback_enabled and settings.opencode_api_key:
            return _answer_with_opencode(question, history, chunks, exc)
        raise


def _answer_with_openai_prompt(question: str, history: list[Message], chunks: list[RetrievedChunk]) -> str:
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
        response = _create_response(
            client,
            settings.openai_model,
            system,
            build_prompt(question, history, chunks),
            settings.llm_max_output_tokens,
        )
    except (APIError, APITimeoutError, RateLimitError) as exc:
        raise LLMUnavailableError("OpenAI request failed after retries.") from exc
    except Exception as exc:
        raise LLMUnavailableError(str(exc)) from exc

    answer = getattr(response, "output_text", None)
    if answer:
        return answer.strip()
    return "I don't know based on this document."


def _answer_with_opencode(
    question: str,
    history: list[Message],
    chunks: list[RetrievedChunk],
    primary_error: Exception,
) -> str:
    settings = get_settings()
    if not settings.opencode_api_key:
        raise LLMUnavailableError("OPENCODE_API_KEY is not configured.") from primary_error

    client = OpenAI(api_key=settings.opencode_api_key, base_url=settings.opencode_base_url)
    system = (
        "You are a document question-answering assistant. Answer only from the retrieved document context. "
        "Use the conversation history only to understand follow-up questions. If the context does not contain "
        "the answer, say: \"I don't know based on this document.\" Do not use outside knowledge. "
        "Cite supporting chunks inline like [chunk 12]."
    )
    try:
        response = _create_chat_completion(
            client,
            settings.opencode_model,
            system,
            build_prompt(question, history, chunks),
            settings.llm_max_output_tokens,
        )
    except (APIConnectionError, APIError, APITimeoutError, RateLimitError) as exc:
        raise LLMUnavailableError("OpenAI and OpenCode requests both failed.") from exc
    except Exception as exc:
        raise LLMUnavailableError(f"OpenCode request failed: {exc}") from exc

    answer = response.choices[0].message.content if response.choices else None
    if answer:
        return answer.strip()
    return "I don't know based on this document."


def _answer_with_dspy(question: str, history: list[Message], chunks: list[RetrievedChunk]) -> str:
    settings = get_settings()
    if not settings.openai_api_key or settings.openai_api_key == "replace-me":
        raise LLMUnavailableError("OPENAI_API_KEY is not configured.")

    try:
        model = _dspy_model_name(settings.dspy_model or settings.openai_model)
        program = _get_dspy_program(model, settings.openai_api_key, settings.llm_max_output_tokens, _dspy_temperature(model))
        prediction = program(
            context=build_context_text(chunks),
            history=_history_text(history),
            question=question,
        )
    except ImportError as exc:
        raise LLMUnavailableError("DSPy is not installed. Set ANSWER_BACKEND=openai or install dspy.") from exc
    except Exception as exc:
        raise LLMUnavailableError(f"DSPy request failed: {exc}") from exc

    answer = getattr(prediction, "answer", None)
    if answer:
        return str(answer).strip()
    return "I don't know based on this document."


def _history_text(history: list[Message]) -> str:
    if not history:
        return "(none)"
    return "\n".join(f"{message.role.value}: {message.content}" for message in history[-8:])


def _dspy_model_name(model: str) -> str:
    if "/" in model:
        return model
    return f"openai/{model}"


@lru_cache(maxsize=4)
def _get_dspy_program(model: str, api_key: str, max_tokens: int, temperature: float):
    import dspy

    class DocumentAnswer(dspy.Signature):
        """Answer document questions using only the supplied context and conversation history."""

        context: str = dspy.InputField(
            desc="Retrieved document sources. Each source has a chunk id, page, relevance score, and text."
        )
        history: str = dspy.InputField(desc="Recent conversation history. Use it only to resolve follow-up questions.")
        question: str = dspy.InputField(desc="The user's current question.")
        answer: str = dspy.OutputField(
            desc=(
                "A concise answer grounded only in the context. Cite supporting chunks inline like [chunk 12]. "
                "If the context does not answer the question, say exactly: I don't know based on this document."
            )
        )

    lm = dspy.LM(model, api_key=api_key, max_tokens=max_tokens, temperature=temperature, cache=False)
    dspy.configure(lm=lm)
    return dspy.Predict(DocumentAnswer)


def _dspy_temperature(model: str) -> float:
    normalized = model.split("/", 1)[-1].lower()
    if normalized.startswith("gpt-5"):
        return 1.0
    return 0.0


@retry(
    retry=retry_if_exception_type((APIError, APITimeoutError, RateLimitError)),
    wait=wait_exponential(multiplier=1, min=1, max=6),
    stop=stop_after_attempt(3),
    reraise=True,
)
def _create_response(client: OpenAI, model: str, system: str, prompt: str, max_output_tokens: int):
    return client.responses.create(
        model=model,
        input=[
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ],
        max_output_tokens=max_output_tokens,
    )


@retry(
    retry=retry_if_exception_type((APIConnectionError, APIError, APITimeoutError, RateLimitError)),
    wait=wait_exponential(multiplier=1, min=1, max=6),
    stop=stop_after_attempt(3),
    reraise=True,
)
def _create_chat_completion(client: OpenAI, model: str, system: str, prompt: str, max_output_tokens: int):
    return client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ],
        max_tokens=max_output_tokens,
        temperature=0,
    )
