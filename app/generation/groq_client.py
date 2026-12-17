import os
import re
from pathlib import Path

from dotenv import load_dotenv
from groq import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AuthenticationError,
    Groq,
    RateLimitError,
)

from app.generation.context import PreparedContext, build_messages

from dataclasses import dataclass


BACKEND_ROOT = Path(__file__).resolve().parents[2]

INSUFFICIENT_EVIDENCE = (
    "I could not find enough information in the supplied documentation."
)

@dataclass
class GenerationTrace:
    attempts: int = 0
    citation_failures: int = 0

    @property
    def repair_attempted(self) -> bool:
        return self.attempts > 1

class GenerationError(RuntimeError):
    """Generation failed; optionally preserve rejected output for evaluation."""

    def __init__(
        self,
        message: str,
        *,
        rejected_answer: str | None = None,
    ) -> None:
        super().__init__(message)
        self.rejected_answer = rejected_answer


def normalize_citation_format(answer: str) -> str:
    """Normalize supported citation brackets and surrounding spaces."""
    # Convert 【S1】 or 【 S1 】 into [S1].
    answer = re.sub(
        r"\u3010[ \t]*(S[1-9][0-9]*)[ \t]*\u3011",
        r"[\1]",
        answer,
    )

    # Convert [ S1 ], [S1 ], or [ S1] into [S1].
    return re.sub(
        r"\[[ \t]*(S[1-9][0-9]*)[ \t]*\]",
        r"[\1]",
        answer,
    )


def validate_citation_labels(
    answer: str,
    context: PreparedContext,
) -> None:
    """Require citations and reject source labels absent from the context."""
    if answer.strip() == INSUFFICIENT_EVIDENCE:
        return

    supplied_labels = {
        f"[{source.label}]"
        for source in context.sources
    }

    cited_labels = set(
        re.findall(r"\[S[^\]\n]*\]", answer)
    )

    if not cited_labels:
        raise GenerationError(
            "The model returned an answer without source citations."
        )

    invalid_labels = cited_labels - supplied_labels

    if invalid_labels:
        raise GenerationError(
            "The model cited source labels that were not supplied."
        )

def complete_with_citation_retry(
    client: Groq,
    model: str,
    messages: list[dict[str, str]],
    context: PreparedContext,
    *,
    trace: GenerationTrace | None = None,
):
    """Allow one repair attempt after a citation-validation failure."""
    attempt_messages = list(messages)

    allowed_labels = ", ".join(
        f"[{source.label}]"
        for source in context.sources
    )

    for attempt in range(2):
        if trace is not None:
            trace.attempts += 1

        completion = client.chat.completions.create(
            model=model,
            messages=attempt_messages,
            temperature=0.2,
            reasoning_effort="low",
            max_completion_tokens=2048,
            stream=False,
        )

        if not completion.choices:
            raise GenerationError("Groq returned no answer choices.")

        choice = completion.choices[0]

        if choice.finish_reason != "stop":
            raise GenerationError(
                f"Generation did not finish normally: "
                f"{choice.finish_reason}."
            )

        raw_answer = (choice.message.content or "").strip()
        answer = normalize_citation_format(raw_answer)

        if not answer:
            raise GenerationError("Groq returned an empty answer.")

        try:
            validate_citation_labels(answer, context)
        except GenerationError as exc:
            if trace is not None:
                trace.citation_failures += 1
            if attempt == 1:
                raise GenerationError(
                    "Citation validation failed after one repair attempt.",
                    rejected_answer=raw_answer,
                ) from exc

            attempt_messages.extend(
                [
                    {
                        "role": "assistant",
                        "content": raw_answer,
                    },
                    {
                        "role": "user",
                        "content": (
                            "The previous answer failed citation validation: "
                            f"{exc}\n\n"
                            "Rewrite the answer using only the original "
                            "question and original supplied evidence. "
                            "The previous answer is not evidence.\n"
                            f"Allowed citation labels: {allowed_labels}.\n"
                            "Place the supporting label immediately after "
                            "each factual sentence or bullet point. "
                            "Use ordinary square brackets.\n"
                            "Remove claims that the evidence does not support. "
                            "Preserve relevant conditions and prohibitions.\n"
                            "If the evidence cannot answer the question, "
                            "return exactly:\n"
                            f"{INSUFFICIENT_EVIDENCE}"
                        ),
                    },
                ]
            )
        else:
            return completion

    raise GenerationError("Generation ended without a validated answer.")

def generate_answer(
    question: str,
    context: PreparedContext,
    *,
    trace: GenerationTrace | None = None,
) -> str:
    """Generate an answer from supplied evidence and validate its citations."""
    question = question.strip()

    if not question or len(question) > 1000:
        raise ValueError(
            "Question must contain between 1 and 1,000 characters."
        )

    # Avoid an API request when there is no evidence to provide.
    if not context.sources:
        return INSUFFICIENT_EVIDENCE

    # Existing environment variables take precedence over values in .env.
    load_dotenv(BACKEND_ROOT / ".env", override=False)

    api_key = os.getenv("GROQ_API_KEY", "").strip()
    model = os.getenv(
        "GROQ_MODEL",
        "openai/gpt-oss-20b",
    ).strip()

    if not api_key:
        raise GenerationError("GROQ_API_KEY is missing.")

    if not model:
        raise GenerationError("GROQ_MODEL must not be empty.")

    messages = build_messages(question, context)

    try:
        with Groq(
            api_key=api_key,
            timeout=30.0,
            max_retries=0,
        ) as client:
            completion = complete_with_citation_retry(
                client=client,
                model=model,
                messages=messages,
                context=context,
                trace=trace,
            )

    except AuthenticationError:
        raise GenerationError(
            "Groq rejected the API key. Check your backend configuration."
        ) from None

    except RateLimitError:
        raise GenerationError(
            "Groq's rate limit was reached. Wait before trying again."
        ) from None

    except APITimeoutError:
        raise GenerationError(
            "The generation request timed out. Please try again later."
        ) from None

    except APIConnectionError:
        raise GenerationError(
            "Could not connect to Groq. Check your network connection."
        ) from None

    except APIStatusError as exc:
        raise GenerationError(
            f"Groq rejected the request with HTTP {exc.status_code}. "
            "Check model access, request settings, and service availability."
        ) from None

    if not completion.choices:
        raise GenerationError("Groq returned no answer choices.")

    choice = completion.choices[0]

    if choice.finish_reason != "stop":
        raise GenerationError(
            f"Generation did not finish normally: {choice.finish_reason}. "
            "The answer has not been accepted."
        )

    raw_answer = (choice.message.content or "").strip()
    answer = normalize_citation_format(raw_answer)

    if not answer:
        raise GenerationError("Groq returned an empty answer.")

    try:
        validate_citation_labels(answer, context)
    except GenerationError as exc:
        raise GenerationError(
            str(exc),
            rejected_answer=raw_answer,
        ) from exc

    return answer