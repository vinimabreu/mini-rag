from anthropic import Anthropic

from .config import settings


# The 'LLM layer': the only file that talks to Claude. Isolating it here means
# if you change models or providers, nothing else in the app has to change.

_client = Anthropic(api_key=settings.anthropic_api_key)

# This system prompt is the single most important line for trust: it forces
# the model to answer ONLY from the retrieved context and to admit when it
# cannot. That is what stops a RAG system from confidently making things up.
SYSTEM_PROMPT = (
    "You answer strictly from the provided context. If the answer is not in "
    "the context, say you do not have enough information. Be concise and "
    "mention which document you used."
)


def answer_from_context(question: str, context: str) -> str:
    message = _client.messages.create(
        model=settings.claude_model,
        max_tokens=700,
        system=SYSTEM_PROMPT,
        messages=[
            {
                "role": "user",
                "content": f"Context:\n{context}\n\nQuestion: {question}",
            }
        ],
    )
    return message.content[0].text
