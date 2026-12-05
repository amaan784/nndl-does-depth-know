"""Prompt template and stop rule. Bump PROMPT_VERSION on any change to either."""

from __future__ import annotations

PROMPT_VERSION = "v1"

SYSTEM = "You answer trivia questions. Reply with only the answer, a few words at most, with no explanation."
USER_TEMPLATE = "Question: {question}"


def build_messages(question: str) -> list[dict[str, str]]:
    """Chat messages for an instruct model. Rendered with the tokenizer's chat template."""
    if not question or not question.strip():
        raise ValueError("empty question")
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": USER_TEMPLATE.format(question=question.strip())},
    ]


def render_prompt(tokenizer, question: str) -> str:
    """Prompt text exactly as the model sees it, ending at the assistant turn."""
    return tokenizer.apply_chat_template(build_messages(question), tokenize=False, add_generation_prompt=True)


def stop_span(text: str) -> tuple[int, int]:
    """Character span of the first non-blank line: skip leading whitespace, stop at the next newline."""
    start = len(text) - len(text.lstrip())
    nl = text.find("\n", start)
    return start, (len(text) if nl == -1 else nl)


def apply_stop_rule(text: str) -> str:
    """First non-blank line of generated text. EOS is handled by generate()."""
    start, end = stop_span(text)
    return text[start:end]
