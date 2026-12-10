"""One prompt format, shared by training and evaluation."""

SYSTEM_PROMPT = (
    "You are a careful Python programmer. Solve the user's task. "
    "Reply with exactly one ```python code block containing the complete function "
    "and any imports it needs. Do not include tests or example usage."
)


def build_messages(task: dict) -> list[dict]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": task["prompt"]},
    ]
