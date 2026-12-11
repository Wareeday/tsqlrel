"""Prompt construction (gold-free)."""
SYSTEM = ("You are an expert SQLite analyst. Given a database schema and a question, "
          "write one correct SQLite query. Output only the SQL inside a ```sql code block.")

TEMPLATE = """### Database schema
{schema}

### Question
{question}

### SQLite query
"""


def build_prompt(schema: str, question: str) -> str:
    return TEMPLATE.format(schema=schema, question=question)


def chat_messages(prompt: str) -> list[dict]:
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}]
