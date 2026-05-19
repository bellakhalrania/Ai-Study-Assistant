import json
import os
import re

from langchain_core.prompts import PromptTemplate
from langchain_groq import ChatGroq

PROMPT = PromptTemplate.from_template("""
You are an expert academic assistant.
Read the course content below and create a multiple-choice quiz.

Requirements:
- Generate exactly {num_questions} questions.
- Each question must have exactly 4 options.
- Questions must test understanding of key concepts from the content.
- Mix difficulty: some recall, some application.
- Return ONLY valid JSON (no markdown fences, no extra text) in this exact shape:
{{
  "questions": [
    {{
      "question": "string",
      "options": ["option A", "option B", "option C", "option D"],
      "correct_index": 0,
      "explanation": "brief explanation why the answer is correct"
    }}
  ]
}}

Course content:
{text}
""")


def _parse_quiz_json(raw: str) -> dict:
    text = raw.strip()
    fence = re.search(r"```(?:json)?\s*([\s\S]*?)```", text)
    if fence:
        text = fence.group(1).strip()
    data = json.loads(text)
    if not isinstance(data.get("questions"), list) or not data["questions"]:
        raise ValueError("Invalid quiz format: missing questions array")
    for i, q in enumerate(data["questions"]):
        opts = q.get("options")
        if not isinstance(q.get("question"), str) or not isinstance(opts, list) or len(opts) != 4:
            raise ValueError(f"Invalid question at index {i}")
        idx = q.get("correct_index")
        if not isinstance(idx, int) or idx < 0 or idx > 3:
            raise ValueError(f"Invalid correct_index at index {i}")
        if not isinstance(q.get("explanation"), str):
            q["explanation"] = ""
    return data


def generate_quiz(text: str, num_questions: int = 5) -> dict:
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise ValueError("GROQ_API_KEY is not set")
    num_questions = max(3, min(num_questions, 10))
    llm = ChatGroq(
        api_key=api_key,
        model="llama-3.1-8b-instant",
        temperature=0.3,
    )
    chain = PROMPT | llm
    result = chain.invoke({"text": text[:8000], "num_questions": num_questions})
    return _parse_quiz_json(result.content)
