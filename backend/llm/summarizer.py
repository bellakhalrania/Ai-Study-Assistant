import os
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate

PROMPT = PromptTemplate.from_template("""
You are an expert academic assistant.
Read the course content below and create a Markdown table summary.
Columns must be: | Topic | Key Concepts | Important Details |
Return ONLY the Markdown table, nothing else.

Course content:
{text}
""")

def summarize(text: str) -> str:
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise ValueError("GROQ_API_KEY is not set")
    llm = ChatGroq(
        api_key=api_key,
        model="llama-3.1-8b-instant",
        temperature=0,
    )
    chain = PROMPT | llm
    result = chain.invoke({"text": text[:8000]})
    return result.content
