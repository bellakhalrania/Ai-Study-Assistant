import json
import os
import re

from langchain_core.prompts import PromptTemplate
from langchain_groq import ChatGroq

PROMPT = PromptTemplate.from_template("""
You are an expert teacher. Read the course content and create a SIMPLE, easy-to-read learning schema.

The student must understand the course structure in 30 seconds. Keep it minimal and clear.

Return in this EXACT plain-text format (not JSON):

TITLE: <course title, max 6 words>
OVERVIEW: <ONE short sentence in French: what this course is about>
STEPS:
1. <first step to study, max 8 words>
2. <second step, max 8 words>
3. <third step, max 8 words>
4. <fourth step, max 8 words>
DIAGRAM:
flowchart TB
    COURS --> T1["Theme 1"]
    COURS --> T2["Theme 2"]
    COURS --> T3["Theme 3"]
    T1 --> T1a["Key point"]
    T2 --> T2a["Key point"]
    T3 --> T3a["Key point"]

Strict diagram rules:
- Line 1 after DIAGRAM must be ONLY: flowchart TB (nothing else on that line)
- Use ONLY these node IDs: COURS, T1, T2, T3, T4, T1a, T1b, T2a, T2b, T3a, T3b, T4a, T4b
- Every arrow line format: ID --> ID["label with max 5 words"]
- Labels MUST be inside double quotes
- Exactly 3 main themes T1 T2 T3, each with 1 sub-point
- NO text outside quotes on arrow lines
- Write labels in French if the source is French

Course content:
{text}
""")


def _sanitize_label(label: str) -> str:
    label = re.sub(r"\s+", " ", (label or "").strip())
    label = label.replace('"', "'").replace("[", "").replace("]", "")
    label = re.sub(r"[{}|<>]", "", label)
    words = label.split()[:6]
    return " ".join(words) if words else "Point cle"


def _parse_node_token(token: str) -> tuple[str | None, str | None]:
    token = token.strip()
    m = re.match(
        r"^([A-Za-z][A-Za-z0-9_]*)\s*(?:\[\s*\"?(.+?)\"?\s*\]|\(\s*\"?(.+?)\"?\s*\))?$",
        token,
    )
    if m:
        return m.group(1), (m.group(2) or m.group(3) or "").strip()
    m = re.match(r"^([A-Za-z][A-Za-z0-9_]*)$", token)
    if m:
        return m.group(1), None
    return None, token if token else None


def _repair_flowchart(diagram: str, default_title: str = "Sujet du cours") -> str:
    diagram = diagram.strip()
    low = diagram.lower()
    if "flowchart" in low:
        diagram = diagram[low.index("flowchart") :]

    header_extra = ""
    edges: list[tuple[str, str, str]] = []
    seen_ids: dict[str, str] = {}

    for raw in diagram.splitlines():
        line = raw.strip()
        if not line:
            continue

        if line.lower().startswith("flowchart"):
            m = re.match(r"^(flowchart\s+(?:TB|TD|LR|RL))\s*(.*)$", line, re.IGNORECASE)
            if m and m.group(2).strip():
                header_extra = m.group(2).strip()
            continue

        if "-->" not in line:
            continue

        left_s, right_s = line.split("-->", 1)
        left_id, left_label = _parse_node_token(left_s)
        right_id, right_label = _parse_node_token(right_s)

        if not left_id or not right_id:
            continue

        label = right_label or left_label or right_id
        label = _sanitize_label(label)
        seen_ids.setdefault(right_id, label)
        if left_label:
            seen_ids.setdefault(left_id, _sanitize_label(left_label))
        edges.append((left_id, right_id, label))

    if not edges:
        title = _sanitize_label(default_title or header_extra)
        return "\n".join(
            [
                "flowchart TB",
                f'    COURS["{title}"]',
                f'    COURS --> T1["Theme 1"]',
                f'    COURS --> T2["Theme 2"]',
                f'    COURS --> T3["Theme 3"]',
            ]
        )

    cours_label = _sanitize_label(
        seen_ids.get("COURS") or header_extra or default_title or "Sujet du cours"
    )
    if "COURS" not in seen_ids:
        seen_ids["COURS"] = cours_label

    out = ["flowchart TB", f'    COURS["{cours_label}"]']
    for src, dst, label in edges:
        out.append(f'    {src} --> {dst}["{_sanitize_label(label)}"]')

    if sum(1 for s, _, _ in edges if s == "COURS") == 0:
        themes = sorted({d for s, d, _ in edges if re.match(r"^T\d+$", d)})
        for t in themes[:4]:
            lbl = _sanitize_label(seen_ids.get(t, t))
            out.append(f'    COURS --> {t}["{lbl}"]')

    if sum(1 for ln in out if "-->" in ln) < 3:
        raise ValueError("Invalid schema: too few connections after repair")

    return "\n".join(out)


def _normalize_diagram(diagram: str, default_title: str = "") -> str:
    return _repair_flowchart(diagram, default_title)


def _parse_steps(text: str) -> list[str]:
    block = re.search(r"^STEPS:\s*([\s\S]+?)(?=^DIAGRAM:|\Z)", text, re.MULTILINE | re.IGNORECASE)
    if not block:
        return []
    steps = []
    for line in block.group(1).strip().splitlines():
        m = re.match(r"^\d+[\.\)]\s*(.+)$", line.strip())
        if m:
            steps.append(m.group(1).strip()[:80])
    return steps[:6]


def _parse_structured_text(raw: str) -> dict:
    text = raw.strip()
    title_m = re.search(r"^TITLE:\s*(.+)$", text, re.MULTILINE | re.IGNORECASE)
    overview_m = re.search(
        r"^OVERVIEW:\s*(.+?)(?=^STEPS:|\Z)",
        text,
        re.MULTILINE | re.DOTALL | re.IGNORECASE,
    )
    title = title_m.group(1).strip() if title_m else "Schéma du cours"
    overview = overview_m.group(1).strip().replace("\n", " ") if overview_m else ""
    steps = _parse_steps(text)

    fence = re.search(r"```(?:mermaid)?\s*([\s\S]*?)```", text)
    if fence and "flowchart" in fence.group(1).lower():
        diagram = _normalize_diagram(fence.group(1), title)
        return _build_result(title, overview, diagram, steps)

    diagram_m = re.search(r"^DIAGRAM:\s*([\s\S]+)$", text, re.MULTILINE | re.IGNORECASE)
    if diagram_m:
        diagram = _normalize_diagram(diagram_m.group(1), title)
        return _build_result(title, overview, diagram, steps)

    flow_m = re.search(r"(flowchart\s+[\s\S]+)", text, re.IGNORECASE)
    if flow_m:
        diagram = _normalize_diagram(flow_m.group(1), title)
        return _build_result(title, overview, diagram, steps)

    raise ValueError("Invalid schema format: missing TITLE/DIAGRAM blocks")


def _parse_json_fallback(raw: str) -> dict:
    text = raw.strip()
    fence = re.search(r"```(?:json)?\s*([\s\S]*?)```", text)
    if fence:
        text = fence.group(1).strip()
    data = json.loads(text)
    title = str(data.get("title") or "Schéma du cours").strip()[:80]
    overview = str(data.get("overview") or "").strip()[:400]
    diagram = _normalize_diagram(str(data.get("diagram") or ""), title)
    steps = data.get("steps") if isinstance(data.get("steps"), list) else []
    return _build_result(title, overview, diagram, [str(s)[:80] for s in steps[:6]])


def _build_result(title: str, overview: str, diagram: str, steps: list[str]) -> dict:
    arrows = diagram.count("-->")
    return {
        "title": title[:80] or "Schéma du cours",
        "overview": overview[:400],
        "mindmap": diagram,
        "steps": steps,
        "node_count": arrows + 1,
    }


def _parse_mindmap_response(raw: str) -> dict:
    text = raw.strip()
    if not text:
        raise ValueError("Empty model response")
    try:
        return _parse_structured_text(text)
    except ValueError:
        pass
    try:
        if text.lstrip().startswith("{"):
            return _parse_json_fallback(text)
    except (json.JSONDecodeError, ValueError):
        pass
    raise ValueError("Could not parse schema from model response")


def generate_mindmap(text: str) -> dict:
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise ValueError("GROQ_API_KEY is not set")
    llm = ChatGroq(
        api_key=api_key,
        model="llama-3.1-8b-instant",
        temperature=0.15,
    )
    chain = PROMPT | llm
    result = chain.invoke({"text": text[:8000]})
    return _parse_mindmap_response(result.content)
