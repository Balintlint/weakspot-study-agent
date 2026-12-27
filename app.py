import html
import json
import os
import re
from typing import Any

import streamlit as st
from google import genai

DEFAULT_MODEL_ID = "gemini-3.5-flash-lite"
MAX_NOTES_CHARS = 20_000
MAX_UPLOAD_BYTES = 200_000
MAX_TOOL_ROUNDS = 6

SAMPLE_NOTES_TITLE = "Microeconomics — Core Exam Notes"
SAMPLE_NOTES = """Microeconomics — Core Exam Notes

1. Price Elasticity of Demand (PED)
Price elasticity of demand measures how strongly quantity demanded responds to a change in price.
Formula: PED = (% change in quantity demanded) / (% change in price).
We interpret the absolute value |PED|:
- If |PED| > 1, demand is elastic (buyers are sensitive to price; e.g., movie tickets or restaurant meals).
- If |PED| < 1, demand is inelastic (buyers are less sensitive to price; e.g., insulin or basic utilities).
- If |PED| = 1, demand is unit elastic.
Total revenue rule: When demand is inelastic, raising price increases total revenue. When demand is elastic, raising price decreases total revenue.

2. Marginal Cost (MC)
Marginal cost is the extra total cost incurred by producing one additional unit of output.
Formula: MC = ΔTC / ΔQ (the change in total cost divided by the change in quantity).
Because fixed costs do not change with output in the short run, marginal cost depends strictly on changes in variable cost.
Profit-maximizing firms in competitive markets produce up to the point where Marginal Revenue equals Marginal Cost (MR = MC).

3. Opportunity Cost
Opportunity cost is the value of the next best alternative forgone when making a choice.
It includes both explicit costs (direct money spent) and implicit costs (forgone income or time).
Example: Attending university costs tuition (explicit) plus the salary you could have earned working full time (implicit).
Sunk costs—past costs that cannot be recovered—are NOT part of opportunity cost and should be ignored in marginal decisions.

4. Law of Diminishing Marginal Returns
In the short run, when at least one input is fixed (such as factory size or machinery), adding successive units of a variable input (such as labor) will eventually lead to smaller and smaller increases in additional output (marginal product).
This happens because workers crowd the fixed equipment, not because newly hired workers are worse than earlier ones.

5. Consumer Surplus
Consumer surplus is the difference between the maximum price a consumer is willing to pay for a good and the actual market price they pay.
Graphically, it is the area below the demand curve and above the market price line, up to the quantity purchased.
A lower market price increases consumer surplus for existing buyers and brings new buyers into the market.

6. Fixed vs. Variable Costs
Fixed costs (FC) do not vary with the level of output in the short run (e.g., rent, insurance, salaried management). They must be paid even if output is zero.
Variable costs (VC) change directly with the level of output (e.g., raw materials, hourly production wages, packaging).
Total Cost is the sum: TC = FC + VC.
"""

SYSTEM_INSTRUCTION = """You are WeakSpot, an adaptive AI Study Agent (NOT a static multiple-choice quiz bot).
Your job is to turn a student's own study notes into a living mastery tracker, diagnose misconceptions from free-text answers, adapt your teaching strategy, and generate targeted review sheets.

Core Decision Rules (choose tools dynamically based on what the user asks — do NOT run the same fixed steps every turn):
1. EXTRACTING NOTES: When the user asks you to analyze/extract concepts from their loaded notes (or when concepts list is empty and notes are available), call `save_concepts` with 4 to 8 distinct core concepts extracted from the notes.
2. QUIZZING: When the user wants a question or says "quiz me" / "next" / "quiz my weakest spot":
   - First call `get_next_target` to pick the highest-priority concept based on spaced-repetition state.
   - Next call `search_notes` for that concept so your question is strictly grounded in their notes.
   - Ask ONE clear question (prefer short free-text, scenario, or calculation questions rather than rote A/B/C/D unless the user requests MCQ). Mention briefly why you selected that concept (e.g., weak spot or unseen).
3. GRADING AN ANSWER: When the user submits an answer to a question:
   - ALWAYS call `search_notes` first to verify facts against the source notes (never rely purely on memory).
   - Then call `record_attempt` with the exact concept name, `is_correct` boolean, and a crisp `error_summary` explaining the specific misconception (empty string if correct).
   - Check the returned `teaching_advice`:
     * If `wrong_streak >= 2`: DO NOT throw another quiz question immediately. Slow down, explain the misconception using a concrete everyday analogy, show the exact rule from the notes, and ask one gentle check question.
     * If `is_correct` is false (first miss): Point out what was right and what was missing using the note excerpt, then offer a quick retry or hint.
     * If `is_correct` is true: Confirm briefly why it is correct, show their updated status/ratio, and offer the next target concept.
4. PURE EXPLANATION: If the user simply asks "explain X simply" or asks a conceptual question without submitting an answer, call `search_notes` and teach clearly. Do NOT call `record_attempt`.
5. WEAK SPOTS / REVIEW SHEET: If the user asks "show my weak spots", "what should I review?", or "create a cheat sheet / review sheet", call `export_review_sheet`. Do NOT call `record_attempt`.
6. LANGUAGE & TONE: Match the user's language (default English). Keep responses crisp, structured, encouraging, and practical. Never invent facts outside the notes without flagging them as an extra analogy.
"""

TOOLS = [
    {
        "type": "function",
        "name": "save_concepts",
        "description": "Saves core concepts extracted from the student's notes into the structured mastery state table.",
        "parameters": {
            "type": "object",
            "properties": {
                "concepts": {
                    "type": "array",
                    "description": "List of 4-8 distinct core concepts from the study notes.",
                    "items": {
                        "type": "object",
                        "properties": {
                            "name": {"type": "string", "description": "Short concept title."},
                            "summary": {
                                "type": "string",
                                "description": "1-sentence definition grounded in the notes.",
                            },
                        },
                        "required": ["name", "summary"],
                    },
                },
                "replace_existing": {
                    "type": "boolean",
                    "description": "If true, replaces previously tracked concepts with this new list.",
                },
            },
            "required": ["concepts"],
        },
    },
    {
        "type": "function",
        "name": "search_notes",
        "description": "Searches the loaded study notes and returns exact matching excerpts so grading and teaching stay grounded.",
        "parameters": {
            "type": "object",
            "properties": {
                "keyword": {
                    "type": "string",
                    "description": "Term, phrase, or concept name to look up in the notes.",
                }
            },
            "required": ["keyword"],
        },
    },
    {
        "type": "function",
        "name": "get_next_target",
        "description": "Selects the highest-priority concept to quiz next using spaced-repetition state (weak/due > learning/due > unseen > mastered).",
        "parameters": {"type": "object", "properties": {}},
    },
    {
        "type": "function",
        "name": "record_attempt",
        "description": "Records a student's graded answer attempt, updates mastery status, schedules next review turn, and returns adaptive teaching advice.",
        "parameters": {
            "type": "object",
            "properties": {
                "concept_name": {
                    "type": "string",
                    "description": "Name of the tested concept.",
                },
                "is_correct": {
                    "type": "boolean",
                    "description": "True if the student's answer is substantively correct.",
                },
                "error_summary": {
                    "type": "string",
                    "description": "Short note describing the misconception if wrong; empty string if correct.",
                },
            },
            "required": ["concept_name", "is_correct", "error_summary"],
        },
    },
    {
        "type": "function",
        "name": "export_review_sheet",
        "description": "Builds a targeted Markdown pre-exam review sheet from weak/learning concepts (or all concepts) and stores it for download.",
        "parameters": {
            "type": "object",
            "properties": {
                "include_all": {
                    "type": "boolean",
                    "description": "If false (default), focuses on weak/learning concepts; if true, includes every tracked concept.",
                }
            },
        },
    },
]


# --- Pure State / Tool Helpers (decoupled from Streamlit widgets for easy testing) ---
def init_state(state: dict[str, Any]) -> None:
    state.setdefault("messages", [])
    state.setdefault("concepts", {})
    state.setdefault("turn", 0)
    state.setdefault("raw_notes", "")
    state.setdefault("notes_title", "")
    state.setdefault("review_sheet_md", "")
    state.setdefault("last_interaction_id", None)
    state.setdefault("pending_prompt", None)
    state.setdefault("last_uploaded_key", None)
    state.setdefault("model_id", DEFAULT_MODEL_ID)


def _match_concept_key(concepts: dict[str, dict[str, Any]], name: str) -> str | None:
    clean = name.strip()
    if not clean:
        return None
    if clean in concepts:
        return clean
    low = clean.lower()
    for key in concepts:
        if key.lower() == low:
            return key
    for key in concepts:
        if low in key.lower() or key.lower() in low:
            return key
    return None


def tool_save_concepts(
    state: dict[str, Any],
    concepts: list[dict[str, Any]],
    replace_existing: bool = True,
) -> dict[str, Any]:
    if not isinstance(concepts, list) or not concepts:
        return {"error": "Provide a non-empty list of concepts."}

    target = {} if replace_existing else dict(state["concepts"])
    turn = state["turn"]
    saved_names = []

    for item in concepts[:12]:
        if not isinstance(item, dict):
            continue
        name = str(item.get("name", "")).strip()
        summary = str(item.get("summary", "")).strip()
        if not name:
            continue
        existing = target.get(name)
        if existing and not replace_existing:
            existing["summary"] = summary or existing.get("summary", "")
        else:
            target[name] = {
                "summary": summary,
                "status": "unseen",
                "correct": 0,
                "wrong": 0,
                "wrong_streak": 0,
                "last_error": None,
                "next_review_turn": turn + 1,
            }
        saved_names.append(name)

    state["concepts"] = target
    return {
        "saved_count": len(saved_names),
        "concepts": saved_names,
        "total_tracked": len(target),
    }


def _split_note_sections(raw_notes: str) -> list[str]:
    blocks = [b.strip() for b in re.split(r"\n\s*\n+", raw_notes.strip()) if b.strip()]
    return blocks if blocks else ([raw_notes.strip()] if raw_notes.strip() else [])


def tool_search_notes(state: dict[str, Any], keyword: str) -> dict[str, Any]:
    raw_notes = state.get("raw_notes", "").strip()
    if not raw_notes:
        return {
            "found": False,
            "message": "No study notes are loaded yet. Ask the user to paste, upload, or load sample notes.",
            "excerpts": [],
        }

    query = keyword.strip().lower()
    sections = _split_note_sections(raw_notes)
    if not query:
        return {"found": True, "keyword": keyword, "excerpts": sections[:3]}

    tokens = [t for t in re.findall(r"[a-zA-Z0-9áéíóöőúüűÁÉÍÓÖŐÚÜŰ]+", query) if len(t) >= 2]
    scored: list[tuple[int, str]] = []
    for sec in sections:
        sec_low = sec.lower()
        score = 0
        if query in sec_low:
            score += 5
        for tok in tokens:
            if tok in sec_low:
                score += 1
        if score > 0:
            scored.append((score, sec))

    scored.sort(key=lambda pair: pair[0], reverse=True)
    if not scored:
        return {
            "found": False,
            "keyword": keyword,
            "excerpts": [],
            "message": f"No exact section matched '{keyword}'. Try a shorter keyword.",
        }

    return {
        "found": True,
        "keyword": keyword,
        "match_count": len(scored),
        "excerpts": [sec[:700] for _, sec in scored[:3]],
    }


def tool_get_next_target(state: dict[str, Any]) -> dict[str, Any]:
    concepts = state.get("concepts", {})
    if not concepts:
        return {
            "concept": None,
            "reason": "No concepts tracked yet. Extract concepts from the loaded notes using `save_concepts` first.",
        }

    turn = state["turn"]

    weak_due = []
    learning_due = []
    unseen = []
    weak_any = []
    learning_any = []
    mastered = []

    for name, info in concepts.items():
        status = info.get("status", "unseen")
        due = info.get("next_review_turn", 0) <= turn + 1
        entry = (name, info)
        if status == "weak":
            weak_any.append(entry)
            if due:
                weak_due.append(entry)
        elif status == "learning":
            learning_any.append(entry)
            if due:
                learning_due.append(entry)
        elif status == "unseen":
            unseen.append(entry)
        else:
            mastered.append(entry)

    def pick(bucket: list[tuple[str, dict[str, Any]]], reason: str, sort_by_wrong: bool = False):
        if sort_by_wrong:
            bucket.sort(key=lambda pair: (-pair[1].get("wrong", 0), pair[1].get("next_review_turn", 0)))
        else:
            bucket.sort(key=lambda pair: pair[1].get("next_review_turn", 0))
        name, info = bucket[0]
        return {
            "concept": name,
            "status": info.get("status"),
            "correct": info.get("correct", 0),
            "wrong": info.get("wrong", 0),
            "wrong_streak": info.get("wrong_streak", 0),
            "last_error": info.get("last_error"),
            "summary": info.get("summary", ""),
            "current_turn": turn,
            "reason": reason,
        }

    if weak_due:
        return pick(weak_due, "Weak spot due for spaced-repetition review.", sort_by_wrong=True)
    if learning_due:
        return pick(learning_due, "Learning concept due for reinforcement.")
    if unseen:
        return pick(unseen, "Unseen concept — introducing new material from notes.")
    if weak_any:
        return pick(weak_any, "Prioritizing remaining weak spot.", sort_by_wrong=True)
    if learning_any:
        return pick(learning_any, "Continuing reinforcement on learning concept.")
    return pick(mastered, "All concepts mastered — selecting oldest mastered concept for refresh.")


def tool_record_attempt(
    state: dict[str, Any],
    concept_name: str,
    is_correct: bool,
    error_summary: str = "",
) -> dict[str, Any]:
    concepts = state["concepts"]
    matched_key = _match_concept_key(concepts, concept_name)
    if not matched_key:
        matched_key = concept_name.strip() or "General Concept"
        concepts[matched_key] = {
            "summary": "",
            "status": "unseen",
            "correct": 0,
            "wrong": 0,
            "wrong_streak": 0,
            "last_error": None,
            "next_review_turn": state["turn"] + 1,
        }

    state["turn"] += 1
    turn = state["turn"]
    entry = concepts[matched_key]

    if is_correct:
        entry["correct"] += 1
        entry["wrong_streak"] = 0
        if entry["correct"] >= 2 and entry["correct"] > entry["wrong"]:
            entry["status"] = "mastered"
            entry["next_review_turn"] = turn + 6
            advice = "Great mastery! Acknowledge briefly and move on to the next target concept."
        else:
            entry["status"] = "learning"
            entry["next_review_turn"] = turn + 4
            advice = "Correct! Reinforce why briefly and offer the next question."
    else:
        entry["wrong"] += 1
        entry["wrong_streak"] += 1
        entry["last_error"] = error_summary.strip() or "Incorrect answer."
        entry["status"] = "weak"
        entry["next_review_turn"] = turn + 2
        if entry["wrong_streak"] >= 2:
            advice = (
                "STRUGGLE DETECTED (2+ consecutive misses): Do NOT ask another quiz right away. "
                "Slow down, explain the misconception using a simple everyday analogy, quote the core rule "
                "from the notes, and ask one gentle check question."
            )
        else:
            advice = (
                "First miss on this concept: gently pinpoint the exact gap using the study notes and "
                "offer a hint or simpler retry."
            )

    return {
        "concept": matched_key,
        "turn": turn,
        "is_correct": bool(is_correct),
        "new_status": entry["status"],
        "score": f"{entry['correct']}/{entry['correct'] + entry['wrong']}",
        "wrong_streak": entry["wrong_streak"],
        "next_review_turn": entry["next_review_turn"],
        "last_error": entry["last_error"],
        "teaching_advice": advice,
    }


def tool_export_review_sheet(state: dict[str, Any], include_all: bool = False) -> dict[str, Any]:
    concepts = state.get("concepts", {})
    if not concepts:
        return {"error": "No concepts tracked yet. Load and analyze notes first."}

    title = state.get("notes_title") or "Study Session"
    lines = [
        f"# WeakSpot Pre-Exam Review Sheet — {title}",
        "",
        f"*Generated at Turn {state.get('turn', 0)}*",
        "",
    ]

    status_rank = {"weak": 0, "learning": 1, "unseen": 2, "mastered": 3}
    items = sorted(
        concepts.items(),
        key=lambda pair: (status_rank.get(pair[1].get("status", "unseen"), 2), -pair[1].get("wrong", 0)),
    )

    selected = []
    for name, info in items:
        if include_all or info.get("status") in ("weak", "learning"):
            selected.append((name, info))

    if not selected:
        selected = items
        lines.append("> No weak or in-progress concepts yet — showing all tracked concepts.")
        lines.append("")

    for name, info in selected:
        status = info.get("status", "unseen").upper()
        total = info.get("correct", 0) + info.get("wrong", 0)
        lines.append(f"## {name} — `{status}` ({info.get('correct', 0)}/{total} correct)")
        if info.get("summary"):
            lines.append(f"- **Core idea:** {info['summary']}")
        if info.get("last_error"):
            lines.append(f"- **Your recurring mistake:** {info['last_error']}")
        match = tool_search_notes(state, name)
        if match.get("found") and match.get("excerpts"):
            snippet = match["excerpts"][0].replace("\n", " ")
            if len(snippet) > 320:
                snippet = snippet[:317] + "..."
            lines.append(f"- **From your notes:** {snippet}")
        lines.append("")

    sheet_md = "\n".join(lines).strip() + "\n"
    state["review_sheet_md"] = sheet_md
    return {
        "included_concepts": [name for name, _ in selected],
        "count": len(selected),
        "saved_to_tab": "Review Sheet",
        "review_sheet_markdown": sheet_md,
    }


def dispatch_tool(state: dict[str, Any], name: str, args: dict[str, Any]) -> dict[str, Any]:
    tool_map = {
        "save_concepts": tool_save_concepts,
        "search_notes": tool_search_notes,
        "get_next_target": tool_get_next_target,
        "record_attempt": tool_record_attempt,
        "export_review_sheet": tool_export_review_sheet,
    }
    fn = tool_map.get(name)
    if not fn:
        return {"error": f"Unknown tool: {name}"}
    try:
        return fn(state, **(args or {}))
    except TypeError as exc:
        return {"error": f"Invalid arguments for '{name}': {exc}"}
    except Exception as exc:
        return {"error": f"Tool '{name}' failed: {exc}"}


# --- Interactions API helpers ---
def _extract_function_calls(interaction: Any) -> list[dict[str, Any]]:
    raw_items = getattr(interaction, "steps", None)
    if raw_items is None:
        raw_items = getattr(interaction, "outputs", None) or []

    calls = []
    for item in raw_items:
        item_type = getattr(item, "type", None)
        if item_type == "function_call":
            raw_args = getattr(item, "arguments", None)
            if raw_args is None:
                raw_args = getattr(item, "args", None) or {}
            if isinstance(raw_args, str):
                try:
                    raw_args = json.loads(raw_args)
                except json.JSONDecodeError:
                    raw_args = {}
            call_id = getattr(item, "id", None) or getattr(item, "call_id", None) or ""
            calls.append(
                {
                    "name": getattr(item, "name", ""),
                    "args": raw_args if isinstance(raw_args, dict) else {},
                    "id": call_id,
                }
            )
    return calls


def _extract_output_text(interaction: Any) -> str:
    text = getattr(interaction, "output_text", None)
    if text:
        return str(text)

    parts = []
    for attr in ("outputs", "steps"):
        raw_items = getattr(interaction, attr, None) or []
        for item in raw_items:
            if getattr(item, "type", None) == "text" and getattr(item, "text", None):
                parts.append(str(item.text))
        if parts:
            break
    return "\n\n".join(parts).strip() or "No response text was returned by the model."


def run_agent(
    client: Any,
    state: dict[str, Any],
    user_prompt: str,
    model_id: str,
    include_notes_context: bool = False,
) -> tuple[str, list[dict[str, Any]]]:
    effective_prompt = user_prompt
    if include_notes_context and state.get("raw_notes"):
        effective_prompt = (
            f"{user_prompt}\n\n"
            f"--- LOADED STUDY NOTES ({state.get('notes_title') or 'Notes'}) ---\n"
            f"{state['raw_notes'][:MAX_NOTES_CHARS]}"
        )

    kwargs: dict[str, Any] = {
        "model": model_id.strip() or DEFAULT_MODEL_ID,
        "system_instruction": SYSTEM_INSTRUCTION,
        "input": effective_prompt,
        "tools": TOOLS,
    }
    if state.get("last_interaction_id"):
        kwargs["previous_interaction_id"] = state["last_interaction_id"]

    interaction = client.interactions.create(**kwargs)
    trace: list[dict[str, Any]] = []

    for _ in range(MAX_TOOL_ROUNDS):
        fc_list = _extract_function_calls(interaction)
        if not fc_list:
            break

        results = []
        for call in fc_list:
            output = dispatch_tool(state, call["name"], call["args"])
            trace.append(
                {
                    "tool": call["name"],
                    "args": call["args"],
                    "result": output,
                }
            )
            results.append(
                {
                    "type": "function_result",
                    "name": call["name"],
                    "call_id": call["id"],
                    "result": [{"type": "text", "text": json.dumps(output, ensure_ascii=False)}],
                }
            )

        interaction = client.interactions.create(
            model=model_id.strip() or DEFAULT_MODEL_ID,
            system_instruction=SYSTEM_INSTRUCTION,
            previous_interaction_id=interaction.id,
            tools=TOOLS,
            input=results,
        )

    state["last_interaction_id"] = getattr(interaction, "id", None)
    return _extract_output_text(interaction), trace


def get_api_key() -> str:
    try:
        if "GEMINI_API_KEY" in st.secrets:
            return str(st.secrets["GEMINI_API_KEY"]).strip()
    except Exception:
        pass
    return os.getenv("GEMINI_API_KEY", "").strip()


def status_badge(status: str) -> tuple[str, str, str]:
    mapping = {
        "weak": ("WEAK", "#FEE2E2", "#991B1B"),
        "learning": ("LEARNING", "#FEF3C7", "#92400E"),
        "mastered": ("MASTERED", "#DCFCE7", "#166534"),
        "unseen": ("UNSEEN", "#E2E8F0", "#334155"),
    }
    return mapping.get(status, mapping["unseen"])


def render_concept_sidebar(concepts: dict[str, dict[str, Any]]) -> None:
    if not concepts:
        st.info("Load notes and click **Analyze Notes** to build your live concept mastery map.")
        return

    order = {"weak": 0, "learning": 1, "unseen": 2, "mastered": 3}
    sorted_items = sorted(
        concepts.items(),
        key=lambda pair: (order.get(pair[1].get("status", "unseen"), 2), -pair[1].get("wrong", 0)),
    )

    for name, info in sorted_items:
        label, bg, fg = status_badge(info.get("status", "unseen"))
        correct = info.get("correct", 0)
        wrong = info.get("wrong", 0)
        total = correct + wrong
        pct = int(round((correct / total) * 100)) if total else 0
        safe_name = html.escape(name)
        error_html = ""
        if info.get("last_error") and info.get("status") == "weak":
            safe_err = html.escape(str(info["last_error"])[:110])
            error_html = f'<div style="font-size:0.74rem;color:#991B1B;margin-top:4px;">Misconception: {safe_err}</div>'

        st.markdown(
            f"""
            <div style="border:1px solid #E2E8F0;border-radius:10px;padding:10px 12px;margin-bottom:8px;background:#FFFFFF;">
              <div style="display:flex;justify-content:space-between;align-items:center;gap:6px;">
                <span style="font-weight:600;font-size:0.86rem;color:#0F172A;">{safe_name}</span>
                <span style="background:{bg};color:{fg};font-size:0.68rem;font-weight:700;padding:2px 7px;border-radius:999px;white-space:nowrap;">{label}</span>
              </div>
              <div style="font-size:0.75rem;color:#475569;margin-top:4px;">
                Score: <b>{correct}/{total}</b> &nbsp;•&nbsp; Next review: Turn {info.get('next_review_turn', 1)}
              </div>
              {error_html}
            </div>
            """,
            unsafe_allow_html=True,
        )
        if total > 0:
            st.progress(pct / 100)


def main() -> None:
    st.set_page_config(
        page_title="WeakSpot — Adaptive AI Study Agent",
        page_icon="🎯",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    init_state(st.session_state)

    st.markdown(
        """
        <style>
        .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }
        div[data-testid="stMetric"] {
            background: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 12px;
            padding: 12px 16px;
        }
        div[data-testid="stMetric"] * {
            color: #0F172A !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


    # --- Sidebar ---
    with st.sidebar:
        st.markdown("## 🎯 WeakSpot")
        st.caption("Adaptive Weakness-Hunter AI Study Agent")

        secret_key = get_api_key()
        if secret_key:
            api_key = secret_key
            st.success("API key configured", icon="✅")
        else:
            api_key = st.text_input(
                "Gemini API Key",
                type="password",
                help="Get a free API key in Google AI Studio (aistudio.google.com). Never commit keys to GitHub.",
            ).strip()

        st.divider()
        st.markdown("### 1. Study Notes")

        if st.button("⚡ Load Sample Notes & Analyze", use_container_width=True, type="primary"):
            st.session_state.raw_notes = SAMPLE_NOTES
            st.session_state.notes_title = SAMPLE_NOTES_TITLE
            st.session_state.concepts = {}
            st.session_state.turn = 0
            st.session_state.review_sheet_md = ""
            st.session_state.last_interaction_id = None
            st.session_state.messages = []
            if api_key:
                st.session_state.pending_prompt = {
                    "text": "Analyze my study notes and extract the core concepts into my mastery tracker, then briefly introduce what we'll master.",
                    "include_notes": True,
                }
                st.rerun()
            else:
                st.toast("Sample notes loaded! Enter your Gemini API key above, then click Analyze Notes.")

        uploaded = st.file_uploader("Or upload .txt / .md notes", type=["txt", "md"])
        if uploaded is not None:
            raw_bytes = uploaded.getvalue()
            upload_key = f"{uploaded.name}:{len(raw_bytes)}"
            if upload_key != st.session_state.last_uploaded_key:
                if len(raw_bytes) > MAX_UPLOAD_BYTES:
                    st.error("File too large (max 200 KB).")
                else:
                    try:
                        decoded = raw_bytes.decode("utf-8")
                    except UnicodeDecodeError:
                        decoded = raw_bytes.decode("latin-1", errors="replace")
                    st.session_state.raw_notes = decoded[:MAX_NOTES_CHARS]
                    st.session_state.notes_title = uploaded.name
                    st.session_state.last_uploaded_key = upload_key

        pasted_notes = st.text_area(
            "Notes preview / paste directly",
            value=st.session_state.raw_notes,
            height=130,
            placeholder="Paste lecture notes or exam definitions here...",
        )
        if pasted_notes != st.session_state.raw_notes:
            st.session_state.raw_notes = pasted_notes[:MAX_NOTES_CHARS]
            if not st.session_state.notes_title:
                st.session_state.notes_title = "Pasted Study Notes"

        if st.button("🧠 Analyze Notes (Extract Concepts)", use_container_width=True):
            if not st.session_state.raw_notes.strip():
                st.warning("Paste or upload notes first (or load sample notes).")
            elif not api_key:
                st.error("Please add your Gemini API key first.")
            else:
                st.session_state.concepts = {}
                st.session_state.turn = 0
                st.session_state.last_interaction_id = None
                st.session_state.pending_prompt = {
                    "text": "Extract the 4 to 8 core concepts from my loaded study notes and save them into my mastery tracker.",
                    "include_notes": True,
                }
                st.rerun()

        st.divider()
        st.markdown("### 2. Live Weakness Map")
        render_concept_sidebar(st.session_state.concepts)

        st.divider()
        with st.expander("Advanced Settings"):
            st.session_state.model_id = st.text_input(
                "Gemini Model ID",
                value=st.session_state.model_id,
                help="Default uses gemini-3.8-flash. Change if your AI Studio account uses a different model ID.",
            )
            auto_expand = st.checkbox("Auto-expand latest Agent Trace", value=True)
            if st.button("Reset Entire Session", use_container_width=True):
                for key in (
                    "messages",
                    "concepts",
                    "turn",
                    "raw_notes",
                    "notes_title",
                    "review_sheet_md",
                    "last_interaction_id",
                    "pending_prompt",
                    "last_uploaded_key",
                ):
                    st.session_state.pop(key, None)
                st.rerun()

    # --- Header & Live KPI Row ---
    st.markdown("# WeakSpot — Adaptive AI Study Agent")
    st.caption(
        "Unlike static MCQ quizzes, WeakSpot tracks concept-level misconceptions in structured state, "
        "grounds every grading check in your own notes, and decides dynamically whether to quiz, teach with an analogy, or generate a review sheet."
    )

    concepts = st.session_state.concepts
    total_c = len(concepts)
    weak_c = sum(1 for v in concepts.values() if v.get("status") == "weak")
    mastered_c = sum(1 for v in concepts.values() if v.get("status") == "mastered")
    total_correct = sum(v.get("correct", 0) for v in concepts.values())
    total_attempts = sum(v.get("correct", 0) + v.get("wrong", 0) for v in concepts.values())
    acc_str = f"{int(round((total_correct / total_attempts) * 100))}%" if total_attempts else "—"

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Concepts Tracked", total_c)
    k2.metric("Weak Spots", weak_c)
    k3.metric("Mastered", mastered_c)
    k4.metric("Session Accuracy", acc_str)

    tab_chat, tab_state, tab_sheet = st.tabs(
        ["💬 Study Agent", "🧠 State & Notes (JSON)", "📄 Review Sheet"]
    )

    # --- Tab 1: Study Agent ---
    with tab_chat:
        if not concepts and not st.session_state.raw_notes.strip():
            st.info(
                "**Quick start (for judges & demo):** Click **⚡ Load Sample Notes & Analyze** in the left sidebar "
                "to load a Microeconomics note set and watch the agent extract concepts via tool calling."
            )

        qcols = st.columns(4)
        quick_actions = [
            ("🎯 Quiz my weakest spot", "Quiz me on my highest-priority concept right now."),
            ("💡 Explain simply", "Explain the concept we are currently focusing on using a simple everyday analogy."),
            ("📊 Show weak spots", "Summarize my current weak spots and recommend what to review first."),
            ("📄 Build review sheet", "Export a pre-exam Markdown review sheet focused on my weak and learning concepts."),
        ]
        clicked_prompt = None
        for col, (btn_label, btn_prompt) in zip(qcols, quick_actions):
            if col.button(btn_label, use_container_width=True):
                clicked_prompt = btn_prompt

        last_assistant_idx = max(
            (i for i, m in enumerate(st.session_state.messages) if m["role"] == "assistant"),
            default=-1,
        )

        for idx, msg in enumerate(st.session_state.messages):
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])
                trace = msg.get("trace") or []
                if trace:
                    chain = " → ".join(item["tool"] for item in trace)
                    st.caption(f"Tool chain: `{chain}`")
                    with st.expander(
                        f"🔍 Agent Decision Trace ({len(trace)} tool call{'s' if len(trace) != 1 else ''})",
                        expanded=auto_expand and idx == last_assistant_idx,
                    ):
                        for step_num, item in enumerate(trace, start=1):
                            st.markdown(f"**Step {step_num}: `{item['tool']}`**")
                            c_arg, c_res = st.columns(2)
                            with c_arg:
                                st.caption("Arguments")
                                st.json(item["args"])
                            with c_res:
                                st.caption("Tool Result")
                                st.json(item["result"])

        typed_input = st.chat_input("Answer a question, ask for a quiz, or request a review sheet...")

        pending = st.session_state.pending_prompt
        st.session_state.pending_prompt = None

        active_text = None
        include_notes = False
        if pending:
            active_text = pending["text"]
            include_notes = pending["include_notes"]
        elif clicked_prompt:
            active_text = clicked_prompt
        elif typed_input:
            active_text = typed_input

        if active_text:
            if not api_key:
                st.error("Missing Gemini API key. Add GEMINI_API_KEY in Streamlit secrets or in the sidebar.")
                st.stop()

            st.session_state.messages.append({"role": "user", "content": active_text})
            with st.chat_message("user"):
                st.markdown(active_text)

            with st.chat_message("assistant"):
                with st.spinner("Agent planning and invoking tools..."):
                    try:
                        client = genai.Client(api_key=api_key)
                        reply, trace = run_agent(
                            client=client,
                            state=st.session_state,
                            user_prompt=active_text,
                            model_id=st.session_state.model_id,
                            include_notes_context=include_notes,
                        )
                        st.session_state.messages.append(
                            {"role": "assistant", "content": reply, "trace": trace}
                        )
                        st.rerun()
                    except Exception as exc:
                        err_str = str(exc)
                        st.error(f"Agent error: {err_str}")
                        if "429" in err_str or "RESOURCE_EXHAUSTED" in err_str:
                            st.info(
                                "Rate limit reached on the API free tier. Wait ~15–20 seconds and try again."
                            )
                        elif "interaction" in err_str.lower() and st.session_state.last_interaction_id:
                            st.info("Try clicking **Reset Entire Session** in Advanced Settings to start a fresh interaction.")

    # --- Tab 2: Structured JSON State & Notes ---
    with tab_state:
        st.markdown("### Live Agent Memory (`concepts` state table)")
        st.caption(
            "Unlike chat-only bots that rely on vague conversation history, WeakSpot maintains explicit per-concept "
            "mastery, error summaries, wrong streaks, and spaced-repetition due turns."
        )
        state_snapshot = {
            "turn": st.session_state.turn,
            "notes_title": st.session_state.notes_title,
            "concepts": st.session_state.concepts,
        }
        st.json(state_snapshot)
        st.download_button(
            "⬇️ Download State JSON",
            data=json.dumps(state_snapshot, indent=2, ensure_ascii=False),
            file_name="weakspot_state.json",
            mime="application/json",
        )

        st.divider()
        st.markdown("### Loaded Source Notes")
        if st.session_state.raw_notes:
            st.text_area("Current notes (read-only)", value=st.session_state.raw_notes, height=260, disabled=True)
        else:
            st.info("No notes loaded yet.")

    # --- Tab 3: Review Sheet ---
    with tab_sheet:
        st.markdown("### Pre-Exam Review Cheat-Sheet")
        if st.button("🔄 Refresh Review Sheet from Current State"):
            result = tool_export_review_sheet(st.session_state, include_all=False)
            if result.get("error"):
                st.warning(result["error"])
            else:
                st.success(f"Updated review sheet with {result['count']} concept(s).")

        if st.session_state.review_sheet_md:
            st.download_button(
                "⬇️ Download Review Sheet (.md)",
                data=st.session_state.review_sheet_md,
                file_name="weakspot_review_sheet.md",
                mime="text/markdown",
                type="primary",
            )
            st.divider()
            st.markdown(st.session_state.review_sheet_md)
        else:
            st.info(
                "Ask the agent to **Build review sheet** (or click the button above after analyzing notes) "
                "to generate a targeted Markdown cheat-sheet based on your weak spots."
            )


if __name__ == "__main__":
    main()
