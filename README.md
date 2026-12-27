# WeakSpot — Adaptive AI Study Agent

Built for **AI Agent Hackathon 2026 (Cosmicraft Labs)**.

## The Overlooked Problem
Conventional AI study tools and quiz generators fail learners in three overlooked ways:
1. **Static question lists:** Typical MCQ generators create 5–10 fixed questions upfront and treat every student identically, regardless of where they struggle.
2. **No misconception memory:** Plain chatbots rely on fragile chat text rather than structured per-concept state tracking (`correct`, `wrong`, `wrong_streak`, `last_error`, `next_review_turn`).
3. **Unchecked explanations:** Chatbots often invent or drift from the student's actual course notes instead of grounding grading directly in the source material.

## The Solution
**WeakSpot** is a stateful, tool-using **AI Study Agent** powered by **Gemini Interactions API (`gemini-3.5-flash-lite`)** and **Streamlit**. Instead of running a rigid script or generating a static quiz, the agent inspects the student's request and current mastery state on every turn, dynamically chooses which tools to invoke, and switches strategies when a learner struggles.

```
Student Input (notes / answer / request)
          │
          ▼
   Gemini Agent Loop  ◄──────────────────────────────────────┐
   (decides next tool)                                       │
          │                                                  │
          ├── save_concepts()       → populates JSON state   │
          ├── get_next_target()     → spaced-rep selector    ├── tool result
          ├── search_notes()        → source-grounded check  │   returned
          ├── record_attempt()      → logs error & streak    │
          └── export_review_sheet() → builds .md cheat-sheet ┘
          │
          ▼
  Adaptive Response + Transparent Tool Trace + Live UI State
```

## Five Agent Tools
1. **`save_concepts(concepts, replace_existing)`** — Parses loaded notes into 4–8 trackable concepts initialized in structured JSON state.
2. **`search_notes(keyword)`** — Retrieves exact matching excerpts from the student's notes so grading and hints stay grounded.
3. **`get_next_target()`** — Deterministic spaced-repetition priority selector (`weak` & due → `learning` & due → `unseen` → remaining `weak`/`learning` → `mastered`).
4. **`record_attempt(concept_name, is_correct, error_summary)`** — Updates scores, logs the specific misconception, computes the next review turn, and returns `teaching_advice`. After **2 consecutive misses (`wrong_streak >= 2`)**, the agent stops quizzing and shifts to an everyday analogy + guided check question.
5. **`export_review_sheet(include_all)`** — Generates a downloadable Markdown pre-exam review sheet prioritizing weak and learning concepts with logged mistakes and note excerpts.

## Why It's a True AI Agent (Not a Fixed Automation)
- **Quiz request** → `get_next_target` → `search_notes` → asks one grounded question.
- **Student answer** → `search_notes` → `record_attempt` → adapts response based on `wrong_streak`.
- **Concept question** → `search_notes` only (does not log an attempt).
- **Cheat-sheet request** → `export_review_sheet` only (generates downloadable `.md` artifact).

Every assistant message includes an expandable **Agent Decision Trace** showing the exact tool chain, input arguments, and returned state payloads.

## Run Locally
```bash
pip install -r requirements.txt
export GEMINI_API_KEY="your-google-ai-studio-key"
streamlit run app.py
```

## Deploy on Streamlit Community Cloud
1. Push this repository to a **public** GitHub repo.
2. Open `https://share.streamlit.io`, select the repo and `app.py`.
3. Under **Advanced settings → Secrets**, add:
   ```toml
   GEMINI_API_KEY = "your-google-ai-studio-key"
   ```
4. Click **Deploy**.

## Live Submission Links
- **Live App:** `https://weakspot-study-agent.streamlit.app/`
- **Demo Video (<3 min):** `https://youtu.be/Tn4_OxPR9Nc`
