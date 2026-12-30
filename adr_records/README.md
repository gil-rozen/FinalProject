ADR-000-Version-1-Establishme: 
  *(Accepted, 2026-12-24)* - Establishes the current state of the project as the Version 1 baseline and mandates a formal ADR for every future architectural decision.


ADR-001-Change Of Prompt Format:
  *(Accepted, 2026-12-24)* - Transitions the agent pipeline from single-sentence prompts to structured natural-English specifications as the input baseline for planning and code generation.

ADR-002-Replace Research Agent With Planning Agent:
  *(Accepted, 2026-12-27)* - Replaces the redundant Wikipedia-based research agent with a dedicated planning agent that decomposes user-provided specifications into structured subtasks for code generation.

ADR-003-Deterministic-and-GPA-Evaluation: (Accepted, 2026-12-29):
Replaces the five-game single-run baseline and relative-to-first-run comparison with a 30-run suite (10 games × 3 repetitions) scored 0–100 via deterministic playability (35%), trajectory/AST checks (35%), and Gemini-based GPA semantic metrics (30%).
