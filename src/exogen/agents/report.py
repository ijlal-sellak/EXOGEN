"""Deterministic reports whose numeric findings are read from the evidence ledger."""

import json
from pathlib import Path

from .schemas import ResearchState


def write_report(state: ResearchState, directory: Path) -> dict[str, str]:
    """Publish the blind assessment and the separate benchmark from validated state."""
    def save(name: str, payload) -> str:
        path = directory / name
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                             encoding="utf-8")
        temporary.replace(path)
        return str(path)

    directory.mkdir(parents=True, exist_ok=True)
    keys = {
        "report": directory / "research_report.md",
        "json": directory / "research_report.json",
        "trace": directory / "decision_trace.json",
        "ledger": directory / "evidence_ledger.json",
        "hypotheses": directory / "hypotheses.json",
    }
    state.report_paths = {key: str(path) for key, path in keys.items()}
    rows = [item.model_dump(mode="json") for item in state.evidence_records]
    hypotheses = [item.model_dump(mode="json") for item in state.hypothesis_states]
    summary = {
        "research_id": state.research_id, "objective": state.user_objective, "target": state.target,
        "tic_id": state.target_identifier, "sector": state.sector, "available_sectors": state.observation_sectors,
        "blind_assessment": state.final_assessment, "blind_frozen": state.blind_frozen,
        "stopping_reason": state.stopping_reason, "elapsed_seconds": state.elapsed_seconds,
        "provider": state.provider, "model": state.model, "fallback_used": state.fallback_used,
        "provider_events": [row for row in state.decision_history
                            if row.get("event") == "provider" and row.get("outcome") != "accepted"],
        "llm_calls": state.llm_calls, "tool_calls": state.tool_calls,
        "resource_budget": state.resource_budget.model_dump(mode="json"),
        "executed_tools": state.executed_tools, "initial_plan": state.plan_revisions[0].model_dump(mode="json")
        if state.plan_revisions else None,
        "plan_revisions": [plan.model_dump(mode="json") for plan in state.plan_revisions[1:]],
        "data_references": state.astronomical_data_references, "artifact_hashes": state.artifacts_sha256,
        "detection": state.detection_results.model_dump(mode="json") if state.detection_results else None,
        "blind_evidence": [row for row in rows if row["tool"] != "compare_published_reference"],
        "hypotheses": hypotheses, "unresolved_questions": state.unresolved_questions,
        "benchmark": state.benchmark, "report_paths": state.report_paths,
    }
    save("research_report.json", summary)
    save("decision_trace.json", state.decision_history)
    save("evidence_ledger.json", rows)
    save("hypotheses.json", {"current": hypotheses,
                            "revisions": [[h.model_dump(mode="json") for h in revision]
                                          for revision in state.hypothesis_revisions]})

    mode = ("deterministic fallback" if state.fallback_used else
            "deterministic policy (no LLM)" if state.provider == "deterministic" else state.provider)
    lines = [
        f"# {state.target} research session", "",
        f"**Blind assessment** {state.final_assessment or 'insufficient_evidence'}", "",
        f"Objective — {state.user_objective}", "",
        f"Research ID `{state.research_id}`. TIC {state.target_identifier or 'unavailable'}, "
        f"TESS sector {state.sector or 'unavailable'}.", "",
        f"Stopped with `{state.stopping_reason}` after {state.elapsed_seconds:.2f} seconds. "
        f"{state.tool_calls} scientific tool calls and {state.llm_calls} LLM calls. "
        f"Execution mode {mode}. Configured model {state.model or 'none'}.", "",
        "## Research plan", "",
    ]
    for index, plan in enumerate(state.plan_revisions):
        lines.append(f"- {'Initial' if index == 0 else f'Revision {index}'} — " +
                     (", ".join(plan.experiments) or "No remaining experiments."))
    lines += ["", "## Measured evidence", ""]
    for row in state.evidence_records:
        if row.tool == "compare_published_reference":
            continue
        lines += [f"### {row.evidence_id} · {row.tool}", "",
                  f"{row.status}. {row.interpretation}", ""]
        if row.measurements:
            lines += ["```json", json.dumps(row.measurements, indent=2, ensure_ascii=False), "```", ""]
        if row.units:
            lines += ["Units — " + ", ".join(f"{key} ({unit})" for key, unit in row.units.items()), ""]
        if row.uncertainty:
            lines += [row.uncertainty, ""]
    lines += ["## Decisions", "",
              "These are decision summaries. Numerical findings come from the measured evidence above.", ""]
    for event in state.decision_history:
        if event["event"] == "decision" and event["tool"] != "compare_published_reference":
            lines.append(f"- {event['tool']} ({event['mode']}) — {event['rationale']} "
                         f"Evidence {', '.join(event['evidence_ids']) or 'prerequisite planning'}.")
    lines += ["", "## Competing hypotheses and follow-up", ""]
    for h in state.hypothesis_states:
        lines += [f"### {h.hypothesis} · {h.title}", "",
                  f"- Qualitative assessment — {h.qualitative_assessment}.",
                  f"- Supports — {', '.join(h.supporting_evidence) or 'none recorded'}.",
                  f"- Contradicts — {', '.join(h.contradictory_evidence) or 'none recorded'}.",
                  f"- Missing — {', '.join(h.missing_evidence)}.",
                  *[f"- Follow-up — {item}" for item in h.follow_up], ""]
    lines += ["## Published benchmark after blind freeze", ""]
    if state.benchmark.get("status") == "compared":
        b = state.benchmark
        lines += [f"The catalog period for {b['planet']} is {b['published_period_days']:.10f} days. "
                  f"The difference is {b['absolute_error_seconds']:.3f} seconds. "
                  f"Retrieved {b['retrieval_date']} via {b['origin']}.",
                  f"[Archive reference]({b['reference_url']})"]
    else:
        lines.append(f"Status `{state.benchmark.get('status', 'not_run')}`. "
                     f"{state.benchmark.get('reason', '')}")
    lines += ["", "## Scientific limitations", "",
              "Single-sector photometry cannot confirm the astrophysical origin of a transit-like signal. "
              "Correlated residuals and undetected contaminating sources remain possible. "
              "The stopping rule is a qualitative evidence gate, not a probability."]
    temp = keys["report"].with_suffix(".md.tmp")
    temp.write_text("\n".join(lines) + "\n", encoding="utf-8")
    temp.replace(keys["report"])
    return state.report_paths

