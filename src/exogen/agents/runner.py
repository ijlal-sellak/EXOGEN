"""Run, inspect, and resume a local EXOGEN research session."""

import argparse
import json
from pathlib import Path
import re
from typing import Callable
from uuid import uuid4

from pydantic import ValidationError

from exogen.config import Settings
from exogen.tools.science import digest

from .graph import ResearchGraph
from .memory import ResearchMemory
from .providers import ProviderError, create_provider
from .report import write_report
from .schemas import Budget, ResearchState


def research_run(
    state: ResearchState, output: Path, memory: ResearchMemory, settings: Settings,
    *, cancelled: Callable[[], bool] | None = None, emit: Callable[[str], None] | None = None,
) -> ResearchState:
    """Execute a committed session using its configured provider, without persisting credentials."""
    with memory.lease(state.research_id):
        return _run_session(memory.load(state.research_id), output, memory, settings, cancelled, emit)


def _run_session(
    state: ResearchState, output: Path, memory: ResearchMemory, settings: Settings,
    cancelled: Callable[[], bool] | None = None, emit: Callable[[str], None] | None = None,
) -> ResearchState:
    if state.stopping_reason == "user_requested_stop" and not state.blind_frozen:
        state.stopping_reason = None
        memory.save(state)
    directory = (output / state.research_id).resolve()
    (directory / "artifacts").mkdir(parents=True, exist_ok=True)
    provider = None
    if state.next_node != "__end__" and not state.fallback_used:
        try:
            provider = create_provider(state.provider, state.model, settings.google_api_key,
                                       settings.ollama_base_url)
        except ProviderError as exc:
            print(f"[PLANNER] {exc}")
    coordinator = ResearchGraph(directory, memory, provider, emit=emit, cancelled=cancelled)
    try:
        return coordinator.run(state)
    except KeyboardInterrupt:
        saved = memory.load(state.research_id)
        saved.elapsed_seconds = coordinator.elapsed()
        saved.stopping_reason = "user_requested_stop"
        memory.save(saved)
        # The persisted continuation remains resumable. No benchmark is run when interrupted.
        snapshot = saved.model_copy(update={
            "final_assessment": saved.final_assessment or "inconclusive"
        })
        write_report(snapshot, directory)
        print(f"[EXOGEN] Session interrupted. Resume with --resume {state.research_id}.")
        return snapshot


def _workspace_path(path: Path) -> Path:
    resolved = path.resolve()
    if not resolved.is_relative_to(Path.cwd().resolve()):
        raise ValueError("Inputs and outputs must be inside the workspace.")
    return resolved


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target")
    parser.add_argument("--objective")
    parser.add_argument("--input", type=Path)
    parser.add_argument("--quality-report", type=Path)
    parser.add_argument("--detection", type=Path)
    parser.add_argument("--sector", type=int)
    parser.add_argument("--provider", choices=("deterministic", "gemini", "ollama"))
    parser.add_argument("--model")
    parser.add_argument("--resume")
    parser.add_argument("--inspect")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--deterministic-fallback", action="store_true")
    parser.add_argument("--allow-additional-sector", action="store_true")
    parser.add_argument("--skip-reference", action="store_true")
    parser.add_argument("--max-iterations", type=int)
    parser.add_argument("--max-tool-calls", type=int)
    parser.add_argument("--max-llm-calls", type=int)
    parser.add_argument("--max-runtime", type=float, help="Active wall-clock seconds")
    parser.add_argument("--max-retries", type=int)
    parser.add_argument("--tool-timeout", type=float)
    parser.add_argument("--provider-timeout", type=float)
    args = parser.parse_args()
    try:
        settings = Settings()
        output = _workspace_path(args.output_dir or settings.reports_dir / "agent")
        if any(not re.fullmatch(r"[a-f0-9]{12}", identifier)
               for identifier in (args.resume, args.inspect) if identifier):
            raise ValueError("Invalid research session ID.")
        if args.resume and args.inspect:
            raise ValueError("Choose either --resume or --inspect.")
        memory = ResearchMemory(output / "research.sqlite3")
        if args.inspect:
            print(memory.load(args.inspect).model_dump_json(indent=2))
            return 0
        if args.resume:
            forbidden = (args.target, args.objective, args.input, args.quality_report, args.detection,
                         args.sector, args.provider, args.model, args.allow_additional_sector,
                         args.deterministic_fallback, args.skip_reference, args.max_iterations,
                         args.max_tool_calls, args.max_llm_calls, args.max_runtime, args.max_retries,
                         args.provider_timeout, args.tool_timeout)
            if any(value is not None and value is not False for value in forbidden):
                raise ValueError("Resume uses the original inputs, provider, permissions and resource limits.")
            state = memory.load(args.resume)
        else:
            if not args.target or not args.objective or not args.target.strip() or not args.objective.strip():
                raise ValueError("Supply --target and --objective for a new session.")
            if (args.quality_report or args.detection) and not args.input:
                raise ValueError("A precomputed quality or detection report requires --input.")
            files = {}
            if args.input:
                quality = args.quality_report or settings.reports_dir / f"{args.input.stem}_quality.json"
                files = {"csv": str(_workspace_path(args.input)), "quality": str(_workspace_path(quality))}
                if args.detection:
                    files["source_detection"] = str(_workspace_path(args.detection))
            limit = lambda value, default: default if value is None else value
            budget = Budget(
                max_iterations=limit(args.max_iterations, settings.max_iterations),
                max_tool_calls=limit(args.max_tool_calls, settings.max_tool_calls),
                max_llm_calls=limit(args.max_llm_calls, settings.max_llm_calls),
                max_runtime_seconds=limit(args.max_runtime, settings.max_runtime_seconds),
                max_additional_sectors=int(args.allow_additional_sector),
                max_retries=limit(args.max_retries, settings.max_retries),
                tool_timeout=limit(args.tool_timeout, settings.tool_timeout_seconds),
                provider_timeout=limit(args.provider_timeout, settings.provider_timeout_seconds),
            )
            state = ResearchState(
                research_id=uuid4().hex[:12], user_objective=args.objective.strip(), target=args.target.strip(),
                sector=args.sector, resource_budget=budget, initial_files=files,
                artifacts_sha256={path: digest(Path(path)) for path in files.values()},
                provider=args.provider or settings.llm_provider, model=args.model or settings.llm_model,
                fallback_enabled=args.deterministic_fallback, skip_reference=args.skip_reference,
            )
            memory.create(state)
        result = research_run(state, output, memory, settings)
        print(f"[EXOGEN] {result.research_id} | {result.final_assessment} | {result.stopping_reason} | "
              f"{result.tool_calls} tool calls | {result.llm_calls} LLM calls | {result.elapsed_seconds:.2f} s")
        for path in result.report_paths.values():
            print(path)
        return 0
    except (ValueError, OSError) as exc:
        if isinstance(exc, ValidationError):
            print("[EXOGEN] Configuration or artifact format failed validation.")
        else:
            print(f"[EXOGEN] {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

