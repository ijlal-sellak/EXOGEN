"""FastAPI endpoints for the local EXOGEN application."""

import asyncio
from contextlib import asynccontextmanager
import json
from pathlib import Path
from typing import Literal

from astropy.coordinates.name_resolve import NameResolveError
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel, JsonValue
import requests
from starlette.middleware.trustedhost import TrustedHostMiddleware

from exogen.config import Settings

from .archive import Archive, DEMO, ML_NAMES, Session, document
from .jobs import InvestigationRequest, Jobs, JobSnapshot, gemini_configured
from .observations import ObservationAvailability, ObservationIssue, observations
from .targets import Target, resolve_target, validate_target

TERMINAL = {"cancelled", "completed", "failed"}
LOCAL_ORIGINS = {"http://localhost:5173", "http://127.0.0.1:5173", "http://localhost:8000",
                 "http://127.0.0.1:8000"}


class Health(BaseModel):
    backend: Literal["online"] = "online"
    engine: Literal["ready"] = "ready"
    gemini: Literal["configured", "unconfigured"]
    demo: str | None = None


class SessionDetail(BaseModel):
    summary: Session
    report: dict[str, JsonValue]
    activity: list[dict[str, JsonValue]]
    artifacts: list[str]


class Chart(BaseModel):
    x: list[float]
    y: list[float]
    x_label: str
    y_label: str
    provenance: str
    error: list[float] | None = None
    model_x: list[float] | None = None
    model_y: list[float] | None = None
    period_days: float | None = None
    period_interval: tuple[float, float] | None = None


def public(value):
    """Remove internal paths from case data and recorded engine events."""
    if isinstance(value, list):
        return [public(item) for item in value]
    if isinstance(value, dict):
        return {key: public(item) for key, item in value.items()
                if key not in {"directory", "data_references", "report_paths", "artifacts", "artifact_hashes"}}
    return value


def live_data(state) -> dict:
    return public({
        "research_id": state.research_id, "target": state.target, "objective": state.user_objective,
        "tic_id": state.target_identifier, "sector": state.sector,
        "provider": state.provider, "elapsed_seconds": state.elapsed_seconds,
        "tool_calls": state.tool_calls, "llm_calls": state.llm_calls,
        "current_action": state.current_action.model_dump(mode="json") if state.current_action else None,
        "blind_assessment": state.final_assessment or state.provisional_assessment,
        "initial_plan": state.plan_revisions[0].model_dump(mode="json") if state.plan_revisions else None,
        "plan_revisions": [plan.model_dump(mode="json") for plan in state.plan_revisions[1:]],
        "detection": state.detection_results.model_dump(mode="json") if state.detection_results else None,
        "hypotheses": [item.model_dump(mode="json") for item in state.hypothesis_states],
        "unresolved_questions": state.unresolved_questions, "stopping_reason": state.stopping_reason,
        "blind_evidence": [item.model_dump(mode="json") for item in state.evidence_records
                           if item.tool != "compare_published_reference"],
        "benchmark": state.benchmark,
    })


def create_app(root: Path | None = None, settings: Settings | None = None) -> FastAPI:
    workspace = (root or Path.cwd()).resolve()
    config = settings or Settings()
    archive = Archive(workspace)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.jobs = Jobs(workspace, config)
        try:
            yield
        finally:
            await asyncio.to_thread(app.state.jobs.close)

    app = FastAPI(title="EXOGEN Observatory API", version="0.1.0", lifespan=lifespan)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1", "[::1]", "testserver"])

    @app.middleware("http")
    async def local_mutations(request: Request, call_next):
        origin = request.headers.get("origin")
        if request.method not in {"GET", "HEAD", "OPTIONS"} and (
            request.headers.get("sec-fetch-site") == "cross-site" or origin and origin not in LOCAL_ORIGINS
        ):
            return JSONResponse({"detail": "Cross-site job actions are disabled."}, status_code=403)
        return await call_next(request)

    @app.exception_handler(LookupError)
    async def absent(_request: Request, _exc: LookupError):
        return JSONResponse({"detail": "Session, target, or artifact unavailable."}, status_code=404)

    @app.exception_handler(ObservationIssue)
    async def observation_issue(_request: Request, exc: ObservationIssue):
        return JSONResponse({"code": exc.code, "detail": str(exc)}, status_code=exc.status_code)

    @app.get("/api/health", response_model=Health)
    def health():
        demo = next((entry.id for entry in archive.list() if entry.id == DEMO), None)
        return Health(gemini="configured" if gemini_configured(config) else "unconfigured", demo=demo)

    @app.get("/api/targets/resolve", response_model=Target)
    def target(query: str = Query(min_length=1, max_length=80)):
        try:
            name = validate_target(query)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        try:
            return resolve_target(name)
        except NameResolveError as exc:
            raise HTTPException(404, "CDS Sesame could not resolve this target.") from exc
        except (requests.RequestException, OSError, ValueError, RuntimeError, KeyError) as exc:
            raise HTTPException(503, "The target service is unavailable.") from exc

    @app.get("/api/targets/observations", response_model=ObservationAvailability)
    def target_observations(query: str = Query(min_length=1, max_length=80)):
        try:
            name = validate_target(query)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        cache = (workspace / config.data_dir / "cache").resolve()
        if not cache.is_relative_to(workspace):
            raise HTTPException(503, "Observation cache is outside the workspace.")
        return observations(name, cache)

    def job_action(operation, *args):
        try:
            return operation(*args)
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc
        except OverflowError as exc:
            raise HTTPException(429, str(exc)) from exc
        except OSError as exc:
            raise HTTPException(503, "Required local research data is unavailable.") from exc

    @app.post("/api/jobs", response_model=JobSnapshot, status_code=202)
    def launch(spec: InvestigationRequest, request: Request):
        return job_action(request.app.state.jobs.create, spec)

    @app.get("/api/jobs/{identifier}", response_model=JobSnapshot)
    def job(identifier: str, request: Request):
        return request.app.state.jobs.snapshot(identifier)

    @app.post("/api/jobs/{identifier}/cancel", response_model=JobSnapshot, status_code=202)
    def cancel(identifier: str, request: Request):
        return job_action(request.app.state.jobs.cancel, identifier)

    @app.post("/api/jobs/{identifier}/resume", response_model=JobSnapshot, status_code=202)
    def resume(identifier: str, request: Request):
        return job_action(request.app.state.jobs.resume, identifier)

    @app.get("/api/jobs/{identifier}/events")
    async def events(identifier: str, request: Request):
        jobs = request.app.state.jobs
        await asyncio.to_thread(jobs.get_state, identifier)

        def snapshot():
            return jobs.snapshot(identifier), jobs.get_state(identifier)

        last = request.headers.get("last-event-id", "")

        async def stream():
            cursor = int(last) if last.isascii() and last.isdecimal() and len(last) <= 7 else 0
            previous = None
            idle = 0
            while not await request.is_disconnected():
                status, state = await asyncio.to_thread(snapshot)
                updates = state.decision_history[cursor:]
                payload = {"job": status.model_dump(mode="json"), "session": live_data(state)}
                encoded = json.dumps(payload, ensure_ascii=True, allow_nan=False)
                for item in updates:
                    cursor += 1
                    yield f"id: {cursor}\nevent: activity\ndata: {json.dumps(public(item), allow_nan=False)}\n\n"
                if encoded != previous:
                    yield f"event: snapshot\ndata: {encoded}\n\n"
                    previous = encoded
                    idle = 0
                if status.status in TERMINAL:
                    break
                idle += 1
                if idle % 15 == 0:
                    yield ": heartbeat\n\n"
                await asyncio.sleep(.65)

        return StreamingResponse(stream(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})

    @app.get("/api/sessions", response_model=list[Session])
    def sessions():
        return archive.list()

    @app.get("/api/sessions/{identifier}", response_model=SessionDetail)
    def session(identifier: str):
        directory = archive.directory(identifier)
        assets = archive.artifacts(directory)
        return {"summary": archive.summary(directory), "report": public(archive.report(directory)),
                "activity": public(document(assets["decision_trace.json"])) if "decision_trace.json" in assets else [],
                "artifacts": sorted(assets)}

    @app.get("/api/sessions/{identifier}/artifacts/{name}")
    def artifact(identifier: str, name: str, download: bool = False):
        directory = archive.directory(identifier)
        path = archive.artifacts(directory).get(name)
        if not path:
            raise LookupError
        return FileResponse(path, filename=path.name, content_disposition_type="attachment" if download else "inline",
                            headers={"X-Content-Type-Options": "nosniff"})

    @app.get("/api/sessions/{identifier}/charts/{kind}", response_model=Chart, response_model_exclude_none=True)
    def chart(identifier: str, kind: str):
        try:
            return archive.chart(archive.directory(identifier), kind)
        except (OSError, ValueError, KeyError) as exc:
            raise LookupError from exc

    @app.get("/api/ml")
    def ml():
        return archive.machine_learning()

    @app.get("/api/ml/figures/{name}")
    def ml_figure(name: str):
        if name not in ML_NAMES:
            raise LookupError
        return FileResponse(archive.known_file(workspace / "reports/ml/figures" / name), media_type="image/png")

    return app


app = create_app()
