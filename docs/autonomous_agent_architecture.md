# Autonomous scientific research agent

## Run the WASP-18 benchmark

```powershell
.\.venv\Scripts\python.exe -m pytest -v -p no:cacheprovider
.\.venv\Scripts\python.exe -m exogen.agents.runner --provider deterministic --target "WASP-18" --objective "Investigate WASP-18 for planetary transit signals" --input data/processed/tic100100827_sector02.csv --detection reports/detection/wasp18_detection.json
```

Omit `--input` and `--detection` to acquire fresh public MAST observations. `--sector` restricts the primary data. `--allow-additional-sector` lets the agent budget one independent sector when event coverage or consistency is unresolved. The additional sector has separate products and a separate transit fit. It is exploratory evidence and does not change the primary ephemeris. Use `--skip-reference` to avoid the archive comparison step. Acquisition of fresh observations still needs MAST access.

Use `--inspect <research-id>` to inspect the serialized checkpoint and `--resume <research-id>` after interruption. Pass the original `--output-dir` again if it was customized. The same session cannot substitute a different sector, target, or input. Completed sessions return their saved result. SQLite checkpoints are stored alongside the per-session reports.

## Workflow

```mermaid
flowchart TD
    Start([Start or resume]) --> Init[Initialize research]
    Init --> Plan[Plan research]
    Plan --> Select[Select eligible action]
    Select -->|Tool authorized| Execute[Execute registered scientific tool]
    Execute --> Eval[Record measured evidence]
    Eval --> Hyp[Update competing hypotheses]
    Hyp --> Revise[Revise plan]
    Revise --> Select
    Select -->|Evidence sufficient or bounded stop| Freeze[Freeze blind assessment]
    Freeze --> Ref[Optional published comparison]
    Ref --> Report[Write reports and trace]
    Report --> End([End])
```

`exogen.tools.registry.TOOLS` exposes Pydantic input/output JSON schemas, execution functions, costs, and preconditions. The trusted session binds all file paths, target, sector, and permissions. Provider decisions cannot submit paths, Python, shell commands, or unregistered actions. The controller reuses the Phase 2–4 numerical tools, checks hashes of the scientific artifacts, and verifies the period, depth and duration in its compact detection evidence.

The graph sends the provider the objective, current plan, eligible actions, and compact numerical evidence. The provider's plan and decisions are validated and recorded as concise summaries. The provider does not write science results or the assessment. Unrecognized evidence IDs, unsupported confirmation claims, and model-supplied numbers in decision prose are rejected. Missing evidence remains visible. A short conditional control policy keeps acquisition and detection prerequisites fixed and changes the ranking of independent checks in response to what the science actually finds.

Phase 3 reports may contain catalog data. The blind worker projects only fitted candidates and a short uncertainty summary. The model context never includes the original report, paths, benchmark section or raw photometry. The benchmark tool is enabled only after the disposition is frozen. A matching validated Phase 3 comparison can be reused after the freeze. Otherwise the run can query the NASA archive and mark unavailable comparisons pending.

## Providers

Default mode is deterministic. Gemini uses the maintained Google Gen AI SDK and Ollama uses its structured chat API. Set a model that is available to the configured service.

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[dev,gemini,notebook]"
$env:EXOGEN_LLM_PROVIDER = "gemini"
$env:EXOGEN_LLM_MODEL = "<available Gemini model>"
# Configure GOOGLE_API_KEY privately in the shell or ignored .env.
```

For Ollama, use `EXOGEN_LLM_PROVIDER=ollama`, `EXOGEN_LLM_MODEL`, and `OLLAMA_BASE_URL`. Provider failures stop the agent unless `--deterministic-fallback` is enabled. Reports identify the requested mode, actual model call count, and fallback. Tests use a scripted provider for offline decision validation. For the opt-in live handshake, set `EXOGEN_RUN_LIVE_LLM_TEST=1` and run `python -m pytest tests/test_agent_provider_live.py -v -p no:cacheprovider` with the workspace interpreter. [Gemini SDK](https://googleapis.github.io/python-genai/index.html) · [Ollama structured outputs](https://ollama.com/blog/structured-outputs)

## Budgets and limitations

CLI options cover maximum iterations, tool and LLM calls, active runtime, provider retries, and per-call timeouts. Scientific tools execute in timed subprocesses. The controller counts attempted calls, suppresses repeated equivalent actions against the same session inputs, and persists each stage and its continuation in SQLite. A stopped run can retain partial scientific evidence. An interrupted in-flight experiment may be rerun, while completed experiments are reused. Reports contain provenance, execution history, current and historical hypothesis states, unresolved evidence, and separate published comparison.

The benchmark is single-sector by default and cannot identify a contaminating source without additional data. Provider-backed runs send only the bounded planning context to the configured service. Model access, rates and behavior depend on that service. Local rules are a reproducible alternative and are not LLM reasoning.

## Validated WASP-18 run

The deterministic run `267721b4a24a` used 18,299 TESS sector 2 cadences and the verified Phase 3 fit. It retained a blind **planet-like candidate** disposition at **0.9414585236 days**, supported by 27 measured local dips, seven duplicate harmonic explanations and 17 of 17 stable perturbations. The possible phase-0.5 dip moved the variability check ahead of harmonics, and beta of 2.38 moved robustness up next. The catalog difference of about 0.544 seconds came from the matching previously retrieved NASA benchmark after the disposition was frozen. The run took **104.95 seconds**, with **12 scientific tool calls and zero LLM calls**. No Gemini credentials or configured Ollama model were available for a live model demonstration.

The fresh-input run `f2bb11c6f628` started with a public MAST lookup for sector 2, processed 19,737 archived cadences into 18,299 retained rows and fit the period independently at **0.9414585238 days**. A binary-and-harmonic objective selected odd/even and harmonic checks first. The measured secondary still moved variability and noise checks ahead of individual-event consistency. It returned the same blind disposition in **127.40 seconds**, with **11 scientific tool calls and zero LLM calls**. Catalog comparison was disabled for that run.

