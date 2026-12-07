"""Structured model clients. Provider failures carry only safe diagnostics."""

from collections import deque
import json
import re
from typing import Protocol, TypeVar
from urllib.parse import urlsplit

from pydantic import BaseModel, SecretStr, ValidationError
import requests

from .schemas import Decision, Mode, Plan

T = TypeVar("T", bound=BaseModel)


class ProviderError(RuntimeError):
    """A provider could not produce a valid structured response."""

    def __init__(self, message: str, *, category: str = "provider_error", retryable: bool = True,
                 http_status: int | None = None, api_status: str | None = None,
                 issues: tuple[str, ...] = (), retry_after_seconds: int | None = None):
        super().__init__(message)
        self.category = category
        self.retryable = retryable
        self.http_status = http_status
        self.api_status = api_status
        self.issues = issues
        self.retry_after_seconds = retry_after_seconds


def validation_issues(error: ValidationError) -> tuple[str, ...]:
    """Return validation codes only. Input values and key names are untrusted."""
    return tuple(dict.fromkeys(item["type"] for item in
                               error.errors(include_input=False, include_context=False, include_url=False)))[:8]


def _gemini_schema(schema: type[BaseModel], context: dict) -> dict:
    """Constrain EXOGEN decisions without sending Pydantic's recursive JsonValue schema."""
    wire = schema.model_json_schema()
    properties = wire["properties"]
    tools = [tool["name"] for tool in context.get("eligible_tools", [])]
    if schema is Plan and tools:
        properties["experiments"]["items"]["enum"] = tools
    if schema is Decision:
        wire.pop("$defs", None)
        properties["arguments"] = {"type": "object", "properties": {}, "additionalProperties": False}
        if tools:
            properties["tool"]["enum"] = tools
        ids = [row["id"] for row in context.get("completed", [])]
        if ids:
            properties["evidence_ids"]["items"]["enum"] = ids
            properties["evidence_ids"]["minItems"] = 1
            wire["required"].append("evidence_ids")
    return wire


class Provider(Protocol):
    def complete(self, schema: type[T], instructions: str, context: dict,
                 timeout: float) -> T: ...


class MockProvider:
    """Scripted responses for offline tests only."""

    def __init__(self, responses: list[dict | Exception]):
        self.responses = deque(responses)
        self.contexts: list[dict] = []

    def complete(self, schema: type[T], instructions: str, context: dict, timeout: float) -> T:
        self.contexts.append(context)
        if not self.responses:
            raise ProviderError("Mock responses exhausted.")
        response = self.responses.popleft()
        if isinstance(response, Exception):
            raise response
        return schema.model_validate(response)


class GeminiProvider:
    def __init__(self, model: str, key: SecretStr):
        self.model, self.key = model, key

    def complete(self, schema: type[T], instructions: str, context: dict, timeout: float) -> T:
        try:
            from google import genai
            from google.genai import errors, types
        except ImportError:
            raise ProviderError("Install the gemini optional dependencies.",
                                category="configuration", retryable=False) from None
        try:
            options = types.HttpOptions(timeout=max(1, int(timeout * 1000)),
                                        retry_options=types.HttpRetryOptions(attempts=1))
            model_name = self.model.removeprefix("models/")
            thinking = (types.ThinkingConfig(thinking_level="LOW")
                        if model_name.startswith(("gemini-3", "gemini-4")) else None)
            with genai.Client(api_key=self.key.get_secret_value(), http_options=options) as client:
                answer = client.models.generate_content(
                    model=self.model, contents=json.dumps(context),
                    config=types.GenerateContentConfig(
                        system_instruction=instructions, response_mime_type="application/json",
                        response_json_schema=_gemini_schema(schema, context),
                        thinking_config=thinking,
                    ),
                )
        except errors.APIError as exc:
            code = exc.code if isinstance(exc.code, int) else None
            status = exc.status if isinstance(exc.status, str) and re.fullmatch(r"[A-Z_]{1,40}", exc.status) else None
            category = ("deadline_exceeded" if code in (408, 504) or status == "DEADLINE_EXCEEDED"
                        else {401: "authentication_failed", 403: "access_denied", 404: "model_or_endpoint_not_found",
                              429: "rate_limited", 502: "service_unavailable", 503: "service_unavailable"}
                        .get(code, "api_error"))
            header = getattr(exc.response, "headers", {}).get("Retry-After", "")
            retry_after = int(header) if re.fullmatch(r"[0-9]{1,9}", header) else None
            raise ProviderError("Gemini API request failed.", category=category, http_status=code,
                                api_status=status, retryable=code in (408, 429, 500, 502, 503, 504),
                                retry_after_seconds=retry_after) from None
        except Exception as exc:
            name = type(exc).__name__
            category = ("deadline_exceeded" if "Timeout" in name else
                        "connection_error" if "Connect" in name or "Network" in name else "sdk_error")
            raise ProviderError("Gemini SDK request failed.", category=category, issues=(name,),
                                retryable=category != "sdk_error") from None
        text = answer.text
        if not text:
            reasons = (str(candidate.finish_reason).rsplit(".", 1)[-1]
                       for candidate in answer.candidates or [])
            issues = tuple(reason for reason in reasons if re.fullmatch(r"[A-Z_]{1,40}", reason))
            raise ProviderError("Gemini returned no response text.", category="empty_response", issues=issues)
        try:
            return schema.model_validate_json(text)
        except ValidationError as exc:
            raise ProviderError("Gemini response did not match the EXOGEN schema.",
                                category="response_validation", issues=validation_issues(exc)) from None


class OllamaProvider:
    def __init__(self, model: str, base_url: str):
        url = urlsplit(base_url)
        if (url.scheme not in ("http", "https") or not url.hostname or url.username
                or url.password or url.query or url.fragment):
            raise ProviderError("Configure an HTTP(S) Ollama endpoint without credentials.")
        self.url, self.model = base_url.rstrip("/") + "/api/chat", model

    def complete(self, schema: type[T], instructions: str, context: dict, timeout: float) -> T:
        try:
            response = requests.post(
                self.url, timeout=(min(5, timeout), timeout), allow_redirects=False,
                json={"model": self.model, "format": schema.model_json_schema(), "stream": False,
                      "messages": [{"role": "system", "content": instructions},
                                   {"role": "user", "content": json.dumps(context)}],
                      "options": {"temperature": 0}},
            )
            response.raise_for_status()
            return schema.model_validate_json(response.json()["message"]["content"])
        except Exception as exc:
            raise ProviderError(f"Ollama failed: {type(exc).__name__}.") from None


def create_provider(mode: Mode, model: str | None, key: SecretStr | None,
                    ollama_base_url: str) -> Provider | None:
    if mode == "deterministic":
        return None
    if not model:
        raise ProviderError("Set EXOGEN_LLM_MODEL or pass --model.")
    if mode == "gemini":
        if key is None or not key.get_secret_value():
            raise ProviderError("GOOGLE_API_KEY is unavailable.")
        return GeminiProvider(model, key)
    if mode == "ollama":
        return OllamaProvider(model, ollama_base_url)
    raise ProviderError("Mock is available only through the testing interface.")

