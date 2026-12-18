"""Test environment shims for optional external packages (pytesseract, google-genai) when absent."""

from __future__ import annotations

import importlib.metadata as _metadata
import json
import sys
import types


def _install_pytesseract_shim() -> None:
    try:
        import pytesseract  # noqa: F401
        return
    except ImportError:
        pass

    mod = types.ModuleType("pytesseract")

    class TesseractNotFoundError(EnvironmentError):
        pass

    class Output:
        DICT = "dict"

    def image_to_data(*_args, **_kwargs):
        raise TesseractNotFoundError("tesseract binary/package is not installed")

    mod.TesseractNotFoundError = TesseractNotFoundError
    mod.Output = Output
    mod.image_to_data = image_to_data
    sys.modules["pytesseract"] = mod


def _install_google_genai_shim() -> None:
    try:
        from google import genai  # noqa: F401
        from google.genai import errors  # noqa: F401
        return
    except ImportError:
        pass

    import httpx

    orig_version = _metadata.version

    def _patched_version(dist_name: str) -> str:
        try:
            return orig_version(dist_name)
        except _metadata.PackageNotFoundError:
            if dist_name == "google-genai":
                return "0.0.0-test"
            raise

    _metadata.version = _patched_version

    google_pkg = sys.modules.get("google")
    if google_pkg is None:
        google_pkg = types.ModuleType("google")
        google_pkg.__path__ = []
        sys.modules["google"] = google_pkg

    genai_mod = types.ModuleType("google.genai")
    errors_mod = types.ModuleType("google.genai.errors")

    class APIError(Exception):
        def __init__(self, code: int, response_json=None, response=None):
            self.code = code
            self.details = response_json
            self.response = response
            msg = ""
            if isinstance(response_json, dict):
                msg = str((response_json.get("error") or {}).get("message", ""))
            super().__init__(f"{code} {msg}".strip())

    class _Models:
        def __init__(self, http_client: httpx.Client):
            self._http = http_client

        def generate_content(self, model: str, contents=None, config=None):
            url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
            http_opts = config.get("http_options") if isinstance(config, dict) else getattr(config, "http_options", None)
            req_timeout = self._http.timeout.read
            if isinstance(http_opts, dict) and http_opts.get("timeout"):
                req_timeout = float(http_opts["timeout"]) / 1000.0
            resp = self._http.post(
                url,
                json={"contents": str(contents)},
                extensions={"timeout": {"read": req_timeout}},
            )
            body = resp.json() if resp.content else {}
            if resp.status_code != 200:
                raise APIError(resp.status_code, body, response=resp)
            text = (
                body.get("candidates", [{}])[0]
                .get("content", {})
                .get("parts", [{}])[0]
                .get("text", "{}")
            )
            schema = config.get("response_schema") if isinstance(config, dict) else getattr(config, "response_schema", None)
            parsed = schema.model_validate_json(text) if schema is not None else json.loads(text)
            return types.SimpleNamespace(parsed=parsed, text=text)

    class Client:
        def __init__(self, api_key=None, http_options=None):
            opts = http_options or {}
            timeout_sec = float(opts.get("timeout", 30_000)) / 1000.0
            client_args = dict(opts.get("client_args") or {})
            self._http = httpx.Client(timeout=timeout_sec, **client_args)
            self.models = _Models(self._http)

        def close(self):
            self._http.close()

    errors_mod.APIError = APIError
    genai_mod.Client = Client
    genai_mod.errors = errors_mod
    google_pkg.genai = genai_mod
    sys.modules["google.genai"] = genai_mod
    sys.modules["google.genai.errors"] = errors_mod


_install_pytesseract_shim()
_install_google_genai_shim()
