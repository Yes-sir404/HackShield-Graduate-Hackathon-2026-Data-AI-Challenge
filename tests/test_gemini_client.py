"""Phase 2 : aucun appel réseau ni vraie clé."""

from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
from pydantic import SecretStr

from vericlaim.agents.pdf_analysis.gemini_client import GeminiClient, GeminiConfig, GeminiError


def config():
    return GeminiConfig.from_env({"GEMINI_API_KEY": "fake-test-key", "GEMINI_MODEL": "gemini-3.5-flash-lite"})


@pytest.mark.parametrize("env", [{}, {"GEMINI_API_KEY": "fake"},
    {"GEMINI_API_KEY": "fake", "GEMINI_MODEL": "paid-model"},
    {"GEMINI_API_KEY": "  ", "GEMINI_MODEL": "gemini-3.5-flash-lite"}])
def test_invalid_config_fails_before_network(env):
    with pytest.raises(GeminiError):
        GeminiConfig.from_env(env)


def test_key_hidden_and_sdk_configured():
    assert "fake-test-key" not in repr(config())
    with patch("vericlaim.agents.pdf_analysis.gemini_client.genai.Client") as factory:
        with GeminiClient(config()):
            pass
        options = factory.call_args.kwargs
        assert options["vertexai"] is False
        assert options["http_options"].timeout == 30_000
        assert options["http_options"].retry_options.attempts == 1
        factory.return_value.close.assert_called_once()


def test_connection_uses_only_synthetic_prompt_and_configured_model():
    sdk = Mock()
    sdk.models.generate_content.return_value = SimpleNamespace(text="API OK")
    with GeminiClient(config(), sdk_client=sdk) as client:
        assert client.check_connection() == {"status": "ok", "model": config().model}
    args = sdk.models.generate_content.call_args.kwargs
    assert args["contents"] == "Reply with exactly: API OK"
    assert args["model"] == config().model
    assert args["config"].tools is None
    sdk.models.generate_content.assert_called_once()
    sdk.close.assert_called_once()


@pytest.mark.parametrize("code", [400, 401, 403, 404, 429, 500, 503, None])
def test_failures_sanitized_no_retry_or_fallback(code):
    sdk = Mock()
    error = RuntimeError("secret document and fake-test-key")
    error.code = code
    sdk.models.generate_content.side_effect = error
    with GeminiClient(config(), sdk_client=sdk) as client:
        with pytest.raises(GeminiError) as raised:
            client.check_connection()
    assert "fake-test-key" not in str(raised.value)
    assert "secret document" not in str(raised.value)
    sdk.models.generate_content.assert_called_once()


@pytest.mark.parametrize("text", [None, "", "Unexpected answer"])
def test_empty_or_unexpected_response_rejected(text):
    sdk = Mock()
    sdk.models.generate_content.return_value = SimpleNamespace(text=text)
    with GeminiClient(config(), sdk_client=sdk) as client:
        with pytest.raises(GeminiError):
            client.check_connection()


def test_direct_config_cannot_bypass_model_guard():
    with pytest.raises(GeminiError):
        GeminiClient(GeminiConfig(api_key=SecretStr("fake"), model="paid-model"))


def test_structured_output_uses_json_schema_transport():
    from pydantic import BaseModel, ConfigDict
    class Output(BaseModel):
        model_config = ConfigDict(extra="forbid")
        value: str
    sdk = Mock()
    with GeminiClient(config(), sdk_client=sdk) as client:
        client.generate("synthetic", response_schema=Output, max_output_tokens=4096)
    options = sdk.models.generate_content.call_args.kwargs["config"]
    assert options.response_json_schema == Output.model_json_schema()
    assert options.response_schema is None
    assert options.max_output_tokens == 4096


def test_cli_requires_free_tier_confirmation(monkeypatch):
    from vericlaim.agents.pdf_analysis.check_gemini import main
    monkeypatch.setattr("sys.argv", ["check_gemini"])
    with patch("vericlaim.agents.pdf_analysis.check_gemini.GeminiClient") as factory:
        with pytest.raises(SystemExit) as error:
            main()
        assert error.value.code == 2
        factory.assert_not_called()
