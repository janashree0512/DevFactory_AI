"""
Unit tests for the Groq LLM Gateway Client (agent/llm_client.py).
Uses mocks to verify message formatting, tool schema generation, response parsing,
error transformations, and token usage accounting without requiring a live API key.
"""

import json
from unittest.mock import MagicMock, patch

import groq
import pytest

from agent.llm_client import (
    DailyQuotaExceededError,
    GroqClient,
    LLMAuthenticationError,
    LLMClientError,
    LLMRateLimitError,
    LLMResponse,
)
from config import DEFAULT_MODEL, Config


@pytest.fixture
def mock_config(tmp_path):
    """Provides a test config with a fake API key and workspace."""
    return Config(
        groq_api_key="gsk_mock_valid_key_12345",
        model_name=DEFAULT_MODEL,
        max_iterations=5,
        execution_timeout_seconds=5,
        require_user_approval=True,
        workspace_dir=tmp_path,
        project_root=tmp_path,
        max_tool_output_chars=4000,
        max_history_messages=30,
    )


class TestGroqClientMocked:
    """Test suite using mocked Groq SDK client."""

    def test_missing_api_key_raises_auth_error(self, tmp_path):
        bad_config = Config(
            groq_api_key="",
            model_name=DEFAULT_MODEL,
            max_iterations=5,
            execution_timeout_seconds=5,
            require_user_approval=True,
            max_tool_output_chars=4000,
            max_history_messages=30,
            workspace_dir=tmp_path,
            project_root=tmp_path,
        )
        client = GroqClient(config=bad_config)
        with pytest.raises(LLMAuthenticationError) as exc:
            client.get_client()
        assert "Missing GROQ_API_KEY" in str(exc.value)

    @patch("agent.llm_client.Groq")
    def test_chat_success_response_parsing(self, mock_groq_class, mock_config):
        # Configure mock response
        mock_instance = MagicMock()
        mock_groq_class.return_value = mock_instance

        mock_choice = MagicMock()
        mock_choice.message.content = "Here is a Python function: def add(a, b): return a + b"
        mock_choice.message.tool_calls = None
        mock_choice.finish_reason = "stop"

        mock_usage = MagicMock()
        mock_usage.prompt_tokens = 15
        mock_usage.completion_tokens = 25
        mock_usage.total_tokens = 40

        mock_completion = MagicMock()
        mock_completion.choices = [mock_choice]
        mock_completion.usage = mock_usage
        mock_completion.model = DEFAULT_MODEL

        mock_instance.chat.completions.create.return_value = mock_completion

        client = GroqClient(config=mock_config)
        messages = [{"role": "user", "content": "Write an addition function."}]
        response = client.chat(messages=messages)

        assert isinstance(response, LLMResponse)
        assert response.content == "Here is a Python function: def add(a, b): return a + b"
        assert response.finish_reason == "stop"
        assert response.prompt_tokens == 15
        assert response.completion_tokens == 25
        assert response.total_tokens == 40
        assert not response.has_tool_calls

    @patch("agent.llm_client.Groq")
    def test_chat_with_tool_call_parsing(self, mock_groq_class, mock_config):
        mock_instance = MagicMock()
        mock_groq_class.return_value = mock_instance

        # Simulate LLM deciding to invoke 'create_file'
        mock_tool_call = MagicMock()
        mock_tool_call.id = "call_abc123"
        mock_tool_call.function.name = "create_file"
        mock_tool_call.function.arguments = json.dumps(
            {"filename": "hello.py", "content": "print('Hello world!')"}
        )

        mock_choice = MagicMock()
        mock_choice.message.content = None
        mock_choice.message.tool_calls = [mock_tool_call]
        mock_choice.finish_reason = "tool_calls"

        mock_completion = MagicMock()
        mock_completion.choices = [mock_choice]
        mock_completion.usage = MagicMock(prompt_tokens=30, completion_tokens=20, total_tokens=50)
        mock_completion.model = DEFAULT_MODEL

        mock_instance.chat.completions.create.return_value = mock_completion

        client = GroqClient(config=mock_config)
        response = client.chat(messages=[{"role": "user", "content": "Save hello.py"}])

        assert response.has_tool_calls is True
        assert response.content is None
        assert len(response.tool_calls) == 1
        tc = response.tool_calls[0]
        assert tc.id == "call_abc123"
        assert tc.tool_name == "create_file"
        assert tc.arguments["filename"] == "hello.py"
        assert tc.arguments["content"] == "print('Hello world!')"

    @patch("agent.llm_client.Groq")
    def test_authentication_error_transformation(self, mock_groq_class, mock_config):
        mock_instance = MagicMock()
        mock_groq_class.return_value = mock_instance

        # Create dummy request and response for AuthenticationError
        MagicMock()
        mock_res = MagicMock(status_code=401)
        mock_instance.chat.completions.create.side_effect = groq.AuthenticationError(
            message="Invalid API Key", response=mock_res, body={"error": "unauthorized"}
        )

        client = GroqClient(config=mock_config)
        with pytest.raises(LLMAuthenticationError) as exc:
            client.chat(messages=[{"role": "user", "content": "hi"}])
        assert "Invalid Groq API Key" in str(exc.value)

    @patch("agent.llm_client.time.sleep", return_value=None)
    @patch("agent.llm_client.Groq")
    def test_rate_limit_error_transformation(self, mock_groq_class, mock_sleep, mock_config):
        mock_instance = MagicMock()
        mock_groq_class.return_value = mock_instance

        mock_res = MagicMock(status_code=429)
        mock_instance.chat.completions.create.side_effect = groq.RateLimitError(
            message="Rate limit hit", response=mock_res, body={"error": "rate_limited"}
        )

        client = GroqClient(config=mock_config)
        with pytest.raises(LLMRateLimitError) as exc:
            client.chat(messages=[{"role": "user", "content": "hi"}])
        assert "rate limit reached" in str(exc.value)

    @patch("agent.llm_client.Groq")
    def test_ask_convenience_helper(self, mock_groq_class, mock_config):
        mock_instance = MagicMock()
        mock_groq_class.return_value = mock_instance

        mock_choice = MagicMock()
        mock_choice.message.content = "Quick answer."
        mock_choice.message.tool_calls = None
        mock_choice.finish_reason = "stop"

        mock_completion = MagicMock()
        mock_completion.choices = [mock_choice]
        mock_completion.usage = MagicMock(prompt_tokens=5, completion_tokens=3, total_tokens=8)
        mock_completion.model = DEFAULT_MODEL

        mock_instance.chat.completions.create.return_value = mock_completion

        client = GroqClient(config=mock_config)
        answer = client.ask("What is 2+2?", system_prompt="You are a math tutor.")
        assert answer == "Quick answer."

    @patch("agent.llm_client.Groq")
    def test_model_not_found_graceful_handling(self, mock_groq_class, mock_config):
        mock_instance = MagicMock()
        mock_groq_class.return_value = mock_instance

        # Mock models.list()
        mock_model_item = MagicMock()
        mock_model_item.id = "openai/gpt-oss-120b"
        mock_instance.models.list.return_value = MagicMock(data=[mock_model_item])

        # Mock 404 model_not_found error
        mock_res = MagicMock(status_code=404)
        mock_instance.chat.completions.create.side_effect = groq.APIStatusError(
            message="Error code: 404 - {'code': 'model_not_found'}",
            response=mock_res,
            body={"error": {"code": "model_not_found"}},
        )

        client = GroqClient(config=mock_config)
        with pytest.raises(LLMClientError) as exc:
            client.chat(messages=[{"role": "user", "content": "hi"}])

        assert "is not available for your Groq key" in str(exc.value)
        assert "Available:" in str(exc.value)

    @patch("agent.llm_client.time.sleep", return_value=None)
    @patch("agent.llm_client.Groq")
    def test_internal_server_error_5xx_retried_with_backoff(
        self, mock_groq_class, mock_sleep, mock_config
    ):
        mock_instance = MagicMock()
        mock_groq_class.return_value = mock_instance

        mock_res = MagicMock(status_code=500)
        err = groq.InternalServerError(
            message="Internal Server Error", response=mock_res, body={"error": "internal_error"}
        )

        mock_choice = MagicMock()
        mock_choice.message.content = "Recovered after 500 error."
        mock_choice.message.tool_calls = None
        mock_choice.finish_reason = "stop"

        mock_completion = MagicMock()
        mock_completion.choices = [mock_choice]
        mock_completion.usage = MagicMock(prompt_tokens=10, completion_tokens=10, total_tokens=20)
        mock_completion.model = DEFAULT_MODEL

        # Fails with 500 on attempt 1 and 2, succeeds on attempt 3
        mock_instance.chat.completions.create.side_effect = [err, err, mock_completion]

        client = GroqClient(config=mock_config)
        resp = client.chat(messages=[{"role": "user", "content": "hi"}])

        assert resp.content == "Recovered after 500 error."
        assert mock_instance.chat.completions.create.call_count == 3
        # Backoff: 2**1 = 2s, 2**2 = 4s
        assert mock_sleep.call_count == 2
        mock_sleep.assert_any_call(2)
        mock_sleep.assert_any_call(4)

    def test_format_tool_schema_delegates_to_registry(self, mock_config):
        client = GroqClient(config=mock_config)
        mock_registry = MagicMock()
        mock_registry.get_groq_schemas.return_value = [
            {"type": "function", "function": {"name": "test_tool"}}
        ]

        schemas = client.format_tool_schema(mock_registry)
        mock_registry.get_groq_schemas.assert_called_once()
        assert schemas == [{"type": "function", "function": {"name": "test_tool"}}]

    @patch("agent.llm_client.Groq")
    def test_tool_use_failed_400_returns_recoverable_tool_error(self, mock_groq_class, mock_config):
        """Groq HTTP 400 tool_use_failed returns a recoverable __error__ tool call instead of crashing."""
        mock_instance = MagicMock()
        mock_groq_class.return_value = mock_instance

        mock_res = MagicMock(status_code=400)
        mock_instance.chat.completions.create.side_effect = groq.BadRequestError(
            message=(
                "Error code: 400 - {'error': {'message': \"Tool call validation failed: missing properties: "
                "'filename', 'content'\", 'code': 'tool_use_failed', "
                '\'failed_generation\': \'{"name": "create_file", "arguments": {"project_name": "X"}}\'}}'
            ),
            response=mock_res,
            body={"error": {"code": "tool_use_failed"}},
        )

        client = GroqClient(config=mock_config)
        resp = client.chat(messages=[{"role": "user", "content": "hi"}])

        assert resp.has_tool_calls is True
        assert resp.tool_calls[0].tool_name == "create_file"
        assert resp.tool_calls[0].arguments["__error__"] == "malformed_json"

    @patch("agent.llm_client.time.sleep", return_value=None)
    @patch("agent.llm_client.Groq")
    def test_tpd_429_does_not_retry_and_redacts_secrets(
        self, mock_groq_class, mock_sleep, mock_config
    ):
        """Daily TPD 429 raises DailyQuotaExceededError immediately with 0 retries and redacted text."""
        mock_instance = MagicMock()
        mock_groq_class.return_value = mock_instance

        mock_res = MagicMock(status_code=429)
        tpd_msg = (
            "Error code: 429 - {'error': {'message': 'Rate limit reached for model `openai/gpt-oss-20b` "
            "with key gsk_FakeSecretKeyValue1234567890abcdef service tier `on_demand` on tokens per day (TPD): "
            "Limit 200000, Used 198940, Requested 1814. Please try again in 5m25.728s. Need more tokens'}}"
        )
        mock_instance.chat.completions.create.side_effect = groq.RateLimitError(
            message=tpd_msg,
            response=mock_res,
            body={"error": {"message": "Rate limit reached on tokens per day (TPD)"}},
        )

        client = GroqClient(config=mock_config)
        with pytest.raises(DailyQuotaExceededError) as exc_info:
            client.chat(messages=[{"role": "user", "content": "hi"}])

        err = exc_info.value
        assert isinstance(err, LLMRateLimitError)
        assert err.limit == 200000
        assert err.used == 198940
        assert err.requested == 1814
        assert err.retry_after == "5m25.728s"
        assert "gsk_FakeSecretKeyValue" not in str(err)
        assert "[REDACTED_SECRET]" in str(err)
        assert mock_instance.chat.completions.create.call_count == 1
        assert mock_sleep.call_count == 0

    @patch("agent.llm_client.time.sleep", return_value=None)
    @patch("agent.llm_client.Groq")
    def test_tpm_429_still_retries_with_backoff(self, mock_groq_class, mock_sleep, mock_config):
        """Per-minute TPM 429 keeps backoff-and-retry behavior rather than raising DailyQuotaExceededError."""
        mock_instance = MagicMock()
        mock_groq_class.return_value = mock_instance

        mock_res = MagicMock(status_code=429)
        tpm_err = groq.RateLimitError(
            message=(
                "Error code: 429 - {'error': {'message': 'Rate limit reached for model `openai/gpt-oss-120b` "
                "on tokens per minute (TPM): Limit 8000, Used 7900, Requested 500. Please try again in 4.5s.'}}"
            ),
            response=mock_res,
            body={"error": {"message": "TPM limit"}},
        )

        mock_choice = MagicMock()
        mock_choice.message.content = "Recovered after TPM backoff."
        mock_choice.message.tool_calls = None
        mock_choice.finish_reason = "stop"
        mock_completion = MagicMock()
        mock_completion.choices = [mock_choice]
        mock_completion.usage = MagicMock(prompt_tokens=10, completion_tokens=5, total_tokens=15)
        mock_completion.model = DEFAULT_MODEL

        mock_instance.chat.completions.create.side_effect = [tpm_err, tpm_err, mock_completion]

        client = GroqClient(config=mock_config)
        resp = client.chat(messages=[{"role": "user", "content": "hi"}])

        assert resp.content == "Recovered after TPM backoff."
        assert mock_instance.chat.completions.create.call_count == 3
        assert mock_sleep.call_count == 2

    @patch("agent.llm_client.Groq")
    def test_max_tokens_capped_per_model_family(self, mock_groq_class, mock_config):
        """GroqClient caps max_tokens to avoid hitting 8K TPM/OTPM ceilings."""
        from dataclasses import replace

        mock_instance = MagicMock()
        mock_groq_class.return_value = mock_instance

        mock_choice = MagicMock()
        mock_choice.message.content = "OK"
        mock_choice.message.tool_calls = None
        mock_choice.finish_reason = "stop"
        mock_completion = MagicMock()
        mock_completion.choices = [mock_choice]
        mock_completion.usage = MagicMock(prompt_tokens=10, completion_tokens=5, total_tokens=15)
        mock_completion.model = DEFAULT_MODEL
        mock_instance.chat.completions.create.return_value = mock_completion

        qwen_cfg = replace(mock_config, model_name="qwen/qwen3.8-27b")
        qwen_client = GroqClient(config=qwen_cfg)
        qwen_client.chat(messages=[{"role": "user", "content": "hi"}], max_tokens=8192)
        qwen_kwargs = mock_instance.chat.completions.create.call_args.kwargs
        assert qwen_kwargs["max_tokens"] <= 2048

        default_cfg = replace(mock_config, model_name=DEFAULT_MODEL)
        default_client = GroqClient(config=default_cfg)
        default_client.chat(messages=[{"role": "user", "content": "hi"}], max_tokens=8192)
        default_kwargs = mock_instance.chat.completions.create.call_args.kwargs
        assert default_kwargs["max_tokens"] <= 3072

    @patch("agent.llm_client.time.sleep", return_value=None)
    @patch("agent.llm_client.Groq")
    def test_otpm_429_halves_max_tokens_on_retry(self, mock_groq_class, mock_sleep, mock_config):
        """OTPM 429 shrinks payload['max_tokens'] on retry instead of re-requesting the same size."""
        from dataclasses import replace

        mock_instance = MagicMock()
        mock_groq_class.return_value = mock_instance

        mock_res = MagicMock(status_code=429)
        otpm_err = groq.RateLimitError(
            message=(
                "Error code: 429 - {'error': {'message': 'Rate limit reached for model `qwen/qwen3.8-27b` "
                "on output tokens per minute (OTPM): Limit 4000, Used 2500, Requested 2048. Please try again in 2.0s.'}}"
            ),
            response=mock_res,
            body={"error": {"message": "OTPM limit"}},
        )

        mock_choice = MagicMock()
        mock_choice.message.content = "Recovered after OTPM reduction."
        mock_choice.message.tool_calls = None
        mock_choice.finish_reason = "stop"
        mock_completion = MagicMock()
        mock_completion.choices = [mock_choice]
        mock_completion.usage = MagicMock(prompt_tokens=10, completion_tokens=5, total_tokens=15)
        mock_completion.model = "qwen/qwen3.8-27b"

        mock_instance.chat.completions.create.side_effect = [otpm_err, mock_completion]

        qwen_cfg = replace(mock_config, model_name="qwen/qwen3.8-27b")
        client = GroqClient(config=qwen_cfg)
        resp = client.chat(messages=[{"role": "user", "content": "hi"}], max_tokens=2048)

        assert resp.content == "Recovered after OTPM reduction."
        assert mock_instance.chat.completions.create.call_count == 2
        first_max = mock_instance.chat.completions.create.call_args_list[0].kwargs["max_tokens"]
        second_max = mock_instance.chat.completions.create.call_args_list[1].kwargs["max_tokens"]
        assert first_max == 2048
        assert second_max == 1024
        assert mock_sleep.call_count == 1
