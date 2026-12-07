"""
tests/test_groq_connection_cli.py
=================================
Offline mocked unit tests (and an opt-in skipped live test) for
`python factory.py test-groq`.
"""

import os
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import groq
import pytest

from factory import main as factory_cli_main


def _mock_chat_completion(content: str, model: str = "openai/gpt-oss-120b"):
    return SimpleNamespace(
        model=model,
        choices=[
            SimpleNamespace(
                finish_reason="stop",
                message=SimpleNamespace(content=content, tool_calls=None),
            )
        ],
        usage=SimpleNamespace(prompt_tokens=18, completion_tokens=6, total_tokens=24),
    )


class TestGroqConnectionCLI:
    """Offline tests verifying `factory.py test-groq` with mocked Groq SDK."""

    def test_test_groq_success_with_model_name_no_runs_created(self, monkeypatch, tmp_path, capsys):
        monkeypatch.chdir(tmp_path)
        secret_key = "gsk_mock_live_test_secret_9988776655"
        monkeypatch.setenv("GROQ_API_KEY", secret_key)
        monkeypatch.setenv("MODEL_NAME", "openai/gpt-oss-120b")

        mock_sdk = MagicMock()
        mock_sdk.chat.completions.create.return_value = _mock_chat_completion(
            "GROQ_CONNECTION_OK", model="openai/gpt-oss-120b"
        )

        with patch("agent.llm_client.Groq", return_value=mock_sdk) as m_groq:
            rc = factory_cli_main(["test-groq"])

        out = capsys.readouterr()
        assert rc == 0
        m_groq.assert_called_once_with(api_key=secret_key)
        call_kwargs = mock_sdk.chat.completions.create.call_args.kwargs
        assert call_kwargs["model"] == "openai/gpt-oss-120b"
        assert call_kwargs["max_tokens"] <= 128
        assert "GROQ_CONNECTION_OK" in call_kwargs["messages"][0]["content"]

        assert "Connection Status: SUCCESS" in out.out
        assert "Configured Model:  openai/gpt-oss-120b" in out.out
        assert "API Response:      Yes" in out.out
        assert "Response Preview:  GROQ_CONNECTION_OK" in out.out
        assert secret_key not in out.out
        assert secret_key not in out.err
        assert not (tmp_path / "runs").exists()

    def test_test_groq_model_override_supported_and_unsupported(
        self, monkeypatch, tmp_path, capsys
    ):
        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv("GROQ_API_KEY", "gsk_mock_override_secret_123456")
        monkeypatch.setenv("MODEL_NAME", "openai/gpt-oss-120b")

        mock_sdk = MagicMock()
        mock_sdk.chat.completions.create.return_value = _mock_chat_completion(
            "GROQ_CONNECTION_OK", model="openai/gpt-oss-20b"
        )

        with patch("agent.llm_client.Groq", return_value=mock_sdk):
            rc = factory_cli_main(["test-groq", "--model", "openai/gpt-oss-20b"])

        out = capsys.readouterr()
        assert rc == 0
        assert mock_sdk.chat.completions.create.call_args.kwargs["model"] == "openai/gpt-oss-20b"
        assert "Configured Model:  openai/gpt-oss-20b" in out.out

        # Unsupported override fails cleanly without invoking Groq SDK
        with patch("agent.llm_client.Groq") as m_groq_bad:
            rc_bad = factory_cli_main(["test-groq", "--model", "unsupported/fake-model"])

        err = capsys.readouterr().err
        assert rc_bad == 1
        assert m_groq_bad.call_count == 0
        assert "not supported" in err
        assert "Connection Status: FAILED" in err
        assert not (tmp_path / "runs").exists()

    def test_test_groq_handles_bad_key_unavailable_model_network_and_rate_limit(
        self, monkeypatch, tmp_path, capsys
    ):
        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv("MODEL_NAME", "openai/gpt-oss-120b")

        # 1. Invalid key format never leaks secret and never calls SDK
        bad_secret = "sk_bad_secret_do_not_leak_4321"
        monkeypatch.setenv("GROQ_API_KEY", bad_secret)
        with patch("agent.llm_client.Groq") as m_groq:
            rc_key = factory_cli_main(["test-groq"])
        err_key = capsys.readouterr().err
        assert rc_key == 1
        assert m_groq.call_count == 0
        assert "Key should start with gsk_" in err_key
        assert bad_secret not in err_key

        # Valid key for subsequent SDK error branches
        live_secret = "gsk_mock_secret_never_print_123456"
        monkeypatch.setenv("GROQ_API_KEY", live_secret)

        # 2. SDK AuthenticationError (401)
        mock_auth_sdk = MagicMock()
        mock_auth_sdk.chat.completions.create.side_effect = groq.AuthenticationError(
            message="Invalid API key",
            response=MagicMock(status_code=401),
            body={"error": {"message": "Invalid API key"}},
        )
        with patch("agent.llm_client.Groq", return_value=mock_auth_sdk):
            rc_auth = factory_cli_main(["test-groq"])
        err_auth = capsys.readouterr().err
        assert rc_auth == 1
        assert "Invalid Groq API Key" in err_auth
        assert live_secret not in err_auth

        # 3. Unavailable model (404 / model_not_found)
        mock_404_sdk = MagicMock()
        mock_404_sdk.chat.completions.create.side_effect = groq.NotFoundError(
            message="model_not_found",
            response=MagicMock(status_code=404),
            body={"error": {"message": "model_not_found"}},
        )
        mock_404_sdk.models.list.return_value = SimpleNamespace(
            data=[SimpleNamespace(id="openai/gpt-oss-20b")]
        )
        with patch("agent.llm_client.Groq", return_value=mock_404_sdk):
            rc_404 = factory_cli_main(["test-groq"])
        err_404 = capsys.readouterr().err
        assert rc_404 == 1
        assert "not available" in err_404

        # 4. Network connection error
        mock_net_sdk = MagicMock()
        mock_net_sdk.chat.completions.create.side_effect = groq.APIConnectionError(
            request=MagicMock()
        )
        with (
            patch("agent.llm_client.Groq", return_value=mock_net_sdk),
            patch("agent.llm_client.time.sleep"),
        ):
            rc_net = factory_cli_main(["test-groq"])
        err_net = capsys.readouterr().err
        assert rc_net == 1
        assert "Failed to connect to Groq API" in err_net

        # 5. Rate-limit error (TPD 429)
        mock_rl_sdk = MagicMock()
        mock_rl_sdk.chat.completions.create.side_effect = groq.RateLimitError(
            message="Rate limit reached on tokens per day (TPD): Limit 200000, Used 200000, Requested 100.",
            response=MagicMock(status_code=429, headers={}),
            body={"error": {"message": "TPD exceeded"}},
        )
        with patch("agent.llm_client.Groq", return_value=mock_rl_sdk):
            rc_rl = factory_cli_main(["test-groq"])
        err_rl = capsys.readouterr().err
        assert rc_rl == 1
        assert "daily token quota (TPD)" in err_rl
        assert not (tmp_path / "runs").exists()


@pytest.mark.skipif(
    os.getenv("DEVFACTORY_RUN_LIVE_GROQ") != "1",
    reason="Opt-in live Groq connection check skipped by default (set DEVFACTORY_RUN_LIVE_GROQ=1 to run).",
)
def test_opt_in_live_groq_connection_cli(capsys):
    """Opt-in live Groq check using .env GROQ_API_KEY and MODEL_NAME."""
    rc = factory_cli_main(["test-groq"])
    captured = capsys.readouterr()
    assert rc == 0, captured.err
    assert "Connection Status: SUCCESS" in captured.out
    assert "API Response:      Yes" in captured.out
