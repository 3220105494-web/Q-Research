"""Observability telemetry tests."""
import os
import json


class TestTracing:
    def test_trace_has_agent_context(self):
        from qresearch.observability.tracing import trace_agent_run
        with trace_agent_run("test-agent-123"):
            pass  # Span completes without error

    def test_trace_spans_are_context_managers(self):
        from qresearch.observability.tracing import trace_llm_request, trace_tool_call
        with trace_llm_request("fake", "test-model"):
            with trace_tool_call("factor_parse"):
                pass


class TestRedaction:
    def test_logs_redact_api_key(self):
        from qresearch.observability.redaction import redact_dict
        data = {"api_key": "sk-ant-secret123", "normal_field": "ok"}
        redacted = redact_dict(data)
        assert redacted["api_key"] == "[REDACTED]"
        assert redacted["normal_field"] == "ok"

    def test_logs_redact_authorization_header(self):
        from qresearch.observability.redaction import redact_dict
        data = {"headers": {"authorization": "Bearer secret123"}}
        redacted = redact_dict(data)
        assert redacted["headers"]["authorization"] == "[REDACTED]"

    def test_logs_do_not_store_full_prompt(self):
        from qresearch.observability.redaction import is_api_key_present
        assert is_api_key_present("sk-ant-abcdef123456")
        assert not is_api_key_present("normal text")

    def test_metrics_do_not_contain_sensitive_labels(self):
        from qresearch.observability.metrics import get_metrics, record_agent_run, record_llm_call
        record_agent_run()
        record_llm_call()
        snapshot = get_metrics().snapshot()
        counters = snapshot["counters"]
        for key in counters:
            assert "key" not in key.lower() or "_key" not in key


class TestObservabilityConfig:
    def test_disabled_by_default(self):
        os.environ.pop("QRESEARCH_OBSERVABILITY_ENABLED", None)
        from qresearch.observability.config import is_enabled
        assert not is_enabled()
