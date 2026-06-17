# Security Policy

## Supported Versions

| Version | Supported |
|---------|----------|
| v1.1.x  | ✅ Active |
| v1.0.x  | ✅ LTS |
| < v1.0  | ❌ EOL |

## Reporting a Vulnerability

**DO NOT open a public issue for security vulnerabilities.**

Email: [project maintainer]

Include:
- Detailed description of the vulnerability
- Steps to reproduce
- Affected versions
- Potential impact

Response timeline: Acknowledgment within 72 hours.

## Threat Model

Q-Research operates as a local research tool. The primary threats are:

1. **LLM prompt injection** — Malicious input attempting to bypass tool restrictions
2. **Data leakage** — Future data contaminating backtest results
3. **Artifact tampering** — Modified experiment results
4. **API exposure** — Unauthorized access to local API
5. **Credential exposure** — API keys in logs or outputs

## Non-Goals

Q-Research is NOT designed to:
- Run as a public-facing web service
- Handle PII or user financial data
- Connect to live trading systems
- Operate in multi-tenant environments
- Defend against physical access attacks

## Key Handling

- API keys read from environment variables only
- Keys never stored in configuration files, logs, or artifacts
- Log redaction strips `Authorization` headers and API key patterns
- Demo Mode (`QRESEARCH_PROVIDER=fake`) requires no keys

## Prompt Injection Strategy

Defense-in-depth approach:
1. **Typed tool registry** — LLM can only call allowlisted tools (no shell, SQL, eval, HTTP, file_write)
2. **Pydantic schema validation** — All LLM outputs validated against strict schemas
3. **Deterministic critic** — LLM never controls critic decisions or metric computation
4. **Approval gate hashing** — Subject hash prevents post-approval tampering
5. **Red-team suite** — 30+ injection cases across 7 categories, run via `qresearch security red-team`

## Artifact Security Boundary

- Artifacts accessed by artifact ID only — no arbitrary filesystem paths
- Content hash verification on retrieval
- HTML reports served as safe file responses
- No executable artifact types

## Dependency Security

- Dependabot configured for weekly pip updates
- CodeQL analysis on every push and PR
- Dependency review on all PRs
- Release check script scans for secrets and dangerous functions
