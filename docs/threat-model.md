# Q-Research Threat Model

## Assets
- Research results and experiment data
- Factor expressions and DSL
- Agent state and approval records
- API keys (DeepSeek, etc.)
- Artifact integrity

## Threat Actors
- Malicious user input (prompt injection)
- Compromised LLM provider response
- Corrupted data files
- Unauthorized local API access

## Controls

| Threat | Control |
|--------|---------|
| LLM prompt injection | Typed tool registry (allowlist), Pydantic validation, no eval/exec/shell |
| LLM response manipulation | Schema validation, deterministic metric computation |
| Test data leakage | Triple gate (frozen selection + PRE_TEST + human approval) |
| Artifact tampering | Content hash verification, ID-based access |
| Credential exposure | Env vars only, log redaction, no config file storage |
| API abuse | Token auth (optional), localhost binding, CORS allowlist |

## Non-Goals
- Physical access attacks
- Multi-tenant isolation
- DDoS protection
- Network-level attacks (handled by deployment layer)
