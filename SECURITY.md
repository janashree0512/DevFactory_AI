# Security Policy

## Supported Versions

This project is an academic capstone. There are no production releases. All code is provided as-is for educational purposes.

| Version | Supported |
|:--------|:----------|
| `main` branch | ✅ Best-effort |

## Reporting a Vulnerability

If you discover a security vulnerability in CodeMate AI or DevFactory AI, please report it responsibly:

1. **Do not** open a public GitHub issue for security vulnerabilities.
2. Email the project maintainer at the address listed in the GitHub profile, with subject line `[SECURITY] CodeMate AI — <brief description>`.
3. Include:
   - A description of the vulnerability and its potential impact.
   - Steps to reproduce (a minimal proof-of-concept is helpful).
   - The version/commit hash you tested against.

You can expect an acknowledgement within 72 hours and a fix or mitigation plan within 14 days for confirmed vulnerabilities.

## Known Security Limits

See [docs/SAFETY.md](docs/SAFETY.md) for a full threat model and list of known limits.

**Summary of key limits:**
- The AST scanner is heuristic — it does not catch all dangerous patterns.
- Symlinks inside `workspace/` can escape the workspace jail.
- Child processes inherit the parent environment (including `GROQ_API_KEY`).
- The Streamlit dashboard has no authentication — do not expose it on a public network.
