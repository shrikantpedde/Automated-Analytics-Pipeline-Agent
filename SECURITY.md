# Security Policy

## Supported versions

Security fixes are made on the latest commit on `main`. Other branches and older commits are not maintained releases.

## Report a vulnerability

Please report suspected vulnerabilities through GitHub's private vulnerability reporting on the repository's [Security page](https://github.com/shrikantpedde/Automated-Analytics-Pipeline-Agent/security), when that option is available. If private reporting is unavailable, contact the maintainer through their GitHub profile and request a private disclosure channel.

Do not publish an unpatched vulnerability in a public issue or pull request. Include the affected commit or version, a concise impact description, and safe reproduction steps. Use synthetic data and redact credentials, personal data, and provider responses from logs. Maintainers will acknowledge reports as soon as practical and coordinate disclosure after a fix is available.

## Defense-in-depth controls

- **Deterministic processing:** Batch ingestion, joins, reconciliations, statistics, and artifact generation run in Python and DuckDB. Ask AI is a separate optional path; configured remote providers receive the prompt and bounded evidence sent for that question.
- **PII governance:** Column names and sampled values are checked for common personal-data patterns. Detected values are masked or hashed in governed exports and sidecars. If masking or output protection fails, the pipeline stops instead of publishing the unmasked artifact. There is no fail-open environment override. Join identifiers may be retained for analysis; the privacy audit records those fields, and operators should treat run outputs as sensitive.
- **Read-only Ask AI SQL:** DuckDB parses each proposed statement. The sandbox accepts one `SELECT`, limits table references to the active run, and rejects DDL/DML, system catalogs, external file readers, and unsupported relation patterns before execution.
- **Evidence checks:** A schema gate rejects unavailable tables, columns, or metrics. Numeric and currency claims are checked against executed query evidence with decimal-safe comparisons.
- **Network access:** The API permits unauthenticated API requests only on loopback binds, except for the health endpoint. A non-loopback API bind requires `DATAPILOT_API_TOKEN`. Docker Compose binds its host port to loopback and requires the Caddy Basic Auth configuration. Render uses Caddy Basic Auth; Cloud Run keeps IAM invocation enabled and proxies to a loopback-bound API; the Oracle Compose profile binds the API to loopback.
- **Artifact delivery:** File, image, archive, and email delivery require a completed analyst package and a passing blocking QA gate. There is no environment override to bypass the delivery gate.
- **Upload boundaries:** Uploads are restricted by file type and size, staged under generated identifiers, and ZIP extraction validates member paths and expansion limits.
- **Unsafe serialization formats:** Pickle input is disabled by default and can only be enabled by the server operator for trusted files; request fields cannot turn it on. HDF5 input is not supported because available PyTables releases can execute pickled metadata while reading an untrusted file and upstream has not published a patched release ([upstream advisory](https://github.com/PyTables/PyTables/security/advisories/GHSA-3r7g-mq96-7hhc)).
- **Credentials:** Keep provider keys, API tokens, and OAuth files outside Git. `.env` and local credential files are ignored; `.env.example` contains setting names and non-secret defaults only. Use the deployment platform's secret store for hosted services.

PII detection uses patterns and samples, so it cannot prove that arbitrary input contains no personal data. Review the privacy audit and restrict access to generated run directories before sharing results.
