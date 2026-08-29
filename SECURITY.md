# Security Policy

## Supported versions

The latest 0.x release receives security fixes while the project is pre-1.0.

## Reporting

Use GitHub's private **Report a vulnerability** flow for issues involving crafted NPZ files, path traversal, report injection, unintended data upload, credential exposure, or CI privilege escalation. Do not attach private robot imagery, credentials, or proprietary datasets.

## Input model

- Treat every episode and contract as untrusted input.
- NPZ pickle loading is disabled.
- HTML content is escaped before rendering.
- Report paths are chosen by the caller; scans never overwrite source episodes.
- EmbodiedLint does not execute code embedded in data or contracts.
- EmbodiedLint has no telemetry, remote inference, or upload feature.

This tool is not a safety boundary for robot motion.

