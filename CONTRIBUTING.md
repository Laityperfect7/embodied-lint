# Contributing

EmbodiedLint values narrow rules, reproducible evidence, and explicit false-positive boundaries.

## Before proposing a rule

Provide:

1. a real failure mode and, when available, an upstream issue or contract;
2. a minimal corrupted episode that should trigger;
3. a clean control that must stay silent;
4. the evidence shown to a user;
5. legitimate tasks or embodiments that can resemble the failure;
6. a remediation that does not mutate or delete source data.

Rules that require undocumented semantics should depend on an explicit contract/manifest. VLM-based judgments must be experimental and cannot create default hard failures.

## Setup

```bash
git clone https://github.com/Laityperfect7/embodied-lint.git
cd embodied-lint
python -m venv .venv
python -m pip install -e ".[dev]"
```

Run the full gate:

```bash
pytest --cov=embodied_lint --cov-report=term-missing
ruff check .
ruff format --check .
mypy src
```

## Design rules

- Keep the required dependency set small.
- Keep scanning local and read-only.
- Disable unsafe pickle/object loading.
- Preserve stable `EL###` rule meanings.
- Return evidence and a bounded remediation with every finding.
- Distinguish structural errors, suspicious warnings, and informational context.
- Do not market heuristic scores as policy-success or safety guarantees.
- Import heavy format/framework integrations lazily.

## Pull requests

Use focused, imperative commits. Explain the silent failure, detection method, computational cost, and false-positive boundary. Device- or framework-specific changes must include a no-hardware fixture suitable for CI.

By contributing, you agree that your contribution is licensed under the MIT License.

