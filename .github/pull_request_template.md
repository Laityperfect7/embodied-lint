## Silent failure

<!-- What robot-data contract failure does this change expose or prevent? -->

## Evidence

<!-- Link the contract and show deterministic evidence. Do not include private data. -->

## False-positive boundary

<!-- Which legitimate tasks, controllers, or embodiments can resemble this failure? -->

## Validation

- [ ] A corrupted fixture triggers for the intended reason.
- [ ] A clean control remains silent.
- [ ] Source episodes are never mutated.
- [ ] Public rule IDs retain their meaning.
- [ ] Documentation states limitations and remediation.
- [ ] `pytest`, Ruff, and Mypy pass.

