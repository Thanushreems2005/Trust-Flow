# TrustFlow Dependency Audit (A26)

Purpose: Record the A26 `pip-audit` scan of the repository virtual environment
and its known-vulnerability findings without changing any pinned dependency.
Inputs: Existing `.venv` packages, `pip-audit` installed into `.venv` only, and
the PyPI vulnerability service queried by `pip-audit`.
Outputs: The audit date, exact install and audit commands, the findings table,
the skipped-package note, and the no-upgrade statement.
How to run: Run the commands below from the repository root; no requirements
file is modified.
Used by: reviewers of the A26 dependency vulnerability report and future
remediation planning.

## Audit metadata

- Date: 2026-12-27.
- Audit tool: `pip-audit` 2.10.1 installed into `.venv` only.
- Install command:

```powershell
.venv\Scripts\python.exe -m pip install pip-audit
```

- Audit command:

```powershell
.venv\Scripts\python.exe -m pip_audit --local --progress-spinner off
```

- Exit code: `1` because one known vulnerability was found.
- Result summary: `Found 1 known vulnerability in 1 package`.
- No package was upgraded or pinned differently. A `pip freeze` comparison
  before and after installation showed no existing package version removed or
  changed; only `pip-audit` and its new transitive packages were added to the
  virtual environment. No requirements file was edited.

## Findings

| Package | Version | Advisory ID | Fix versions |
| --- | --- | --- | --- |
| pillow | 13.0.0 | CVE-2026-137940 (GHSA-rr9w-vmjp-9cg9) | None published |

## Skipped packages

| Package | Version | Skip reason |
| --- | --- | --- |
| torch | 2.16.0+cpu | Dependency not found on PyPI and could not be audited |

## Remediation note

No upgrade was performed because the frozen models depend on the pinned
environment versions. The `pillow` advisory had no published fix version at the
time of this audit, so it is recorded here for tracking only.
