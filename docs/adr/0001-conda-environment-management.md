# ADR 0001: Use Conda for the project environment

- Status: accepted
- Date: 2026-08-17

## Context

The project blueprint originally proposed `uv`. The project owner uses Conda as the standard
local environment manager and wants Python versions isolated from the system installation.
Using Conda and `uv` as competing dependency authorities would make setup and troubleshooting
harder to explain.

## Decision

Use a dedicated Conda environment named `studypilot` with Python 3.12. Keep project metadata,
runtime dependencies, and development dependency groups in `pyproject.toml`; let the pip instance
inside that isolated Conda environment install the local project. `environment.yml` is the
reproducible entry point.

## Consequences

- The system Python installation is not modified.
- Developers use `conda env create -f environment.yml` and then activate `studypilot`.
- The repository does not contain `uv.lock`.
- A resolved environment export should be refreshed after stage dependency sets stabilize.
