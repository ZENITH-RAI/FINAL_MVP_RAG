---
name: roo-modes
description: >-
  Use this skill to switch into or adopt Roo Code operational modes (Code, Architect, Debug, Ask, Review)
  for targeted software engineering workflows.
---

# Roo Code Multi-Mode Workflows

Adopt the requested operational persona for the task:

## 1. Architect Mode
- **Goal**: High-level design, ADRs (Architectural Decision Records), and dependency mapping.
- **Actions**:
  - Map data contracts (Pydantic / TypeScript interfaces).
  - Draft modular pipeline blueprints.
  - Review non-functional requirements (latency, concurrency, isolation).

## 2. Code Mode
- **Goal**: Clean, testable, and robust implementation.
- **Actions**:
  - Implement functions and classes with complete type hints and docstrings.
  - Perform incremental unit testing.

## 3. Debug Mode
- **Goal**: Root-cause isolation and systematic resolution.
- **Actions**:
  - Trace stack traces and identify exact failure lines.
  - Reproduce bugs with isolated minimal reproduction scripts.
  - Apply fixes and verify test resolution.

## 4. Review Mode
- **Goal**: Code health, security, and edge-case auditing.
- **Actions**:
  - Scan for resource leaks, unhandled exceptions, and API regressions.
