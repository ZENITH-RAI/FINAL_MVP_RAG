---
name: code-review
description: >-
  Use this skill when the user asks for a CodeRabbit review, PR audit, security check,
  or architectural health evaluation of recent code changes or specific modules.
---

# CodeRabbit Automated Review Workflow

Conduct a high-signal, comprehensive code audit.

## Review Steps

1. **Identify Target Changes**:
   - Check `git status` / `git diff` or inspect target files specified by the user.
2. **Multi-Faceted Analysis**:
   - **Correctness & Logic**: Are there off-by-one errors, unhandled edge cases, or broken error handling?
   - **Security**: Look for SQL injection, unsanitized inputs, hardcoded secrets, or path traversal.
   - **Performance**: Look for $O(N^2)$ loops, missing DB indexes, redundant LLM/API calls, or missing connection pool releases.
   - **Maintainability**: Clear naming, consistent typing, modularity.
3. **Format Output**:
   - Generate a structured review with:
     - **PR / Changes Summary**
     - **Key Architectural Changes**
     - **Actionable Findings** (with specific code diff suggestions)
     - **Verdict**: (Approve / Request Changes / Informational)
