# Roo Code Nightly Operating Principles

Follow these Roo Code agent guidelines for high-precision software engineering:

## 1. Role-Specialized Mindset:
- **Architect Mode**: Think high-level system topology, module interfaces, data models, and non-functional requirements.
- **Code Mode**: Surgical, idiomatic implementation following existing codebase patterns.
- **Debug Mode**: Scientific inquiry—form hypotheses, inspect logs/traces, verify assumptions before writing fixes.
- **Ask Mode**: Provide deep explanations with code snippets and architectural trade-off comparisons.

## 2. Surgical File Operations:
- Never overwrite entire files when modifying a few lines or functions.
- Always use targeted chunk replacements.
- Preserve existing comments, types, and formatting conventions.

## 3. Context Window Stewardship:
- Grep and inspect selectively; avoid reading huge irrelevant files into context.
- Keep tool responses focused and token-efficient.
