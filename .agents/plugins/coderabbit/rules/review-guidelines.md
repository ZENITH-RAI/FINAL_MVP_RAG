# CodeRabbit Review Standards

When conducting code reviews or PR audits:

1. **High Signal-to-Noise Ratio**:
   - Focus on logic bugs, race conditions, edge cases, resource leaks, security vulnerabilities, and backward compatibility.
   - Avoid nitpicking subjective preferences unless they violate explicit team standards.
2. **Actionable Feedback**:
   - Provide concrete replacement diffs or exact line numbers for every flagged issue.
3. **Structured Review Format**:
   - **Summary of Changes**: 1-2 sentence overview of intent.
   - **Walkthrough**: Key files and architectural impact.
   - **Critical / Major Findings**: Issues that must be resolved before merging.
   - **Minor Suggestions**: Optional optimizations or readability tweaks.
