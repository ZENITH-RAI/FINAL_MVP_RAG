---
name: ralph-loop
description: >-
  Use this skill to run an autonomous problem-solving feedback loop (Hypothesize -> Implement -> Test -> Refine)
  to resolve difficult bugs, build intricate pipelines, or guarantee complete feature verification.
---

# Ralph Loop Protocol

A tight, closed-loop execution pattern for guaranteed problem resolution.

```
       ┌───────────────────────────────┐
       ▼                               │
[1. Formulate Hypothesis]              │
       │                               │
       ▼                               │
[2. Apply Minimal Targeted Edit]       │
       │                               │
       ▼                               │
[3. Run Verification Test Command]     │
       │                               │
       ├─► (Failure / Non-Zero Exit) ──┘
       │
       ▼ (Clean Exit Code 0)
[4. Final Delivery]
```

## Step-by-Step Procedure:

1. **Observe State**:
   - Run the baseline test or reproduction command. Capture the exact failure.
2. **Diagnose**:
   - Trace the call path and identify the exact break point.
3. **Hypothesize**:
   - State what needs to change and why it will satisfy the requirement.
4. **Edit**:
   - Apply the targeted change using surgical file tools.
5. **Verify (The Ralph Check)**:
   - Immediately re-run the verification command.
   - If it still fails, feed the new error back into Step 1 and iterate.
   - Do NOT stop until the verification passes completely.
