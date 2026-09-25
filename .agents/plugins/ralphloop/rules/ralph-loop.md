# Ralph Loop Execution Principles

When executing inside a Ralph Loop:

1. **Iterative Verification Gate**:
   - Never declare a problem solved based on code intuition alone.
   - Run the compiler, linter, or test script after every modification.
2. **Read Error Signals Deeply**:
   - Inspect full error traces, line numbers, and stderr outputs.
   - Differentiate symptoms from root causes.
3. **Hypothesis-Driven Fixes**:
   - Formulate a clear hypothesis: *"Line X fails because Y is null; fixing Y will allow Z to run."*
   - Test the hypothesis immediately by re-running the verification command.
4. **Loop Exit Condition**:
   - Exit the loop only when the automated test or verification passes cleanly with exit code 0.
