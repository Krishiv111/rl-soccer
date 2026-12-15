# Log

Before each run: what you expect and why (one line). After: what happened.
After each reading: the problem, the fix, what you still don't understand.

## Mon Dec 14: bandit

### Reading: Sutton & Barto ch. 2
- Problem:
- Fix:
- Still don't understand:

### Run: `python -m experiments.bandit_testbed` (eps 0, 0.01, 0.1)
- Prediction:
  1. eps 0.1 has the highest average reward at 1000 steps: it explores the most, so it finds the best arm over time.
  2. Greedy (eps 0) picks the best arm about 10% of the time by the end.
  3. eps 0.1 is ahead at 1k steps; at 10k steps eps 0.01 wins, because it keeps exploring and eventually finds the best arm, just more slowly.
- Result:

### Why explore at all?
-
