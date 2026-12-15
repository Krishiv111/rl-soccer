# Log

Before each run: what you expect and why (one line). After: what happened.
After each reading: the problem, the fix, what you still don't understand.

## Mon Dec 14: bandit

### Reading: Sutton & Barto ch. 2
- Problem: an agent that always picks what has worked so far (greedy) can lock onto one action forever. If it dribbles and scores, it keeps dribbling and never tries passing, so scoring doesn't prove it found the best play.
- Fix: epsilon-greedy. Each step there's a fixed chance epsilon (0.1 = 10%) of picking a random action from all of them; otherwise pick the highest estimate. Estimates are running averages updated one step at a time, with no growing list of rewards.
- Still don't understand: running the update rule by hand with numbers (rewards 2 then 4 should give 3). And how this carries over when the best action depends on the situation (the state), which comes in REINFORCE.

### Run: `python -m experiments.bandit_testbed` (eps 0, 0.01, 0.1)
- Prediction:
  1. eps 0.1 has the highest average reward at 1000 steps: it explores the most, so it finds the best arm over time.
  2. Greedy (eps 0) picks the best arm about 10% of the time by the end.
  3. eps 0.1 is ahead at 1k steps; at 10k steps eps 0.01 wins, because it keeps exploring and eventually finds the best arm, just more slowly.
- Result (commit d613802, seed 0; averages over the last 100 steps, or the last 1000 for the 10k run):
  - 1000 steps, 2000 runs: eps 0 reward 1.04, best arm 35% | eps 0.01: 1.30, 58% | eps 0.1: 1.37, 80%
  - 10000 steps, 300 runs: eps 0.01 reward 1.50, best arm 85% | eps 0.1: 1.39, 88%. 0.01 overtakes on reward around step 2000.
  - Q1 right. Q2 wrong: greedy found the best arm 35% of the time, not 10%. Q3 right on the outcome, wrong on the reason (see chat).
- What I got wrong and why:
  - Q2: I guessed greedy would find the best arm 10% of the time, but 10% is what pure random gets. Greedy isn't random: it sticks with the first arm that pays well, and about a third of the time that's the best one. The other 65% it's stuck on a worse arm forever.
  - Q3: I said 0.01 wins long-run because it explores more. It explores less. 0.1 wins early because it explores more, so it finds the best action sooner. 0.01 wins late because once both know the best action, 0.1 keeps wasting 10% of its turns on random moves while 0.01 wastes only 1%.
  - Also got wrong today: I thought epsilon 0.1 meant a block of steps spent exploring. It's a 10% chance on every step, so about 100 out of 1,000, at random times. And I had the dart backwards at first: dart less than epsilon means explore, otherwise exploit.

### Why explore at all?
- Because a favorite is not known, it's guessed. An agent that has only tried chocolate could say chocolate is its favorite, but it has never tried the other flavors. Exploring is how it checks the guess. The cost is that every random try might be a worse action, which is why epsilon stays small.

## Tue Dec 15: REINFORCE

### Reading: Sutton & Barto 13.1-13.3
- Problem:
- Fix:
- Still don't understand:

### Run: `uv run python -m experiments.short_corridor` (alpha 2^-12, 2^-13, 2^-14)
- Prediction:
- Result:

### Why does the gradient use log-probability?
-
