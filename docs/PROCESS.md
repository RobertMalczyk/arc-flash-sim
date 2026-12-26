# How to run a project like this with AI

Seven steps, each with the example from this project.

1. **Start with a question, not a program.** Ours: what is the pressure, and how far does the wall bend?
2. **Write the chain.** For every step: what goes in, what comes out, in which units. Every gap is a future bug. Ours had twelve gaps at first.
3. **Find other people's data before you build.** Measurements if you can get them.
4. **Split the work into small pieces.** Each gets a card (below) *before* anyone sees a result.
5. **Tune on one data set, test on another.** Freeze the tuned number and the limit first.
6. **When something breaks, look for the cause.** Then repeat the earlier tests.
7. **Get a second pair of eyes.** A separate AI session that did not write the code looks for errors. A person decides what to do about them.

## Task card

```
Task:            one observable result
Input:           files, values, units, where they come from
Output:          files and quantities, units
Compare with:    hand calculation, another program, or a measurement
Limit:           number, fixed before the run
Broken input:    what we damage on purpose, and which check must catch it
Repeat:          earlier tests touched by this change
Result:          PASS / FAIL / BLOCKED, value, evidence file
```

Example, the first piece: *build a 0.5 × 0.5 × 0.4 m box*. Input: dimensions. Output: a geometry file. Compare with: volume by hand, 0.100 m³.
Limit: 10⁻⁶ relative. Broken input: one changed file, which the checksum must catch.

## Rules that mattered

- PASS needs a run, a met limit and stored evidence. FAIL means the limit was exceeded. BLOCKED means there is nothing to compare with, or the uncertainty is too large.
- Never move a limit after seeing the result.
- Test the test: if a broken input passes, the test is wrong.
- Check the joints between programs. The force leaving the gas must equal the force reaching the plate, here within 1 %.
- Keep failures in the table. Ours ended with 153 passed, 5 failed and 27 blocked. 68 of 93 pieces passed the first time.
