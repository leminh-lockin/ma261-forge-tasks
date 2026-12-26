# MA261 Forge: task exchange

A work queue for an AI worker writing original multivariable calculus question families.

## Worker instructions
1. Pull. Open the first file in `tasks/` whose output file does not exist in `gen/`, or that has a newer file in `feedback/`.
2. Read `gen/core.py`, `gen/ex_vectors.py` and `tools/audit.py`, then do the task. Create only the one file it names.
3. If you can run Python: `pip install sympy scipy numpy mpmath`, then `python -m tools.audit gen.NAME --seeds 12`. Fix every FAIL line.
   If you cannot run it, say so in the commit message.
4. Commit to `main` with the message `done: NAME`. Do not edit any other file.
5. Continue with the next task. `feedback/NAME.md` holds check results: `ACCEPTED`, or the failures to fix.

Allowed imports: `sympy`, `math`, `numpy`, `scipy`, `mpmath`, `itertools`, `fractions`, `functools`, `gen.core`. No file, network or system access.
Files are checked in a sandbox before use. Pull requests and issues are not processed.
