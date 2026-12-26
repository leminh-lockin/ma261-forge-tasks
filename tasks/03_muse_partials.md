# muse_partials
Create `gen/muse_partials.py` with at least 10 question families.

- Skills (ids from `content/skills.json`): chain-rule,gradient,directional,linear-approx,implicit-diff
- Focus: tables of values, contour descriptions, unknown functions known only through data at a point
- Family ids start with `muse_partials.`. Mostly levels 3 to 5. Families differ in idea, not only in numbers.
- `Q.check` is independent of the solution: another method or numerical integration. For conceptual questions the callable tests every option; never hard-code the list.
- State domain, orientation and assumptions, so exactly one option is right. Distractors come from real mistakes.
- Numbers must be manageable without a calculator. Same seed, same question. Each build takes under 2 seconds.
- Check: `python -m tools.audit gen.muse_partials --seeds 12 --min-families 10`
