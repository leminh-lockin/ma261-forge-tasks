"""Contract for question families. Read gen/ex_vectors.py for a complete example.

A family is a function build(rng) -> Q, registered with @family(...).
rng is a random.Random; the same seed must always give the same question.
Q.answer and every distractor are sympy expressions, or plain strings for conceptual questions.
Q.check is an INDEPENDENT recomputation of the answer (another method or numeric), never a copy of the solution code:
  - computational: a number or sympy expression that must equal Q.answer
  - conceptual: a callable returning a list of booleans, one per option in the order [answer, *distractors],
    True exactly for the correct option.
Text is Markdown with $...$ LaTeX. Use tex(expr) to format sympy objects.
"""
import random
from dataclasses import dataclass, field
from typing import Any, Callable
import sympy as sp

FAMILIES: dict[str, "Family"] = {}
KINDS = {"compute", "concept", "reverse", "missing-info", "diagram", "counterexample", "theorem-choice", "invalid-use",
         "sign-orientation", "equivalent", "region", "order-change", "substitution", "multi-topic", "unfamiliar", "find-error"}
# Mistake categories used by the mistake notebook.
ERRORS = {"concept", "theorem", "coordinates", "region", "orientation", "sign", "algebra", "prerequisite", "formula", "misread", "calculation"}


@dataclass
class Q:
    stem: str
    answer: Any
    distractors: list            # exactly 4 tuples: (value, error category from ERRORS, "why a student picks this")
    solution: list               # worked steps, each a short Markdown string; the last states the answer
    idea: str                    # one or two sentences: the concept to remember
    hints: list                  # 2-3 progressive hints that do not give the answer
    check: Any
    viz: dict | None = None      # optional parameters for a front-end visual


@dataclass
class Family:
    id: str
    skills: list                 # first is the main skill, ids from content/skills.json
    level: int                   # 0 repair, 1 basic, 2 routine, 3 Purdue style, 4 mixed multi-step, 5 unfamiliar transfer
    kind: str
    seconds: int                 # expected time for a well prepared student
    title: str
    build: Callable = field(repr=False, default=None)


def family(id, skills, level, kind, seconds, title):
    def deco(f):
        assert id not in FAMILIES, f"duplicate family {id}"
        assert kind in KINDS and 0 <= level <= 5, id
        FAMILIES[id] = Family(id, skills, level, kind, seconds, title, f)
        return f
    return deco


def tex(e):
    return e if isinstance(e, str) else sp.latex(sp.sympify(e))


def vec(v):
    return r"\langle " + ", ".join(tex(c) for c in v) + r"\rangle"


def nz(rng, lo, hi):
    """Random nonzero integer."""
    return rng.choice([k for k in range(lo, hi + 1) if k])


def make(fid, seed):
    return FAMILIES[fid].build(random.Random(f"{fid}:{seed}"))
