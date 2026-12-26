"""Audit question families. Usage: python -m tools.audit gen.module [--seeds 12]   (exit 1 on any failure)"""
import argparse, concurrent.futures as cf, importlib, json, pathlib, re, signal, sys
import sympy as sp
from gen import core

SKILLS = pathlib.Path("content/skills.json")


def num(e):
    v = complex(sp.N(sp.sympify(e), 30))
    if abs(v.imag) > 1e-9 or v != v or abs(v) == float("inf"): raise ValueError(f"not a finite real: {e}")
    return v.real


def same(a, b, rng):
    """Equality of numbers, expressions or tuples, tested at random points for expressions with symbols."""
    if isinstance(a, (tuple, list, sp.MatrixBase, sp.Tuple)):
        return isinstance(b, (tuple, list, sp.MatrixBase, sp.Tuple)) and len(a) == len(b) and all(same(x, y, rng) for x, y in zip(a, b))
    if isinstance(b, (tuple, list, sp.MatrixBase, sp.Tuple)): return False
    a, b = sp.sympify(a), sp.sympify(b)
    syms = sorted(a.free_symbols | b.free_symbols, key=str); good = 0
    for _ in range(12 if syms else 1):
        pt = {s: sp.Rational(rng.randint(11, 290), 100) for s in syms}
        try: x, y = num(a.subs(pt)), num(b.subs(pt))
        except (ValueError, TypeError): continue
        good += 1
        if abs(x - y) > 1e-7 * max(1, abs(x), abs(y)): return False
    if not good: raise ValueError(f"cannot evaluate {a} / {b}")
    return True


def texts(q): return [q.stem, q.idea, *q.solution, *q.hints, *[d[2] for d in q.distractors], *[x for x in [q.answer, *[d[0] for d in q.distractors]] if isinstance(x, str)]]


def problems(fid, seed):
    import random
    rng = random.Random(seed); out = []
    q = core.make(fid, seed); r = core.make(fid, seed)
    if (q.stem, str(q.answer), str(q.distractors)) != (r.stem, str(r.answer), str(r.distractors)): out.append("not deterministic")
    if len(q.distractors) != 4: return [f"needs 4 distractors, has {len(q.distractors)}"]
    for d in q.distractors:
        if len(d) != 3 or d[1] not in core.ERRORS or len(d[2]) < 15: out.append(f"bad distractor tuple {d}")
    opts = [q.answer, *[d[0] for d in q.distractors]]
    concept = all(isinstance(o, str) for o in opts)
    if concept:
        if len({re.sub(r"\s+", "", o) for o in opts}) != 5: out.append("duplicate options")
        if not callable(q.check): out.append("conceptual question needs a callable check")
        else:
            got = [bool(b) for b in q.check()]
            if got != [True, False, False, False, False]: out.append(f"check() says {got}")
    elif any(isinstance(o, str) for o in opts): out.append("options mix strings and expressions")
    else:
        for i in range(5):
            for j in range(i):
                if same(opts[i], opts[j], rng): out.append(f"options {j},{i} equal: {opts[i]}")
        c = q.check() if callable(q.check) else q.check
        if not same(q.answer, c, rng): out.append(f"answer {q.answer} != independent check {c}")
    if not 2 <= len(q.hints) <= 3: out.append("needs 2-3 hints")
    if len(q.solution) < 2: out.append("solution needs at least 2 steps")
    for t in texts(q):
        if t.count("$") % 2: out.append(f"odd number of $ in: {t[:90]}")
        if re.search(r"[\t\x07\x08\x0b\x0c\r]", t): out.append(f"broken backslash escape in: {t[:90]!r}")
        if re.search(r"\b(nan|zoo|None|Integral\(|sqrt\(|\*\*)", t): out.append(f"raw code in text: {t[:90]}")
    return out


def job(a):
    mod, fid, seed = a; importlib.import_module(mod)
    def boom(*_): raise TimeoutError("over 20 s")
    signal.signal(signal.SIGALRM, boom); signal.alarm(20)
    try: return fid, seed, problems(fid, seed), core.make(fid, seed).stem
    except Exception as e: return fid, seed, [f"{type(e).__name__}: {e}"], ""
    finally: signal.alarm(0)


def main():
    p = argparse.ArgumentParser(); p.add_argument("module"); p.add_argument("--seeds", type=int, default=12)
    p.add_argument("--min-families", type=int, default=1); p.add_argument("--workers", type=int, default=4); p.add_argument("--start", type=int, default=0)
    a = p.parse_args(); importlib.import_module(a.module)
    fams = {k: f for k, f in core.FAMILIES.items() if f.build.__module__ == a.module}; bad = 0
    if len(fams) < a.min_families: print(f"FAIL only {len(fams)} families, need {a.min_families}"); bad += 1
    known = {s["id"] for s in json.loads(SKILLS.read_text())["skills"]} if SKILLS.exists() else None
    for f in fams.values():
        for s in f.skills:
            if known and s not in known: print(f"FAIL {f.id}: unknown skill {s}"); bad += 1
    seen = {}
    with cf.ProcessPoolExecutor(a.workers) as ex:
        for fid, seed, out, stem in ex.map(job, [(a.module, k, s) for k in fams for s in range(a.start, a.start + a.seeds)], chunksize=3):
            seen.setdefault(fid, set()).add(stem)
            for o in out[:3]: print(f"FAIL {fid} seed {seed}: {o}"); bad += 1
    for k, s in seen.items():
        if fams[k].level < 5 and len(s) < min(4, a.seeds): print(f"FAIL {k}: only {len(s)} distinct questions in {a.seeds} seeds"); bad += 1
    print(f"{a.module}: {len(fams)} families, {len(fams) * a.seeds} items, {bad} problems"); sys.exit(bool(bad))


if __name__ == "__main__":
    main()
