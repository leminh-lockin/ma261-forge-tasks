"""Optimization question families: flawed solutions, counting extrema, parameters.

Checks are independent of the worked solutions: dense sampling, a finite-difference
free Newton search for critical points, golden-section optimisation, or direct
testing of every conceptual option on sampled values.
"""
import math

import numpy as np
import sympy as sp

from gen.core import Q, family, tex

X, Y = sp.symbols("x y")
A = sp.symbols("a")


def _distinct(vals):
    nums = [float(sp.N(v)) for v in vals]
    return all(abs(nums[i] - nums[j]) > 1e-9
               for i in range(len(nums)) for j in range(i))


def _critical_points(expr):
    """All critical points found by Newton's method from a grid of starts.

    Returns a list of (point, Hessian eigenvalues, function value).  This is a
    purely numerical search, independent of any factorisation in a solution.
    """
    grad = sp.lambdify((X, Y), [sp.diff(expr, X), sp.diff(expr, Y)], "numpy")
    hess = sp.lambdify((X, Y), sp.hessian(expr, (X, Y)), "numpy")
    func = sp.lambdify((X, Y), expr, "numpy")
    found = []
    with np.errstate(all="ignore"):
        for sx in np.linspace(-2.4, 2.4, 7):
            for sy in np.linspace(-2.4, 2.4, 7):
                p = np.array([sx, sy], dtype=float)
                for _ in range(60):
                    g = np.asarray(grad(p[0], p[1]), dtype=float).reshape(2)
                    if np.linalg.norm(g) < 1e-13:
                        break
                    h = np.asarray(hess(p[0], p[1]), dtype=float).reshape(2, 2)
                    try:
                        step = np.linalg.solve(h, g)
                    except np.linalg.LinAlgError:
                        break
                    p = p - step
                    if not np.all(np.isfinite(p)) or np.linalg.norm(p) > 10:
                        break
                g = np.asarray(grad(p[0], p[1]), dtype=float).reshape(2)
                if np.linalg.norm(g) > 1e-9 or np.max(np.abs(p)) > 4:
                    continue
                if any(np.linalg.norm(p - q[0]) < 1e-6 for q in found):
                    continue
                h = np.asarray(hess(p[0], p[1]), dtype=float).reshape(2, 2)
                eig = np.linalg.eigvalsh((h + h.T) / 2)
                found.append((p, eig, float(func(p[0], p[1]))))
    return found


def _golden(func, lo, hi, maximize=False):
    """Golden-section extremum of a unimodal function on [lo, hi]."""
    sign = -1.0 if maximize else 1.0
    ratio = (math.sqrt(5) - 1) / 2
    c = hi - ratio * (hi - lo)
    d = lo + ratio * (hi - lo)
    for _ in range(200):
        if sign * func(c) < sign * func(d):
            hi, d = d, c
            c = hi - ratio * (hi - lo)
        else:
            lo, c = c, d
            d = lo + ratio * (hi - lo)
    return func((lo + hi) / 2)


def _circle_values(expr, centre, radius, n=721):
    func = sp.lambdify((X, Y), expr, "numpy")
    theta = np.linspace(0, 2 * np.pi, n)
    vals = func(centre[0] + radius * np.cos(theta),
                centre[1] + radius * np.sin(theta))
    return np.asarray(vals, dtype=float)


# --------------------------------------------------------------------------
# Diagnosing flawed solutions: the D = 0 case
# --------------------------------------------------------------------------

@family("muse_optimization.flawed_d_zero_minimum",
        ["second-derivative-test"], 4, "find-error", 150,
        "D = 0 does not force a saddle point")
def flawed_d_zero_minimum(rng):
    h, k = rng.randint(-2, 2), rng.randint(-2, 2)
    c = rng.randint(2, 5)
    expr = (X - h) ** 4 + c * (Y - k) ** 4
    options = [
        rf"$D=0$, so the test is inconclusive; since $f(x,y)\ge 0=f({h},{k})$ "
        rf"everywhere, $({h},{k})$ is a local (in fact absolute) minimum, not a saddle point.",
        r"$D=0$ always forces a saddle point, so the student is right.",
        rf"$D=0$ always forces a local maximum, so $({h},{k})$ is a local maximum.",
        rf"The second derivative test applies because $f_{{xx}}({h},{k})>0$, "
        r"and it gives a local minimum.",
        rf"$({h},{k})$ is not a critical point, so no classification is possible there.",
    ]

    def check():
        grad = [sp.diff(expr, X).subs({X: h, Y: k}),
                sp.diff(expr, Y).subs({X: h, Y: k})]
        fxx = sp.diff(expr, X, 2).subs({X: h, Y: k})
        fyy = sp.diff(expr, Y, 2).subs({X: h, Y: k})
        fxy = sp.diff(expr, X, Y).subs({X: h, Y: k})
        disc = fxx * fyy - fxy ** 2
        rel = np.concatenate([_circle_values(expr, (h, k), r) for r in (0.01, 0.1)])
        is_min = bool(np.min(rel) >= -1e-12 and np.max(rel) > 0)
        is_max = bool(np.max(rel) <= 1e-12 and np.min(rel) < 0)
        is_saddle = bool(np.min(rel) < -1e-12 and np.max(rel) > 1e-12)
        return [bool(disc == 0 and is_min and grad == [0, 0]),
                bool(disc == 0 and is_saddle),
                bool(disc == 0 and is_max),
                bool(fxx > 0),
                bool(grad != [0, 0])]

    return Q(
        stem=(rf"A student studies $f(x,y)={tex(expr)}$. The student finds the critical "
              rf"point $({h},{k})$, computes $D=f_{{xx}}f_{{yy}}-f_{{xy}}^2=0$ there, and "
              r"concludes: 'so it is a saddle point.' Which diagnosis of this work is correct?"),
        answer=options[0],
        distractors=[
            (options[1], "theorem", "This treats the inconclusive case D = 0 as if it proved a saddle point."),
            (options[2], "theorem", "This also invents a conclusion for D = 0, and gets the type of extremum wrong."),
            (options[3], "calculation", "In fact every second derivative vanishes at the point, so the test cannot be applied this way."),
            (options[4], "calculation", "Both first partial derivatives do vanish at the point, so it is critical."),
        ],
        solution=[
            rf"$f_x=4(x-{h})^3$ and $f_y={4 * c}(y-{k})^3$, so $({h},{k})$ is the only critical point.",
            r"All second derivatives vanish there, so $D=0$ and the second derivative test says nothing.",
            rf"But $f$ is a sum of nonnegative terms and $f({h},{k})=0$, so $f(x,y)\ge f({h},{k})$ everywhere.",
            options[0],
        ],
        idea="When D = 0 the second derivative test is inconclusive: the point can be a minimum, a maximum, or a saddle. Decide by looking at the sign of f near the point.",
        hints=["What exactly does the second derivative test conclude when D = 0?",
               rf"Compare $f(x,y)$ with $f({h},{k})$ for points near $({h},{k})$."],
        check=check)


@family("muse_optimization.monkey_saddle_d_zero",
        ["second-derivative-test"], 4, "find-error", 150,
        "D = 0 with a sign change along a line")
def monkey_saddle_d_zero(rng):
    m = rng.choice([-3, -2, -1, 1, 2, 3])
    swapped = rng.random() < 0.5
    if swapped:
        expr = m * (Y ** 3 - 3 * Y * X ** 2)
        axis = rf"along the line $x=0$, $f(0,y)={tex(m * Y ** 3)}$"
    else:
        expr = m * (X ** 3 - 3 * X * Y ** 2)
        axis = rf"along the line $y=0$, $f(x,0)={tex(m * X ** 3)}$"
    options = [
        rf"$D=0$ at the origin, so the test is inconclusive; but {axis} changes sign "
        r"in every neighbourhood of the origin, so the origin is neither a local "
        r"maximum nor a local minimum.",
        r"$D=0$ proves the origin is a local minimum, so the student is right.",
        r"$D=0$ proves the origin is a local maximum.",
        r"$D<0$ at the origin, so the second derivative test proves it is a saddle point.",
        r"The origin is not a critical point, so it cannot be classified.",
    ]

    def check():
        grad = [sp.diff(expr, X).subs({X: 0, Y: 0}),
                sp.diff(expr, Y).subs({X: 0, Y: 0})]
        fxx = sp.diff(expr, X, 2).subs({X: 0, Y: 0})
        fyy = sp.diff(expr, Y, 2).subs({X: 0, Y: 0})
        fxy = sp.diff(expr, X, Y).subs({X: 0, Y: 0})
        disc = fxx * fyy - fxy ** 2
        vals = np.concatenate([_circle_values(expr, (0, 0), r) for r in (0.01, 0.1)])
        both_signs = bool(np.min(vals) < 0 < np.max(vals))
        return [bool(disc == 0 and both_signs and grad == [0, 0]),
                bool(disc == 0 and np.min(vals) >= 0),
                bool(disc == 0 and np.max(vals) <= 0),
                bool(disc < 0),
                bool(grad != [0, 0])]

    return Q(
        stem=(rf"A student studies $f(x,y)={tex(expr)}$ near the origin. The student computes "
              r"$D=0$ at the origin and concludes: 'the graph is flat there, so the origin is "
              r"a local minimum.' Which diagnosis of this work is correct?"),
        answer=options[0],
        distractors=[
            (options[1], "theorem", "Flatness of the second derivatives does not prove a minimum; D = 0 is inconclusive."),
            (options[2], "theorem", "This also invents a conclusion for the inconclusive case D = 0."),
            (options[3], "calculation", "The conclusion 'saddle' is right but D is 0, not negative, so this reasoning is wrong."),
            (options[4], "calculation", "Both first partial derivatives vanish at the origin, so it is critical."),
        ],
        solution=[
            rf"$f_x={tex(sp.diff(expr, X))}$ and $f_y={tex(sp.diff(expr, Y))}$, so the origin is a critical point.",
            r"Every second derivative vanishes at the origin, so $D=0$ and the test is inconclusive.",
            rf"However, {axis}, which takes both positive and negative values arbitrarily close to the origin.",
            options[0],
        ],
        idea="D = 0 settles nothing by itself. Restricting f to a well-chosen line through the point often reveals a sign change, or the lack of one.",
        hints=["What does the second derivative test say when D = 0?",
               "Try restricting f to a coordinate axis through the origin."],
        check=check)


# --------------------------------------------------------------------------
# Counting and classifying extrema
# --------------------------------------------------------------------------

@family("muse_optimization.count_saddles_separable",
        ["second-derivative-test"], 3, "compute", 180,
        "Count the saddle points of a separable polynomial")
def count_saddles_separable(rng):
    form = rng.randrange(3)
    if form == 0:
        p, q = rng.randint(1, 2), rng.randint(1, 2)
        expr = X ** 3 - 3 * p ** 2 * X + Y ** 3 - 3 * q ** 2 * Y
        xs, ys = [-p, p], [-q, q]
        answer, total = 2, 4
        sign_step = (r"$D=f_{xx}f_{yy}-f_{xy}^2=36xy$, so $D<0$ exactly when $x$ and $y$ "
                     r"have opposite signs: two of the four combinations.")
    elif form == 1:
        p, q = rng.randint(1, 4), rng.randint(1, 4)
        expr = X ** 4 - 2 * p * X ** 2 + Y ** 4 - 2 * q * Y ** 2
        xs = [-sp.sqrt(p), 0, sp.sqrt(p)]
        ys = [-sp.sqrt(q), 0, sp.sqrt(q)]
        answer, total = 4, 9
        sign_step = (rf"$D=(12x^2-{4 * p})(12y^2-{4 * q})$. Each factor is negative at the "
                     r"zero coordinate and positive at the nonzero critical coordinates, so "
                     r"$D<0$ exactly when exactly one coordinate is $0$: $2+2=4$ points.")
    else:
        p, q = rng.randint(1, 2), rng.randint(1, 4)
        expr = X ** 3 - 3 * p ** 2 * X + Y ** 4 - 2 * q * Y ** 2
        xs = [-p, p]
        ys = [-sp.sqrt(q), 0, sp.sqrt(q)]
        answer, total = 3, 6
        sign_step = (rf"$D=(6x)(12y^2-{4 * q})$, so $D<0$ exactly at "
                     rf"$({p},0)$ and $(-{p},\pm{tex(sp.sqrt(q))})$: three points.")
    xs_text = ", ".join(f"${tex(v)}$" for v in xs)
    ys_text = ", ".join(f"${tex(v)}$" for v in ys)

    def check():
        # Independent numerical search: Newton from many starts, then classify
        # by the signs of the Hessian eigenvalues.
        return sum(1 for _, eig, _ in _critical_points(expr)
                   if eig[0] < -1e-6 and eig[1] > 1e-6)

    return Q(
        stem=(rf"Let $f(x,y)={tex(expr)}$ on the whole plane. A saddle point is a critical "
              r"point that is neither a local maximum nor a local minimum. "
              r"How many saddle points does $f$ have?"),
        answer=sp.Integer(answer),
        distractors=[
            (sp.Integer(answer - 1), "calculation", "This misses one of the sign combinations that gives D < 0."),
            (sp.Integer(answer + 1), "concept", "This counts one genuine local extremum as a saddle point."),
            (sp.Integer(total), "concept", "This counts every critical point as a saddle, ignoring the sign of D."),
            (sp.Integer(0), "theorem", "This assumes a polynomial of this shape cannot have saddle points."),
        ],
        solution=[
            rf"$f_x={tex(sp.diff(expr, X))}$ and $f_y={tex(sp.diff(expr, Y))}$; note $f_{{xy}}=0$.",
            rf"So $x$ is one of {xs_text} and $y$ is one of {ys_text}, giving {total} critical points.",
            sign_step,
            rf"$f$ has ${answer}$ saddle points.",
        ],
        idea="For a separable function the critical points are combinations of one-variable critical values, and D factorises, so its sign can be read off combination by combination.",
        hints=["The gradient equations separate: solve for x and y independently.",
               "Use the sign of D at each combination, not just the list of critical points."],
        check=check)


@family("muse_optimization.sum_local_minima_values",
        ["second-derivative-test"], 4, "compute", 210,
        "Sum of f over all local minima")
def sum_local_minima_values(rng):
    while True:
        a, b = rng.randint(1, 4), rng.randint(1, 4)
        c = rng.randint(-3, 4)
        one = c - a ** 2 - b ** 2
        saddle_sum = 4 * c - 2 * a ** 2 - 2 * b ** 2
        vals = [4 * one, one, 2 * one, saddle_sum, c]
        if _distinct(vals):
            break
    expr = X ** 4 + Y ** 4 - 2 * a * X ** 2 - 2 * b * Y ** 2 + c

    def check():
        # Independent numerical search for critical points; keep those whose
        # Hessian eigenvalues are both positive and add up the values.
        return sum(val for _, eig, val in _critical_points(expr)
                   if eig[0] > 1e-6 and eig[1] > 1e-6)

    return Q(
        stem=(rf"Let $f(x,y)={tex(expr)}$ on the whole plane. Find the sum of the values of "
              r"$f$ at all of its local minima, counting each local minimum point separately."),
        answer=sp.Integer(4 * one),
        distractors=[
            (sp.Integer(one), "misread", "This is the value at a single local minimum; there are four of them to add."),
            (sp.Integer(2 * one), "calculation", "This counts only two of the four sign combinations for the minimising point."),
            (sp.Integer(saddle_sum), "concept", "This adds the values at the four saddle points instead of at the local minima."),
            (sp.Integer(c), "concept", "This is the value at the origin, which is a local maximum, not a minimum."),
        ],
        solution=[
            rf"$f_x=4x(x^2-{a})$ and $f_y=4y(y^2-{b})$, so $x^2$ is $0$ or ${a}$ and $y^2$ is $0$ or ${b}$.",
            rf"$D=(12x^2-{4 * a})(12y^2-{4 * b})$, and $f_{{xx}}=12x^2-{4 * a}$; a local minimum needs "
            rf"$D>0$ and $f_{{xx}}>0$, which forces $x^2={a}$ and $y^2={b}$: four points.",
            rf"At each of them $f={a}^2+{b}^2-2\cdot{a}^2-2\cdot{b}^2+{c}={one}$.",
            rf"The sum over the four local minima is $4\cdot({one})={4 * one}$.",
        ],
        idea="Sign combinations multiply: x = ±√a and y = ±√b give four distinct minima with the same value. Classify first, then count, then add.",
        hints=["Factor each partial derivative before solving.",
               "How many points have x² = a and y² = b at the same time?"],
        check=check)


# --------------------------------------------------------------------------
# Parameter-dependent behaviour
# --------------------------------------------------------------------------

@family("muse_optimization.parameter_two_minima",
        ["second-derivative-test"], 4, "concept", 180,
        "For which parameter values are there two local minima?")
def parameter_two_minima(rng):
    b = rng.randint(1, 4)
    c = rng.randint(-2, 3)
    expr = X ** 4 - 2 * (A - c) * X ** 2 + b * Y ** 2
    options = [
        rf"$a>{c}$",
        rf"$a<{c}$",
        rf"$a\ge {c}$",
        rf"$a\le {c}$",
        r"every real $a$",
    ]
    predicates = [lambda v: v > c, lambda v: v < c, lambda v: v >= c,
                  lambda v: v <= c, lambda v: True]

    def check():
        # For sample parameter values on both sides of, and at, the threshold,
        # count local minima numerically and test each option against the count.
        verdicts = []
        for pred in predicates:
            ok = True
            for val in (c - 2, c - 1, c, c + 1, c + 2):
                f_val = expr.subs(A, val)
                func = sp.lambdify((X, Y), f_val, "numpy")
                minima = 0
                for point, _, f0 in _critical_points(f_val):
                    ring = _circle_values(f_val, point, 0.05)
                    if np.min(ring) >= f0 - 1e-9 and np.max(ring) > f0:
                        minima += 1
                if (minima == 2) != bool(pred(val)):
                    ok = False
            verdicts.append(ok)
        return verdicts

    shifted = f"a-{c}" if c >= 0 else f"a+{-c}"
    return Q(
        stem=(rf"For a real parameter $a$, let $f(x,y)=x^4-2({shifted})x^2+{b}y^2$ "
              r"on the whole plane. "
              r"The function $f$ has exactly two local minima exactly when:"),
        answer=options[0],
        distractors=[
            (options[1], "sign", "This reverses the inequality: a negative coefficient of x² is what creates two wells."),
            (options[2], "concept", "This includes the borderline case, where the two minima merge into one at the origin."),
            (options[3], "sign", "This has both the direction wrong and includes the borderline case."),
            (options[4], "concept", "This ignores that the number of minima changes as the parameter crosses a threshold."),
        ],
        solution=[
            rf"$f_x=4x(x^2-({shifted}))$ and $f_y={2 * b}y$, so $y=0$ at every critical point.",
            rf"If $a>{c}$ there are critical points with $x=0$ and $x=\pm{tex(sp.sqrt(A - c))}$; "
            r"the two nonzero ones are local minima and the origin is a saddle point.",
            rf"If $a={c}$ then $f=x^4+{b}y^2$, with one minimum at the origin; if $a<{c}$ the "
            r"only critical point is the origin, again a single minimum.",
            rf"Exactly two local minima occur exactly when $a>{c}$.",
        ],
        idea="A parameter in the quadratic term controls the number of wells: past the threshold the single minimum splits into two minima separated by a saddle.",
        hints=["Solve f_x = 0 and ask when the nonzero solutions are real.",
               "Check the borderline parameter value separately; the count can change there."],
        check=check)


@family("muse_optimization.parameter_hessian_saddle",
        ["second-derivative-test"], 5, "concept", 180,
        "Parameter values making the origin a saddle point")
def parameter_hessian_saddle(rng):
    b = rng.randint(1, 3)
    expr = b * X ** 2 + 2 * A * X * Y + b * Y ** 2
    options = [
        rf"$a>{b}$ or $a<-{b}$",
        rf"$a>{b}$",
        rf"$-{b}<a<{b}$",
        rf"$a\ge {b}$ or $a\le -{b}$",
        rf"$a\ne {b}$ and $a\ne -{b}$",
    ]
    predicates = [lambda v: v > b or v < -b, lambda v: v > b,
                  lambda v: -b < v < b, lambda v: v >= b or v <= -b,
                  lambda v: v != b and v != -b]

    def check():
        # Sample f on a small circle for parameter values in every regime and
        # detect a saddle point by a genuine sign change; test each option.
        verdicts = []
        samples = [-b - 2, -b - 1, -b, -b / 2, 0, b / 2, b, b + 1, b + 2]
        saddle = []
        for val in samples:
            vals = _circle_values(expr.subs(A, val), (0, 0), 0.1)
            saddle.append(bool(np.min(vals) < -1e-9 and np.max(vals) > 1e-9))
        for pred in predicates:
            verdicts.append(all(bool(pred(v)) == s for v, s in zip(samples, saddle)))
        return verdicts

    return Q(
        stem=(rf"For a real parameter $a$, let $f(x,y)={tex(expr)}$ on the whole plane. "
              r"The origin is a critical point for every $a$. It is a saddle point exactly when:"),
        answer=options[0],
        distractors=[
            (options[1], "sign", "This forgets the negative parameter values, which behave the same way by symmetry."),
            (options[2], "sign", "This is the regime where D > 0 and the origin is a local minimum, not a saddle."),
            (options[3], "concept", "This includes the borderline values, where f is a perfect square and the origin is a minimum."),
            (options[4], "concept", "This only excludes the borderline values and wrongly includes the minimum regime."),
        ],
        solution=[
            rf"$f_{{xx}}={2 * b}$, $f_{{yy}}={2 * b}$ and $f_{{xy}}=2a$, so "
            rf"$D={4 * b * b}-4a^2=4({b * b}-a^2)$ at the origin.",
            rf"$D<0$ exactly when $a^2>{b * b}$, and then the origin is a saddle point.",
            rf"If $a=\pm{b}$ then $f={b}(x\pm y)^2\ge 0$, so the origin is a minimum, not a "
            rf"saddle; if $-{b}<a<{b}$ then $D>0$ and $f_{{xx}}>0$, again a minimum.",
            rf"The origin is a saddle point exactly when $a>{b}$ or $a<-{b}$.",
        ],
        idea="For a quadratic form the sign of D is the whole story, but the borderline D = 0 values must be checked directly: here they give a perfect square, hence a minimum.",
        hints=["Compute D as a function of the parameter first.",
               "Treat the values where D = 0 as a separate case, not as saddles."],
        check=check)


# --------------------------------------------------------------------------
# Absolute extrema: boundary, corners, and compactness
# --------------------------------------------------------------------------

@family("muse_optimization.boundary_missed_disk",
        ["absolute-extrema", "second-derivative-test"], 4, "find-error", 180,
        "Absolute maximum missed on the boundary of a disk")
def boundary_missed_disk(rng):
    while True:
        a, r = rng.randint(2, 6), rng.randint(2, 4)
        vals = [a * r ** 2, r ** 2, 0, (a + 1) * r ** 2, a * r]
        if _distinct(vals):
            break
    expr = X ** 2 + a * Y ** 2

    def check():
        # Independent dense sampling of the whole closed disk in polar form.
        theta = np.linspace(0, 2 * np.pi, 721)
        radii = np.linspace(0, r, 41)
        rr, tt = np.meshgrid(radii, theta)
        vals_grid = (rr * np.cos(tt)) ** 2 + a * (rr * np.sin(tt)) ** 2
        return float(np.max(vals_grid))

    return Q(
        stem=(rf"A student wants the absolute maximum of $f(x,y)={tex(expr)}$ on the closed "
              rf"disk $x^2+y^2\le {r ** 2}$. The student checks the interior critical point "
              rf"$(0,0)$, where $f=0$, and the boundary points $(\pm{r},0)$, where "
              rf"$f={r ** 2}$, and concludes the absolute maximum is ${r ** 2}$. "
              r"What is the correct absolute maximum value?"),
        answer=sp.Integer(a * r ** 2),
        distractors=[
            (sp.Integer(r ** 2), "region", "This is the student's value: only two boundary points were checked, not the whole boundary circle."),
            (sp.Integer(0), "concept", "This is the interior critical value, which is the absolute minimum, not the maximum."),
            (sp.Integer((a + 1) * r ** 2), "calculation", "This adds the largest possible x² and y² contributions, but they cannot both be maximal at one point of the disk."),
            (sp.Integer(a * r), "calculation", "This evaluates at the top of the disk but forgets to square the radius."),
        ],
        solution=[
            r"The disk is closed and bounded, so absolute extrema exist; check the interior and the whole boundary.",
            rf"Inside, $f_x=2x$ and $f_y={2 * a}y$ vanish only at $(0,0)$, where $f=0$.",
            rf"On the boundary write $x={r}\cos t$, $y={r}\sin t$: then "
            rf"$f={r ** 2}(\cos^2 t+{a}\sin^2 t)={r ** 2}(1+{a - 1}\sin^2 t)$, largest when $\sin^2 t=1$.",
            rf"The absolute maximum value is ${a * r ** 2}$, attained at $(0,\pm{r})$.",
        ],
        idea="On a closed region the boundary is a whole curve, not a few convenient points. Parametrise it and maximise the resulting one-variable function.",
        hints=["Which points of the boundary did the student fail to check?",
               "Parametrise the boundary circle and maximise over the angle."],
        check=check)


@family("muse_optimization.rectangle_edge_minimum",
        ["absolute-extrema"], 3, "compute", 150,
        "Minimum over a rectangle attained on an edge")
def rectangle_edge_minimum(rng):
    while True:
        w, h = rng.randint(3, 5), rng.randint(3, 6)
        d = rng.randint(1, 3)
        below = rng.random() < 0.5
        if below:
            cx, cy = rng.randint(1, w - 1), -d
            nearest = (cx, 0)
            corners = [(0, 0), (w, 0)]
            opposite = (cx, h)
        else:
            cx, cy = w + d, rng.randint(1, h - 1)
            nearest = (w, cy)
            corners = [(w, 0), (w, h)]
            opposite = (0, cy)
        expr = (X - cx) ** 2 + (Y - cy) ** 2

        def value(point):
            return (point[0] - cx) ** 2 + (point[1] - cy) ** 2

        corner_vals = sorted(value(p) for p in corners)
        vals = [d ** 2, 0, corner_vals[0], value(opposite), corner_vals[1]]
        if _distinct(vals):
            break

    def check():
        # Independent grid search over the rectangle, with the grid refined to
        # include the coordinates of every candidate edge point.
        xs = np.unique(np.append(np.linspace(0, w, 81), [nearest[0], cx if 0 <= cx <= w else nearest[0]]))
        ys = np.unique(np.append(np.linspace(0, h, 81), [nearest[1], cy if 0 <= cy <= h else nearest[1]]))
        xx, yy = np.meshgrid(xs, ys)
        return float(np.min((xx - cx) ** 2 + (yy - cy) ** 2))

    return Q(
        stem=(rf"Find the absolute minimum value of $f(x,y)={tex(expr)}$ on the rectangle "
              rf"$0\le x\le {w}$, $0\le y\le {h}$."),
        answer=sp.Integer(d ** 2),
        distractors=[
            (sp.Integer(0), "region", "This is the unconstrained minimum value, but that point lies outside the rectangle."),
            (sp.Integer(corner_vals[0]), "region", "This is the value at the nearest corner; the closest point of the rectangle is on an edge, not at a corner."),
            (sp.Integer(value(opposite)), "orientation", "This uses the edge farthest from the centre point instead of the nearest edge."),
            (sp.Integer(corner_vals[1]), "region", "This is the value at the farther corner of the nearest edge."),
        ],
        solution=[
            rf"$f$ is the squared distance from $(x,y)$ to $({cx},{cy})$, and that point lies "
            r"outside the rectangle, so the unconstrained minimum $0$ is not available.",
            rf"The point of the rectangle closest to $({cx},{cy})$ is $({nearest[0]},{nearest[1]})$ "
            r"on the nearest edge: move each coordinate as close as the rectangle allows.",
            rf"Its distance to $({cx},{cy})$ is ${d}$, so the absolute minimum value is ${d ** 2}$.",
        ],
        idea="For a squared distance over a rectangle, clamp each coordinate of the centre to the allowed interval. The minimiser is often on an edge, not at a corner or inside.",
        hints=["Where is the unconstrained minimiser, and is it in the rectangle?",
               "Think of f as a squared distance and find the closest point of the rectangle."],
        check=check)


@family("muse_optimization.open_disk_no_maximum",
        ["absolute-extrema"], 5, "invalid-use", 150,
        "Extreme value theorem misused on an open disk")
def open_disk_no_maximum(rng):
    c, r = rng.randint(2, 4), rng.randint(2, 4)
    sup = c * r ** 2
    options = [
        rf"There is no absolute maximum: $f(x,y)<{sup}$ throughout the domain, but values "
        rf"arbitrarily close to ${sup}$ occur. The absolute minimum is $0$, at the origin.",
        rf"The student is right: the absolute maximum is ${sup}$, attained at $({r},0)$.",
        r"There is no absolute minimum either, because the domain is not closed.",
        r"The absolute maximum is $0$, attained at the origin.",
        r"Boundedness alone is enough for the extreme value theorem, so the maximum is "
        r"attained at some interior point.",
    ]

    def check():
        # Sample inside the open disk, approach the boundary, and test the
        # domain membership of the boundary point the student used.
        theta = np.linspace(0, 2 * np.pi, 361)
        radii = r * np.linspace(0, 0.999, 50)
        rr, tt = np.meshgrid(radii, theta)
        vals = c * rr ** 2
        approaching = [c * (r * (1 - 10 ** -k)) ** 2 for k in (1, 2, 3, 4)]
        boundary_in_domain = bool(r ** 2 < r ** 2)
        origin_in_domain = bool(0 < r ** 2)
        return [
            bool(np.max(vals) < sup and abs(approaching[-1] - sup) < 0.01 * sup
                 and origin_in_domain and np.min(vals) >= 0),
            bool(boundary_in_domain and c * r ** 2 == sup),
            bool(not (origin_in_domain and np.min(vals) >= 0)),
            bool(np.max(vals) <= 0),
            bool(boundary_in_domain),
        ]

    return Q(
        stem=(rf"A student considers $f(x,y)={c}(x^2+y^2)$ on the open disk "
              rf"$x^2+y^2<{r ** 2}$ and argues: 'By the extreme value theorem the absolute "
              rf"maximum is attained on the boundary, so it is ${sup}$.' "
              r"Which statement is correct?"),
        answer=options[0],
        distractors=[
            (options[1], "theorem", "The boundary circle is not part of the open disk, so those points are not available."),
            (options[2], "theorem", "Failure of the theorem's hypotheses does not destroy extrema that are attained inside, like the minimum at the origin."),
            (options[3], "concept", "This confuses the minimum at the origin with a maximum."),
            (options[4], "theorem", "The extreme value theorem needs the domain to be closed as well as bounded."),
        ],
        solution=[
            r"The extreme value theorem requires a closed and bounded domain; this disk is bounded but not closed.",
            rf"Inside the domain $x^2+y^2<{r ** 2}$, so $f(x,y)<{sup}$ everywhere, and the value "
            rf"${sup}$ is never attained.",
            rf"Points $(x,0)$ with $x$ approaching ${r}$ from below give values approaching "
            rf"${sup}$, so there is no absolute maximum; but $f\ge 0$ with $f(0,0)=0$.",
            options[0],
        ],
        idea="Bounded is not enough for the extreme value theorem: without closedness, a supremum on the missing boundary need not be attained.",
        hints=["Check both hypotheses of the extreme value theorem for this domain.",
               "Can f actually equal the student's value at a point of the domain?"],
        check=check)


# --------------------------------------------------------------------------
# Lagrange multipliers: flawed algebra, allocation, and the multiplier itself
# --------------------------------------------------------------------------

@family("muse_optimization.lagrange_divide_by_x",
        ["lagrange"], 4, "find-error", 210,
        "Dividing a Lagrange equation by x loses a case")
def lagrange_divide_by_x(rng):
    a, r = rng.randint(2, 5), rng.randint(2, 4)
    options = [
        rf"Dividing by $x$ discards the case $x=0$, which gives the points $(0,\pm{r})$ "
        rf"with $f={r ** 2}$. So the absolute minimum is ${r ** 2}$, while the maximum "
        rf"${a * r ** 2}$ at $(\pm{r},0)$ is still correct.",
        rf"The student is right: the absolute maximum and minimum are both ${a * r ** 2}$.",
        rf"The discarded case $x=0$ gives a larger maximum than ${a * r ** 2}$ at $(0,\pm{r})$.",
        rf"The error is that $(\pm{r},0)$ do not satisfy the constraint $x^2+y^2={r ** 2}$.",
        r"The only error is the sign of the multiplier; the extrema still occur only "
        rf"at $(\pm{r},0)$.",
    ]

    def check():
        # Independent dense sampling of f around the constraint circle.
        theta = np.linspace(0, 2 * np.pi, 7201)
        xs, ys = r * np.cos(theta), r * np.sin(theta)
        vals = a * xs ** 2 + ys ** 2
        i_min, i_max = int(np.argmin(vals)), int(np.argmax(vals))
        return [
            bool(abs(vals[i_min] - r ** 2) < 1e-6 and abs(xs[i_min]) < 1e-3
                 and abs(vals[i_max] - a * r ** 2) < 1e-6 and abs(ys[i_max]) < 1e-3),
            bool(abs(vals[i_min] - a * r ** 2) < 1e-6),
            bool(a * 0 + r ** 2 > a * r ** 2),
            bool(abs(r ** 2 - r ** 2) > 1e-9),
            bool(abs(xs[i_min]) > r - 1e-3),
        ]

    return Q(
        stem=(rf"A student extremises $f(x,y)={a}x^2+y^2$ subject to $x^2+y^2={r ** 2}$. "
              rf"The Lagrange equations are ${a}x=\lambda x$ and $y=\lambda y$. The student "
              rf"divides the first equation by $x$ to get $\lambda={a}$, then $y=0$, and "
              rf"concludes the only extreme points are $(\pm{r},0)$. Which diagnosis is correct?"),
        answer=options[0],
        distractors=[
            (options[1], "algebra", "This accepts the division step and misses the entire x = 0 case."),
            (options[2], "calculation", "The discarded points give the smaller value, since the coefficient of x² is the larger one."),
            (options[3], "misread", "Those points do lie on the constraint circle; the error is elsewhere."),
            (options[4], "sign", "The multiplier sign is not the issue; a whole case of solutions was discarded."),
        ],
        solution=[
            rf"Factor instead of dividing: $x({a}-\lambda)=0$ and $y(1-\lambda)=0$.",
            rf"If $x=0$ then $y=\pm{r}$ from the constraint, giving $f={r ** 2}$; "
            rf"if $y=0$ then $x=\pm{r}$, giving $f={a * r ** 2}$. Both coordinates cannot be "
            rf"nonzero, since that would force $\lambda={a}$ and $\lambda=1$ at once.",
            rf"Comparing values, the absolute minimum is ${r ** 2}$ and the absolute maximum is ${a * r ** 2}$.",
            options[0],
        ],
        idea="Never divide a Lagrange equation by a variable that might be zero. Factor it and treat each factor as a separate case.",
        hints=["What assumption is hidden in the step 'divide by x'?",
               "Factor both Lagrange equations and split into cases."],
        check=check)


@family("muse_optimization.lagrange_linear_circle",
        ["lagrange", "absolute-extrema"], 3, "compute", 150,
        "Maximum of a linear function on a circle")
def lagrange_linear_circle(rng):
    while True:
        a, b = rng.choice([(3, 4), (4, 3), (6, 8), (8, 6), (5, 12), (12, 5)])
        r = rng.randint(2, 3)
        norm = sp.sqrt(a ** 2 + b ** 2)
        vals = [r * norm, r * (a + b), norm, r * max(a, b), r ** 2 * norm]
        if _distinct(vals):
            break

    def check():
        # Independent dense sampling of the linear function around the circle.
        theta = np.linspace(0, 2 * np.pi, 72001)
        return float(np.max(a * r * np.cos(theta) + b * r * np.sin(theta)))

    return Q(
        stem=(rf"Find the absolute maximum value of $f(x,y)={a}x+{b}y$ subject to "
              rf"$x^2+y^2={r ** 2}$."),
        answer=r * sp.sqrt(a ** 2 + b ** 2),
        distractors=[
            (sp.Integer(r * (a + b)), "concept", "This maximises each term separately, but x and y cannot both equal the radius on the circle."),
            (sp.sqrt(a ** 2 + b ** 2), "calculation", "This is the maximum on the unit circle; the radius factor was dropped."),
            (sp.Integer(r * max(a, b)), "region", "This only checks the points where the circle meets the axes."),
            (r ** 2 * sp.sqrt(a ** 2 + b ** 2), "calculation", "This scales by the square of the radius, as if f were quadratic rather than linear."),
        ],
        solution=[
            rf"Lagrange: ${a}=2\lambda x$ and ${b}=2\lambda y$, so $(x,y)$ is parallel to $({a},{b})$.",
            rf"On the circle of radius ${r}$ the maximising point is "
            rf"$\left({tex(sp.Rational(r * a, 1) / sp.sqrt(a ** 2 + b ** 2))}, "
            rf"{tex(sp.Rational(r * b, 1) / sp.sqrt(a ** 2 + b ** 2))}\right)$.",
            rf"Substituting gives the absolute maximum value ${tex(r * sp.sqrt(a ** 2 + b ** 2))}$.",
        ],
        idea="A linear function on a circle is maximised where the point points in the same direction as the coefficient vector; the value is radius times the length of that vector.",
        hints=["The Lagrange equations say (x, y) is parallel to which vector?",
               "Use the constraint to find the length of (x, y), then its direction."],
        check=check)


@family("muse_optimization.lagrange_product_allocation",
        ["lagrange", "absolute-extrema"], 4, "compute", 210,
        "Splitting a total to maximise a product of powers")
def lagrange_product_allocation(rng):
    while True:
        p, q = rng.choice([(2, 1), (1, 2), (3, 1), (1, 3)])
        k = rng.randint(1, 2)
        s = (p + q) * k
        answer = (p * k) ** p * (q * k) ** q
        equal = sp.Rational(s, 2) ** (p + q)
        swapped = (q * k) ** p * (p * k) ** q
        vals = [answer, equal, swapped, 0, s]
        if _distinct(vals):
            break

    def check():
        # Independent golden-section maximisation over the one remaining
        # variable, with the constraint used to eliminate y.
        return _golden(lambda xv: xv ** p * (s - xv) ** q, 0.0, float(s),
                       maximize=True)

    x_pow = "x" if p == 1 else rf"x^{p}"
    y_pow = "y" if q == 1 else rf"y^{q}"
    return Q(
        stem=(rf"Find the absolute maximum value of $f(x,y)={x_pow}{y_pow}$ subject to "
              rf"$x+y={s}$ with $x\ge 0$ and $y\ge 0$."),
        answer=sp.Integer(answer),
        distractors=[
            (equal, "concept", "This splits the total equally, ignoring that the exponents weight the two variables differently."),
            (sp.Integer(swapped), "orientation", "This gives the larger share to the variable with the smaller exponent."),
            (sp.Integer(0), "region", "This is the value at the endpoints of the constraint segment, which are minima here."),
            (sp.Integer(s), "formula", "This is just the constraint total: the optimal coordinates were added instead of being raised to their powers and multiplied."),
        ],
        solution=[
            rf"At an interior point of the segment, Lagrange gives "
            rf"${p}x^{p - 1}y^{q}=\lambda$ and ${q}x^{p}y^{q - 1}=\lambda$ (with the obvious "
            r"reading when an exponent is $1$).",
            rf"Dividing the equations gives ${p}y={q}x$; together with $x+y={s}$ this yields "
            rf"$x={p * k}$ and $y={q * k}$.",
            r"At the endpoints $f=0$, while $f$ is positive inside, so the interior point gives the maximum.",
            rf"The absolute maximum value is ${p * k}^{p}\cdot{q * k}^{q}={answer}$.",
        ],
        idea="With a fixed total, the optimal split is proportional to the exponents: the variable with the larger power gets the larger share.",
        hints=["Divide one Lagrange equation by the other to eliminate the multiplier.",
               "Do not forget to compare with the endpoints of the segment."],
        check=check)


@family("muse_optimization.lagrange_lambda_reciprocal",
        ["lagrange"], 3, "find-error", 150,
        "The multiplier is not the reciprocal the student found")
def lagrange_lambda_reciprocal(rng):
    while True:
        m, s = rng.randint(1, 3), rng.randint(3, 7)
        vals = [m * s, sp.Rational(1, m * s), -m * s,
                sp.Rational(m * s, 2), sp.Rational(m * s ** 2, 2)]
        if _distinct(vals):
            break

    def check():
        # Independent check by sensitivity: the optimal value as a function of
        # the constraint total t is found by golden-section search for t near
        # s, and lambda is its rate of change.
        def optimal(t):
            return _golden(lambda xv: m * (xv ** 2 + (t - xv) ** 2),
                           -abs(t) - 1.0, abs(t) + 1.0)
        h = 1e-3
        return (optimal(s + h) - optimal(s - h)) / (2 * h)

    coeff = "" if m == 1 else str(m)
    return Q(
        stem=(rf"Minimise $f(x,y)={coeff}(x^2+y^2)$ subject to $g(x,y)=x+y={s}$, using the "
              r"convention $\nabla f=\lambda\nabla g$. A student instead solves "
              rf"$\nabla g=\lambda\nabla f$ and reports $\lambda={tex(sp.Rational(1, m * s))}$. "
              r"What is the correct value of $\lambda$ at the minimiser?"),
        answer=sp.Integer(m * s),
        distractors=[
            (sp.Rational(1, m * s), "formula", "This is the student's reciprocal, from writing the Lagrange equation the wrong way round."),
            (sp.Integer(-m * s), "sign", "This flips the sign, as if the convention were the negative of the one stated."),
            (sp.Rational(m * s, 2), "calculation", "This stops at a coordinate of the minimiser instead of completing the Lagrange equation."),
            (sp.Rational(m * s ** 2, 2), "concept", "This is the minimum value of f, not the multiplier."),
        ],
        solution=[
            rf"$\nabla f=({2 * m}x,{2 * m}y)$ and $\nabla g=(1,1)$, so $\nabla f=\lambda\nabla g$ "
            rf"gives ${2 * m}x=\lambda$ and ${2 * m}y=\lambda$, hence $x=y$.",
            rf"The constraint gives $x=y={tex(sp.Rational(s, 2))}$, and then "
            rf"$\lambda={2 * m}\cdot{tex(sp.Rational(s, 2))}={m * s}$.",
            rf"The correct multiplier is $\lambda={m * s}$; the student's value is its reciprocal.",
        ],
        idea=r"The multiplier depends on which gradient is written as a multiple of which. With the convention $\nabla f=\lambda\nabla g$, $\lambda$ also measures how fast the optimal value changes when the constraint total changes.",
        hints=["Write out both gradients and compare components.",
               "First find the minimiser, then read the multiplier off one component."],
        check=check)
