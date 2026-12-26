"""Integral families: region reconstruction, equivalent setups, Jacobian and bound errors."""
import math

import mpmath as mp
import numpy as np
import sympy as sp

from gen.core import Q, family, tex

x, y, z = sp.symbols("x y z")
r, theta, phi, rho = sp.symbols("r theta phi rho")

_GL = {}


def _nodes(n):
    if n not in _GL:
        _GL[n] = np.polynomial.legendre.leggauss(n)
    return _GL[n]


def _iter2(f, a, b, lo, hi, n=36):
    """Gauss-Legendre value of int_a^b int_{lo(u)}^{hi(u)} f(u, v) dv du."""
    t, w = _nodes(n)
    u = (a + b) / 2 + (b - a) / 2 * t
    lo_v = np.broadcast_to(np.asarray(lo(u), dtype=float), u.shape)
    hi_v = np.broadcast_to(np.asarray(hi(u), dtype=float), u.shape)
    v = (lo_v[:, None] + hi_v[:, None]) / 2 + (hi_v - lo_v)[:, None] / 2 * t[None, :]
    vals = np.broadcast_to(np.asarray(f(u[:, None], v), dtype=float), v.shape)
    return float(np.sum(((b - a) / 2 * w)[:, None]
                        * ((hi_v - lo_v)[:, None] / 2 * w[None, :]) * vals))


def _iter3(f, a, b, lo2, hi2, lo3, hi3, n=18):
    """Gauss-Legendre value of a triple iterated integral in the order given."""
    t, w = _nodes(n)
    u = (a + b) / 2 + (b - a) / 2 * t
    lo_v = np.broadcast_to(np.asarray(lo2(u), dtype=float), u.shape)
    hi_v = np.broadcast_to(np.asarray(hi2(u), dtype=float), u.shape)
    v = (lo_v[:, None] + hi_v[:, None]) / 2 + (hi_v - lo_v)[:, None] / 2 * t[None, :]
    uu = np.broadcast_to(u[:, None], v.shape)
    lo_w = np.broadcast_to(np.asarray(lo3(uu, v), dtype=float), v.shape)
    hi_w = np.broadcast_to(np.asarray(hi3(uu, v), dtype=float), v.shape)
    ww = (lo_w[:, :, None] + hi_w[:, :, None]) / 2 + (hi_w - lo_w)[:, :, None] / 2 * t[None, None, :]
    vals = np.broadcast_to(
        np.asarray(f(uu[:, :, None], v[:, :, None], ww), dtype=float), ww.shape)
    weights = (((b - a) / 2 * w)[:, None, None]
               * ((hi_v - lo_v)[:, None] / 2 * w[None, :])[:, :, None]
               * ((hi_w - lo_w) / 2)[:, :, None] * w[None, None, :])
    return float(np.sum(weights * vals))


def _close(a, b, tol=1e-6):
    return abs(a - b) <= tol * max(1.0, abs(a), abs(b))


def _distinct(vals, rel=1e-4):
    return all(abs(vals[i] - vals[j]) > rel * max(1.0, abs(vals[i]), abs(vals[j]))
               for i in range(len(vals)) for j in range(i))


def _only_first(vals, target):
    return _close(vals[0], target) and all(not _close(v, target, 1e-4) for v in vals[1:]) \
        and _distinct(vals, 1e-3)


def _int(lo, hi):
    return rf"\int_{{{tex(lo)}}}^{{{tex(hi)}}}"


@family("muse_integrals.reverse_under_parabola", ["order-reversal"], 3, "equivalent", 150,
        "Reverse the order under a parabola")
def reverse_under_parabola(rng):
    f = lambda u, v: np.exp(0.4 * u - 0.2 * v) + u * v
    while True:
        a = rng.randint(1, 3)
        k = rng.choice([1, 2, 3])
        specs = [
            (0.0, k * a * a, lambda v: np.sqrt(v / k), lambda v: a + 0 * v),
            (0.0, k * a * a, lambda v: 0 * v, lambda v: np.sqrt(v / k)),
            (0.0, float(a), lambda v: np.sqrt(v / k), lambda v: a + 0 * v),
            (0.0, k * a * a, lambda v: 0 * v, lambda v: a + 0 * v),
            (0.0, k * a * a, lambda v: v / (k * a), lambda v: a + 0 * v),
        ]
        target = _iter2(f, 0.0, float(a), lambda u: 0 * u, lambda u: k * u ** 2)
        vals = [_iter2(lambda yy, xx: f(xx, yy), lo, hi, inner_lo, inner_hi)
                for lo, hi, inner_lo, inner_hi in specs]
        if _only_first(vals, target):
            break

    def check():
        vals = [_iter2(lambda yy, xx: f(xx, yy), lo, hi, inner_lo, inner_hi)
                for lo, hi, inner_lo, inner_hi in specs]
        return [_close(v, target, 1e-5) for v in vals]

    top = k * a * a
    options = [
        rf"${_int(0, top)} {_int(sp.sqrt(y / k), a)} f(x,y)\,dx\,dy$",
        rf"${_int(0, top)} {_int(0, sp.sqrt(y / k))} f(x,y)\,dx\,dy$",
        rf"${_int(0, a)} {_int(sp.sqrt(y / k), a)} f(x,y)\,dx\,dy$",
        rf"${_int(0, top)} {_int(0, a)} f(x,y)\,dx\,dy$",
        rf"${_int(0, top)} {_int(y / (k * a), a)} f(x,y)\,dx\,dy$",
    ]
    return Q(
        stem=rf"For a continuous function $f$, which integral equals "
             rf"${_int(0, a)} {_int(0, tex(k * x ** 2))} f(x,y)\,dy\,dx$?",
        answer=options[0],
        distractors=[(options[1], "region", "This is the part of the rectangle to the left of the parabola, not under it."),
                     (options[2], "region", "The largest value of the inner bound is used for the wrong outer limit."),
                     (options[3], "region", "This fills the whole rectangle and ignores the parabolic side of the region."),
                     (options[4], "algebra", "The parabola is inverted as if it were the straight line through its endpoint.")],
        solution=[rf"The region is $0\le x\le {a}$ and $0\le y\le {tex(k * x ** 2)}$, below the parabola.",
                  rf"For a fixed $y$ between $0$ and ${top}$, the inequality $y\le {tex(k * x ** 2)}$ gives $x\ge {tex(sp.sqrt(y / k))}$, with $x\le {a}$.",
                  rf"Hence the reversed integral is {options[0]}."],
        idea="Reversing the order means describing the same region with horizontal slices. "
             "Each bound must be re-derived from the region, not merely swapped.",
        hints=["Sketch the region and mark which side of the parabola is included.",
               "Fix a height and ask which values of the other variable lie in the region."],
        check=check)


@family("muse_integrals.reverse_exp_square", ["order-reversal"], 3, "order-change", 150,
        "Reverse the order to unlock an exponential")
def reverse_exp_square(rng):
    while True:
        a = rng.randint(1, 2)
        k = rng.randint(1, 3)
        c = rng.choice([1, 2])
        answer = k * (sp.exp(c * a ** 2) - 1) / (2 * c)
        wrong = [k * (sp.exp(c * a ** 2) - 1),
                 k * sp.exp(c * a ** 2) / (2 * c),
                 k * (sp.exp(c * a) - 1) / (2 * c),
                 a * k * (sp.exp(c * a ** 2) - 1) / (2 * c)]
        if _distinct([float(v) for v in [answer, *wrong]]):
            break
    check = _iter2(lambda u, v: k * np.exp(c * v ** 2), 0.0, float(a),
                   lambda u: u, lambda u: a + 0 * u, n=44)
    opening = rng.choice(["Evaluate", "Compute the exact value of",
                          "Find the exact value of the double integral"])
    return Q(
        stem=rf"{opening} ${_int(0, a)} {_int(x, a)} {tex(k * sp.exp(c * y ** 2))}\,dy\,dx$.",
        answer=answer,
        distractors=[(wrong[0], "calculation", "The factor coming from the derivative of the exponent is dropped."),
                     (wrong[1], "calculation", "The lower limit of the final one-variable integral is never subtracted."),
                     (wrong[2], "algebra", "The exponent is evaluated as if the square on the upper limit were absent."),
                     (wrong[3], "region", "Every horizontal slice is given the full width instead of its actual width.")],
        solution=[rf"The region is the triangle $0\le x\le {a}$, $x\le y\le {a}$; with $y$ fixed, $x$ runs from $0$ to $y$.",
                  rf"Reversing gives ${_int(0, a)} y\cdot {tex(k * sp.exp(c * y ** 2))}\,dy$, where $y$ is the width of the slice.",
                  rf"Substituting for the exponent gives ${tex(answer)}$."],
        idea="An integrand with no elementary antiderivative in one order may become easy after reversal. "
             "The slice width supplies exactly the missing derivative factor.",
        hints=["The inner integral as written is the obstacle; describe the triangular region instead.",
               "After reversing, look at what multiplies the exponential."],
        check=check)


@family("muse_integrals.polar_jacobian_error", ["polar-integrals"], 3, "find-error", 120,
        "Spot the missing polar Jacobian")
def polar_jacobian_error(rng):
    while True:
        big_r = rng.randint(1, 3)
        m = rng.choice([1, 2])
        alpha_sym, alpha = rng.choice([(sp.pi / 3, math.pi / 3), (sp.pi / 2, math.pi / 2),
                                       (sp.pi, math.pi)])
        specs = [(alpha, float(big_r), 2 * m + 1),
                 (alpha, float(big_r), 2 * m),
                 (alpha, float(big_r), 2 * m + 2),
                 (2 * alpha, float(big_r), 2 * m + 1),
                 (alpha, float(big_r ** 2), 2 * m + 1)]
        target = _iter2(lambda th, rr: (rr ** 2) ** m * rr, 0.0, alpha,
                        lambda th: 0 * th, lambda th: big_r + 0 * th)
        vals = [_iter2(lambda th, rr, e=e: rr ** e, 0.0, th_hi,
                       lambda th: 0 * th, lambda th, r_hi=r_hi: r_hi + 0 * th)
                for th_hi, r_hi, e in specs]
        if _only_first(vals, target):
            break

    def check():
        vals = [_iter2(lambda th, rr, e=e: rr ** e, 0.0, th_hi,
                       lambda th: 0 * th, lambda th, r_hi=r_hi: r_hi + 0 * th)
                for th_hi, r_hi, e in specs]
        return [_close(v, target, 1e-5) for v in vals]

    def option(theta_hi, r_hi, e):
        return rf"${_int(0, theta_hi)} {_int(0, r_hi)} {tex(r ** e)}\,dr\,d\theta$"

    options = [option(alpha_sym, big_r, 2 * m + 1),
               option(alpha_sym, big_r, 2 * m),
               option(alpha_sym, big_r, 2 * m + 2),
               option(2 * alpha_sym, big_r, 2 * m + 1),
               option(alpha_sym, big_r ** 2, 2 * m + 1)]
    return Q(
        stem=rf"Let $D$ be the wedge $x^2+y^2\le {big_r ** 2}$ with polar angle "
             rf"$0\le\theta\le {tex(alpha_sym)}$. Which polar integral equals "
             rf"$\iint_D {tex((x ** 2 + y ** 2) ** m)}\,dA$?",
        answer=options[0],
        distractors=[(options[1], "coordinates", "The integrand is converted but the area element is treated as if it were Cartesian."),
                     (options[2], "coordinates", "An extra radial factor is inserted beyond the one the area element provides."),
                     (options[3], "region", "The wedge is swept through twice its stated angle."),
                     (options[4], "region", "The squared radius from the circle equation is used as the radius itself.")],
        solution=[rf"In polar coordinates the integrand is ${tex(r ** (2 * m))}$ and $dA=r\,dr\,d\theta$.",
                  rf"The wedge gives $0\le\theta\le {tex(alpha_sym)}$ and $0\le r\le {big_r}$.",
                  rf"So the correct setup is {options[0]}."],
        idea="Converting to polar coordinates changes both the integrand and the area element. "
             "The extra radial factor is part of the geometry, not an optional decoration.",
        hints=["Convert the integrand and the area element separately.",
               "Check the angle swept by the wedge and the largest radius separately."],
        check=check)


@family("muse_integrals.polar_annulus_reciprocal", ["polar-integrals"], 4, "compute", 150,
        "Reciprocal integrand on an annular sector")
def polar_annulus_reciprocal(rng):
    while True:
        a = rng.randint(1, 2)
        b = a + rng.randint(1, 2)
        k = rng.randint(1, 3)
        alpha_sym, alpha = rng.choice([(sp.pi / 3, math.pi / 3), (sp.pi / 2, math.pi / 2),
                                       (sp.pi, math.pi)])
        answer = k * alpha_sym * sp.log(sp.Rational(b, a))
        wrong = [k * alpha_sym * (sp.Rational(1, a) - sp.Rational(1, b)),
                 k * alpha_sym * (b - a),
                 2 * k * sp.pi * sp.log(sp.Rational(b, a)),
                 -answer]
        if _distinct([float(v) for v in [answer, *wrong]]):
            break
    check = _iter2(lambda th, rr: k / rr ** 2 * rr, 0.0, alpha,
                   lambda th: a + 0 * th, lambda th: b + 0 * th)
    return Q(
        stem=rf"Let $D$ be the sector ${a ** 2}\le x^2+y^2\le {b ** 2}$ with polar angle "
             rf"$0\le\theta\le {tex(alpha_sym)}$. Evaluate "
             rf"$\iint_D \dfrac{{{k}}}{{x^2+y^2}}\,dA$.",
        answer=answer,
        distractors=[(wrong[0], "coordinates", "The polar area element loses its radial factor before integrating."),
                     (wrong[1], "algebra", "The denominator is converted as if it were the radius rather than its square."),
                     (wrong[2], "region", "The sector is replaced by the full annulus through a complete turn."),
                     (wrong[3], "sign", "The logarithm of the ratio of radii is written upside down.")],
        solution=[rf"In polar coordinates the integral is ${_int(0, alpha_sym)} {_int(a, b)} "
                  rf"\dfrac{{{k}}}{{r^2}}\cdot r\,dr\,d\theta$.",
                  rf"The radial part is ${k}$ times the integral of $1/r$ from ${a}$ to ${b}$.",
                  rf"The value is ${tex(answer)}$."],
        idea="On an annulus the polar Jacobian can cancel part of a radial integrand. "
             "What remains determines whether the radial integral is a power or a logarithm.",
        hints=["Write the integrand and the area element in polar form before integrating.",
               "The angular integral is just the angle of the sector."],
        check=check)


@family("muse_integrals.polar_circle_reconstruct", ["polar-integrals", "order-reversal"], 4,
        "region", 180, "Reconstruct a disk from a polar bound")
def polar_circle_reconstruct(rng):
    a = rng.randint(1, 3)
    sine = rng.choice([True, False])
    if sine:
        th_lo, th_hi = 0.0, math.pi
        r_hi = lambda th: 2 * a * np.sin(th)
        correct = (0, a)
        swapped = (a, 0)
        shifted = (0, 2 * a)
        half = (0, a, 0.0, math.pi)
        bound_tex = tex(2 * a * sp.sin(theta))
        th_lo_tex, th_hi_tex = 0, sp.pi
    else:
        th_lo, th_hi = -math.pi / 2, math.pi / 2
        r_hi = lambda th: 2 * a * np.cos(th)
        correct = (a, 0)
        swapped = (0, a)
        shifted = (2 * a, 0)
        half = (a, 0, -math.pi / 2, math.pi / 2)
        bound_tex = tex(2 * a * sp.cos(theta))
        th_lo_tex, th_hi_tex = -sp.pi / 2, sp.pi / 2
    candidates = [(correct[0], correct[1], a, 0.0, 2 * math.pi),
                  (swapped[0], swapped[1], a, 0.0, 2 * math.pi),
                  (correct[0], correct[1], 2 * a, 0.0, 2 * math.pi),
                  (shifted[0], shifted[1], a, 0.0, 2 * math.pi),
                  (half[0], half[1], a, half[2], half[3])]

    def target_moments():
        return [_iter2(lambda th, rr, j=j: (np.ones_like(rr) if j == 0 else
                                            rr * np.cos(th) if j == 1 else rr * np.sin(th)) * rr,
                       th_lo, th_hi, lambda th: 0 * th, r_hi)
                for j in range(3)]

    def candidate_moments(spec):
        cx, cy, rad, p_lo, p_hi = spec
        return [_iter2(lambda p, s, j=j: (np.ones_like(s) if j == 0 else
                                          cx + s * np.cos(p) if j == 1 else cy + s * np.sin(p)) * s,
                       p_lo, p_hi, lambda p: 0 * p, lambda p: rad + 0 * p)
                for j in range(3)]

    def check():
        target = target_moments()
        return [all(_close(v, t, 1e-5) for v, t in zip(candidate_moments(spec), target))
                for spec in candidates]

    def disk(cx, cy, rad):
        return rf"the disk ${tex((x - cx) ** 2 + (y - cy) ** 2)}\le {rad ** 2}$"

    half_text = (rf"the half of {disk(*correct, a)} with $y\ge {a}$" if sine
                 else rf"the half of {disk(*correct, a)} with $x\ge {a}$")
    options = [f"D is {disk(*correct, a)}.",
               f"D is {disk(*swapped, a)}.",
               f"D is {disk(*correct, 2 * a)}.",
               f"D is {disk(*shifted, a)}.",
               f"D is {half_text}."]
    boundary = (rf"$r={bound_tex}$ becomes $x^2+y^2={2 * a}y$" if sine
                else rf"$r={bound_tex}$ becomes $x^2+y^2={2 * a}x$")
    return Q(
        stem=rf"A region $D$ is integrated in polar coordinates as "
             rf"${_int(th_lo_tex, th_hi_tex)} {_int(0, bound_tex)} f(r\cos\theta,r\sin\theta)\,r\,dr\,d\theta$ "
             rf"for every continuous $f$. Which region is $D$?",
        answer=options[0],
        distractors=[(options[1], "coordinates", "The roles of sine and cosine are exchanged when locating the centre."),
                     (options[2], "region", "The coefficient in the polar bound is read as the radius of the disk."),
                     (options[3], "region", "The farthest point of the disk from the origin is mistaken for its centre."),
                     (options[4], "region", "The angular range is mistaken for a restriction to half of the disk.")],
        solution=[rf"Multiplying the boundary equation by $r$ gives {boundary}.",
                  rf"Completing the square gives the circle bounding {disk(*correct, a)}, and the stated angles trace it once.",
                  options[0]],
        idea="A polar bound involving sine or cosine usually describes a circle through the origin. "
             "Completing the square reveals its centre and radius.",
        hints=["Multiply the boundary equation by the radial variable.",
               "Convert to Cartesian coordinates and complete the square."],
        check=check)


@family("muse_integrals.tetrahedron_equivalent_order", ["triple-integrals", "order-reversal"], 4,
        "equivalent", 210, "Reorder a triple integral over a tetrahedron")
def tetrahedron_equivalent_order(rng):
    f = lambda u, v, w: np.exp(0.3 * u + 0.2 * v - 0.1 * w) + u * v
    while True:
        a, b, c = (rng.randint(1, 4) for _ in range(3))
        # Each spec: outer z, middle y, inner x bounds as functions.
        specs = [
            (lambda zz: 0 * zz, lambda zz: b * (1 - zz / c),
             lambda zz, yy: 0 * yy, lambda zz, yy: a * (1 - yy / b - zz / c)),
            (lambda zz: 0 * zz, lambda zz: b * (1 - zz / c),
             lambda zz, yy: 0 * yy, lambda zz, yy: b * (1 - yy / b - zz / c)),
            (lambda zz: 0 * zz, lambda zz: b * (1 - zz / c),
             lambda zz, yy: 0 * yy, lambda zz, yy: a * (1 - zz / c) + 0 * yy),
            (lambda zz: 0 * zz, lambda zz: b * (1 - zz / c),
             lambda zz, yy: 0 * yy, lambda zz, yy: a * (1 - yy / b) + 0 * zz),
            (lambda zz: 0 * zz, lambda zz: b + 0 * zz,
             lambda zz, yy: 0 * yy, lambda zz, yy: a * (1 - yy / b - zz / c)),
        ]
        target = _iter3(lambda xx, yy, zz: np.exp(0.3 * xx + 0.2 * yy - 0.1 * zz) + xx * yy,
                        0.0, float(a),
                        lambda xx: 0 * xx, lambda xx: b * (1 - xx / a),
                        lambda xx, yy: 0 * yy, lambda xx, yy: c * (1 - xx / a - yy / b), n=16)
        vals = [_iter3(lambda zz, yy, xx: np.exp(0.3 * xx + 0.2 * yy - 0.1 * zz) + xx * yy,
                       0.0, float(c), s[0], s[1], s[2], s[3], n=16) for s in specs]
        if _only_first(vals, target):
            break

    def check():
        vals = [_iter3(lambda zz, yy, xx: np.exp(0.3 * xx + 0.2 * yy - 0.1 * zz) + xx * yy,
                       0.0, float(c), s[0], s[1], s[2], s[3], n=16) for s in specs]
        return [_close(v, target, 1e-5) for v in vals]

    y_top = b * (1 - z / c)
    x_top = a * (1 - y / b - z / c)

    def option(y_hi, x_hi):
        return rf"${_int(0, c)} {_int(0, y_hi)} {_int(0, x_hi)} f(x,y,z)\,dx\,dy\,dz$"

    options = [option(y_top, x_top),
               option(y_top, b * (1 - y / b - z / c)),
               option(y_top, a * (1 - z / c)),
               option(y_top, a * (1 - y / b)),
               option(b, x_top)]
    return Q(
        stem=rf"For a continuous function $f$, which integral equals "
             rf"${_int(0, a)} {_int(0, b * (1 - x / a))} {_int(0, c * (1 - x / a - y / b))} "
             rf"f(x,y,z)\,dz\,dy\,dx$?",
        answer=options[0],
        distractors=[(options[1], "region", "The intercept belonging to another axis is used for the innermost bound."),
                     (options[2], "region", "The innermost bound ignores how much of the plane budget the middle variable uses."),
                     (options[3], "region", "The innermost bound ignores the height already fixed by the outer variable."),
                     (options[4], "region", "The middle variable is allowed its full intercept at every height.")],
        solution=[rf"The solid is $x,y,z\ge 0$ with ${tex(x / a + y / b + z / c)}\le 1$.",
                  rf"Fixing $z$ leaves ${tex(y / b)}\le {tex(1 - z / c)}$, and then solving the plane inequality for $x$ gives $x\le {tex(x_top)}$.",
                  rf"Hence the reordered integral is {options[0]}."],
        idea="Every order of integration over a tetrahedron comes from solving one plane inequality. "
             "Each inner bound must account for all variables already fixed.",
        hints=["Write the solid as inequalities before touching the integral.",
               "Solve the plane equation for the new innermost variable."],
        check=check)


@family("muse_integrals.cylindrical_tilted_top", ["cylindrical", "triple-integrals"], 4,
        "compute", 180, "Volume under a tilted plane over a disk")
def cylindrical_tilted_top(rng):
    while True:
        big_r = rng.randint(1, 3)
        k = rng.randint(1, 2)
        height = k * big_r + rng.randint(1, 3)
        answer = sp.pi * big_r ** 2 * height
        wrong = [sp.pi * big_r ** 2 * (height + k * big_r),
                 sp.pi * big_r ** 2 * (height - k * big_r),
                 2 * sp.pi * big_r * height,
                 4 * sp.pi * big_r ** 2 * height]
        if _distinct([float(v) for v in [answer, *wrong]]):
            break
    check = _iter2(lambda th, rr: (height + k * rr * np.cos(th)) * rr, 0.0, 2 * math.pi,
                   lambda th: 0 * th, lambda th: big_r + 0 * th)
    return Q(
        stem=rf"Find the volume of the solid $x^2+y^2\le {big_r ** 2}$, "
             rf"$0\le z\le {tex(height + k * x)}$.",
        answer=answer,
        distractors=[(wrong[0], "region", "The greatest height of the tilted top is used over the whole disk."),
                     (wrong[1], "region", "The least height of the tilted top is used over the whole disk."),
                     (wrong[2], "coordinates", "The cylindrical volume element loses its radial factor."),
                     (wrong[3], "formula", "The diameter of the circular base is used where the radius belongs.")],
        solution=[rf"In cylindrical coordinates the height is ${tex(height + k * r * sp.cos(theta))}$ and $dV=r\,dz\,dr\,d\theta$.",
                  rf"The term with $\cos\theta$ integrates to zero over a full turn, leaving the height ${height}$ over a disk of radius ${big_r}$.",
                  rf"The volume is ${tex(answer)}$."],
        idea="A linear tilt over a symmetric disk raises one side as much as it lowers the other. "
             "Symmetry can remove a term before any heavy integration.",
        hints=["Use cylindrical coordinates and integrate the height over the disk.",
               "Ask what the cosine term contributes over a complete turn."],
        check=check)


@family("muse_integrals.cylindrical_paraboloid_setup", ["cylindrical", "triple-integrals"], 4,
        "equivalent", 180, "Cylindrical setup between a paraboloid and a plane")
def cylindrical_paraboloid_setup(rng):
    while True:
        big_r = rng.randint(1, 3)
        c = rng.choice([1, 2])
        height = c * big_r ** 2
        # Specs: r upper limit, z lower bound function, Jacobian power of r.
        specs = [(float(big_r), lambda rr: c * rr ** 2, 1),
                 (float(big_r), lambda rr: c * rr ** 2, 0),
                 (float(height), lambda rr: c * rr ** 2, 1),
                 (float(big_r), lambda rr: 0 * rr, 1),
                 (float(big_r), lambda rr: c * rr, 1)]
        target = _iter3(lambda th, rr, zz: (1 + zz) * rr, 0.0, 2 * math.pi,
                        lambda th: 0 * th, lambda th: big_r + 0 * th,
                        lambda th, rr: c * rr ** 2, lambda th, rr: height + 0 * rr)
        vals = [_iter3(lambda th, rr, zz, p=p: (1 + zz) * rr ** p, 0.0, 2 * math.pi,
                       lambda th: 0 * th, lambda th, r_hi=r_hi: r_hi + 0 * th,
                       lambda th, rr, lo=lo: lo(rr), lambda th, rr: height + 0 * rr)
                for r_hi, lo, p in specs]
        if _only_first(vals, target):
            break

    def check():
        vals = [_iter3(lambda th, rr, zz, p=p: (1 + zz) * rr ** p, 0.0, 2 * math.pi,
                       lambda th: 0 * th, lambda th, r_hi=r_hi: r_hi + 0 * th,
                       lambda th, rr, lo=lo: lo(rr), lambda th, rr: height + 0 * rr)
                for r_hi, lo, p in specs]
        return [_close(v, target, 1e-5) for v in vals]

    def option(r_hi, z_lo, jac):
        factor = r"\,r" if jac else ""
        return (rf"${_int(0, 2 * sp.pi)} {_int(0, r_hi)} {_int(z_lo, height)} "
                rf"f(r\cos\theta,r\sin\theta,z){factor}\,dz\,dr\,d\theta$")

    options = [option(big_r, c * r ** 2, True),
               option(big_r, c * r ** 2, False),
               option(height, c * r ** 2, True),
               option(big_r, 0, True),
               option(big_r, c * r, True)]
    return Q(
        stem=rf"Let $E$ be the solid between the paraboloid $z={tex(c * (x ** 2 + y ** 2))}$ "
             rf"and the plane $z={height}$. Which cylindrical integral equals "
             rf"$\iiint_E f(x,y,z)\,dV$ for every continuous $f$?",
        answer=options[0],
        distractors=[(options[1], "coordinates", "The cylindrical volume element is written without its radial factor."),
                     (options[2], "region", "The height of the rim is used as the radius of the circular rim."),
                     (options[3], "region", "The solid is extended all the way down to the coordinate plane."),
                     (options[4], "algebra", "The paraboloid is converted as if its radial dependence were linear.")],
        solution=[rf"The surfaces meet where ${tex(c * r ** 2)}={height}$, so $r={big_r}$ at the rim.",
                  rf"For each radius, $z$ runs from the paraboloid ${tex(c * r ** 2)}$ up to ${height}$, and $dV=r\,dz\,dr\,d\theta$.",
                  rf"The correct setup is {options[0]}."],
        idea="For a solid of revolution, the rim radius comes from intersecting the two surfaces. "
             "The lower surface, upper surface, and Jacobian each contribute one piece of the setup.",
        hints=["Find where the paraboloid meets the plane first.",
               "For a fixed radius, describe the vertical segment inside the solid."],
        check=check)


@family("muse_integrals.spherical_cone_moment", ["spherical", "triple-integrals"], 4,
        "compute", 180, "Radial integrand inside a spherical cone")
def spherical_cone_moment(rng):
    while True:
        big_r = rng.randint(1, 3)
        k = rng.randint(1, 3)
        alpha_sym, alpha = rng.choice([(sp.pi / 3, math.pi / 3), (sp.pi / 2, math.pi / 2),
                                       (2 * sp.pi / 3, 2 * math.pi / 3)])
        cos_a = sp.cos(alpha_sym)
        answer = k * sp.pi * big_r ** 4 * (1 - cos_a) / 2
        wrong = [k * sp.pi * big_r ** 2 * (1 - cos_a),
                 k * sp.pi * alpha_sym * big_r ** 4 / 2,
                 k * sp.pi * big_r ** 4,
                 k * sp.pi * big_r ** 4 * (1 + cos_a) / 2]
        if _distinct([float(v) for v in [answer, *wrong]]):
            break
    check = _iter3(lambda th, p, s: k * s * s ** 2 * np.sin(p), 0.0, 2 * math.pi,
                   lambda th: 0 * th, lambda th: alpha + 0 * th,
                   lambda th, p: 0 * p, lambda th, p: big_r + 0 * p)
    return Q(
        stem=rf"Let $E$ be the part of the ball $x^2+y^2+z^2\le {big_r ** 2}$ whose spherical "
             rf"angle from the positive $z$-axis satisfies $0\le\phi\le {tex(alpha_sym)}$. "
             rf"Evaluate $\iiint_E {tex(k * sp.sqrt(x ** 2 + y ** 2 + z ** 2))}\,dV$.",
        answer=answer,
        distractors=[(wrong[0], "coordinates", "The spherical volume element loses the square of the radial variable."),
                     (wrong[1], "coordinates", "The sine factor in the spherical volume element is omitted."),
                     (wrong[2], "region", "The cone restriction is ignored and the whole ball is integrated."),
                     (wrong[3], "sign", "The cosine term from the angular integral enters with the wrong sign.")],
        solution=[rf"In spherical coordinates the integrand is ${tex(k * rho)}$ and $dV=\rho^2\sin\phi\,d\rho\,d\phi\,d\theta$.",
                  rf"The radial integral contributes ${tex(sp.Rational(big_r ** 4, 4))}$ and the angular part contributes $2\pi(1-\cos({tex(alpha_sym)}))$.",
                  rf"The value is ${tex(answer)}$."],
        idea="In spherical coordinates the integrand and the Jacobian combine into one radial power. "
             "The cone angle enters only through the sine integral.",
        hints=["Rewrite the square root using the spherical radial variable.",
               "Separate the radial, polar-angle, and azimuthal integrals."],
        check=check)


@family("muse_integrals.spherical_cone_setup", ["spherical", "triple-integrals"], 4,
        "find-error", 180, "Find the correct spherical cone bound")
def spherical_cone_setup(rng):
    while True:
        big_r = rng.randint(1, 3)
        coeff_tex, alpha_sym, alpha = rng.choice([
            (r"\sqrt{3}", sp.pi / 6, math.pi / 6),
            ("", sp.pi / 4, math.pi / 4),
            (r"\dfrac{1}{\sqrt{3}}", sp.pi / 3, math.pi / 3)])
        # Specs: theta upper, phi upper, rho upper function of phi, integrand kind.
        specs = [(2 * math.pi, alpha, lambda p: big_r + 0 * p, "full"),
                 (2 * math.pi, math.pi - alpha, lambda p: big_r + 0 * p, "full"),
                 (2 * math.pi, alpha, lambda p: big_r + 0 * p, "no-sin"),
                 (2 * math.pi, alpha, lambda p: big_r * np.sin(p), "full"),
                 (math.pi, alpha, lambda p: big_r + 0 * p, "full")]
        target = _iter3(lambda th, p, s: s ** 2 * np.sin(p), 0.0, 2 * math.pi,
                        lambda th: 0 * th, lambda th: alpha + 0 * th,
                        lambda th, p: 0 * p, lambda th, p: big_r + 0 * p)
        vals = [_iter3(lambda th, p, s, kind=kind: s ** 2 * (np.sin(p) if kind == "full" else 1),
                       0.0, th_hi, lambda th: 0 * th,
                       lambda th, p_hi=p_hi: p_hi + 0 * th,
                       lambda th, p: 0 * p, lambda th, p, up=up: up(p))
                for th_hi, p_hi, up, kind in specs]
        if _only_first(vals, target):
            break

    def check():
        vals = [_iter3(lambda th, p, s, kind=kind: s ** 2 * (np.sin(p) if kind == "full" else 1),
                       0.0, th_hi, lambda th: 0 * th,
                       lambda th, p_hi=p_hi: p_hi + 0 * th,
                       lambda th, p: 0 * p, lambda th, p, up=up: up(p))
                for th_hi, p_hi, up, kind in specs]
        return [_close(v, target, 1e-5) for v in vals]

    def option(theta_hi, phi_hi, rho_hi, sine):
        factor = r"\rho^2\sin\phi" if sine else r"\rho^2"
        return (rf"${_int(0, theta_hi)} {_int(0, phi_hi)} {_int(0, rho_hi)} "
                rf"{factor}\,d\rho\,d\phi\,d\theta$")

    options = [option(2 * sp.pi, alpha_sym, big_r, True),
               option(2 * sp.pi, sp.pi - alpha_sym, big_r, True),
               option(2 * sp.pi, alpha_sym, big_r, False),
               option(2 * sp.pi, alpha_sym, big_r * sp.sin(phi), True),
               option(sp.pi, alpha_sym, big_r, True)]
    return Q(
        stem=rf"Let $E$ be the part of the ball $x^2+y^2+z^2\le {big_r ** 2}$ lying above the cone "
             rf"$z={coeff_tex}\sqrt{{x^2+y^2}}$. Which spherical integral gives the volume of $E$?",
        answer=options[0],
        distractors=[(options[1], "region", "The polar angle is measured from the wrong end of its range."),
                     (options[2], "coordinates", "The sine factor in the spherical volume element is dropped."),
                     (options[3], "coordinates", "A cylindrical-style radial bound is used inside spherical coordinates."),
                     (options[4], "region", "Only half of the azimuthal turn around the axis is swept.")],
        solution=[rf"On the cone, $\tan\phi=\dfrac{{\sqrt{{x^2+y^2}}}}{{z}}$, which gives $\phi={tex(alpha_sym)}$; above the cone means smaller $\phi$.",
                  rf"The ball gives $0\le\rho\le {big_r}$, with a full azimuthal turn and $dV=\rho^2\sin\phi\,d\rho\,d\phi\,d\theta$.",
                  rf"The correct setup is {options[0]}."],
        idea="A cone through the origin is a constant polar-angle surface in spherical coordinates. "
             "Which side of the cone is wanted decides whether the angle runs up to or down from that value.",
        hints=["Express the cone condition using the polar angle from the vertical axis.",
               "Decide separately the ranges of all three spherical variables."],
        check=check)


@family("muse_integrals.tetrahedron_z_moment", ["triple-integrals"], 4, "compute", 180,
        "First moment of a tetrahedron")
def tetrahedron_z_moment(rng):
    while True:
        a, b = rng.randint(1, 4), rng.randint(1, 4)
        c = rng.randint(2, 4)
        answer = sp.Rational(a * b * c * c, 24)
        wrong = [sp.Rational(a * b * c * c, 18),
                 sp.Rational(a * b * c * c, 12),
                 sp.Rational(a * b * c * c, 6),
                 sp.Rational(a * b * c, 24)]
        if _distinct([float(v) for v in [answer, *wrong]]):
            break
    check = _iter3(lambda xx, yy, zz: zz, 0.0, float(a),
                   lambda xx: 0 * xx, lambda xx: b * (1 - xx / a),
                   lambda xx, yy: 0 * yy, lambda xx, yy: c * (1 - xx / a - yy / b))
    return Q(
        stem=rf"Let $E$ be the tetrahedron $x,y,z\ge 0$ with "
             rf"${tex(x / a + y / b + z / c)}\le 1$. "
             rf"Evaluate $\iiint_E z\,dV$.",
        answer=answer,
        distractors=[(wrong[0], "concept", "The centroid height of a triangle is used in place of that of a tetrahedron."),
                     (wrong[1], "formula", "The volume of the tetrahedron is taken with the wrong numerical factor."),
                     (wrong[2], "region", "Every point is treated as if it sat at the top vertex height."),
                     (wrong[3], "calculation", "One factor of the vertical intercept is lost along the way.")],
        solution=[rf"The tetrahedron has volume $\dfrac{{{a}\cdot{b}\cdot{c}}}{{6}}={tex(sp.Rational(a * b * c, 6))}$.",
                  rf"Its centroid is the average of the four vertices, so its height is ${c}/4$; the integral of $z$ is volume times centroid height.",
                  rf"The value is ${tex(answer)}$."],
        idea="The integral of a coordinate over a solid is its volume times the corresponding centroid coordinate. "
             "For a tetrahedron the centroid averages the four vertices.",
        hints=["Think about what the integral of a coordinate measures for a solid.",
               "The vertices of the tetrahedron are read off from the intercepts."],
        check=check)


@family("muse_integrals.semicircle_reverse_singular", ["order-reversal", "polar-integrals"], 5,
        "order-change", 240, "Reverse the order on a semicircular disk")
def semicircle_reverse_singular(rng):
    a = rng.randint(2, 3)
    k = rng.randint(1, 3)
    answer = sp.Integer(k * a * a)
    wrong = [sp.Rational(k * a * a, 2), sp.Integer(2 * k * a * a),
             sp.pi * k * a * a / 4, sp.Rational(k * a * a, 4)]
    # Independent check: adaptive numerical integration in the original order.
    inner = lambda xx: mp.quad(lambda yy: k * yy / mp.sqrt(a * a - yy * yy),
                               [0, mp.sqrt(a * a - xx * xx)], tol=1e-10)
    check = float(mp.quad(inner, [-a, 0, a], tol=1e-10))
    return Q(
        stem=rf"Let $D$ be the semicircular disk $x^2+y^2\le {a ** 2}$, $y\ge 0$. "
             rf"Evaluate the improper integral $\iint_D \dfrac{{{k}y}}{{\sqrt{{{a ** 2}-y^2}}}}\,dA$.",
        answer=answer,
        distractors=[(wrong[0], "region", "Only the right half of each horizontal slice is counted."),
                     (wrong[1], "region", "The disk is treated as a full disk instead of the upper half."),
                     (wrong[2], "formula", "An area formula for the semicircle is substituted for the actual slice computation."),
                     (wrong[3], "region", "Only one quadrant of the disk is counted instead of the whole upper half.")],
        solution=[rf"With $y$ fixed between $0$ and ${a}$, $x$ runs from $-\sqrt{{{a ** 2}-y^2}}$ to $\sqrt{{{a ** 2}-y^2}}$, a slice of width $2\sqrt{{{a ** 2}-y^2}}$.",
                  rf"The width cancels the denominator, leaving ${_int(0, a)} {tex(2 * k * y)}\,dy$.",
                  rf"The value is ${tex(answer)}$."],
        idea="Choosing the slicing direction can turn a singular-looking integrand into a simple one. "
             "Here the slice width is exactly the factor sitting in the denominator.",
        hints=["The integrand depends on only one variable; slice perpendicular to that variable.",
               "Write the width of a horizontal slice using the circle equation."],
        check=check)


@family("muse_integrals.spherical_shell_reciprocal", ["spherical", "triple-integrals"], 3,
        "compute", 150, "Reciprocal-square integrand on a spherical shell sector")
def spherical_shell_reciprocal(rng):
    while True:
        a = rng.randint(1, 2)
        b = a + rng.randint(1, 2)
        k = rng.randint(1, 3)
        alpha_sym, alpha = rng.choice([(sp.pi / 3, math.pi / 3), (sp.pi / 2, math.pi / 2),
                                       (2 * sp.pi / 3, 2 * math.pi / 3)])
        factor = 2 * k * sp.pi * (1 - sp.cos(alpha_sym))
        answer = factor * (b - a)
        wrong = [factor * (sp.Rational(1, a) - sp.Rational(1, b)),
                 2 * k * sp.pi * alpha_sym * (b - a),
                 factor * sp.Rational(b * b - a * a, 2),
                 4 * k * sp.pi * (b - a)]
        if _distinct([float(v) for v in [answer, *wrong]]):
            break
    check = _iter3(lambda th, p, s: k / s ** 2 * s ** 2 * np.sin(p), 0.0, 2 * math.pi,
                   lambda th: 0 * th, lambda th: alpha + 0 * th,
                   lambda th, p: a + 0 * p, lambda th, p: b + 0 * p)
    return Q(
        stem=rf"Let $E$ be the region ${a ** 2}\le x^2+y^2+z^2\le {b ** 2}$ whose spherical angle "
             rf"from the positive $z$-axis satisfies $0\le\phi\le {tex(alpha_sym)}$. "
             rf"Evaluate $\iiint_E \dfrac{{{k}}}{{x^2+y^2+z^2}}\,dV$.",
        answer=answer,
        distractors=[(wrong[0], "coordinates", "The spherical volume element loses the square of the radial variable."),
                     (wrong[1], "coordinates", "The sine factor in the spherical volume element is omitted."),
                     (wrong[2], "algebra", "The denominator is converted as if it were the radius rather than its square."),
                     (wrong[3], "region", "The polar angle is swept through the whole sphere instead of the stated cap.")],
        solution=[rf"In spherical coordinates the integrand is $\dfrac{{{k}}}{{\rho^2}}$ and $dV=\rho^2\sin\phi\,d\rho\,d\phi\,d\theta$, so the radial factors cancel.",
                  rf"What remains is ${k}$ times the radial length ${b - a}$, the azimuthal turn $2\pi$, and $1-\cos({tex(alpha_sym)})$.",
                  rf"The value is ${tex(answer)}$."],
        idea="A reciprocal-square integrand is tailor-made for spherical coordinates. "
             "The Jacobian cancels the denominator and leaves a product of three simple factors.",
        hints=["Convert the denominator and the volume element separately.",
               "After cancellation, each variable contributes its own simple factor."],
        check=check)
