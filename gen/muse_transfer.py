"""Transfer families combining two or more chapters.

Skills used are only theorem-selection, gradient, spherical, stokes and
lagrange.  Every check recomputes the answer by a different route from the
worked solution: a different theorem, a KKT/angle solve, finite differences,
or direct numerical integration of the original curve/surface integral.
Conceptual checks evaluate every option on concrete examples.
"""
import math

import numpy as np
import sympy as sp

from gen.core import Q, family, nz, tex, vec


def _flat(v):
    if isinstance(v, (tuple, list)):
        out = []
        for x in v:
            out.extend(_flat(x))
        return out
    return [float(sp.N(v))]


def _coef_term(coef, var, first=False):
    """One signed term such as '-3x', ' + y' or ' - 2z' (coef nonzero)."""
    body = ("" if abs(coef) == 1 else str(abs(coef))) + var
    if first:
        return ("-" if coef < 0 else "") + body
    return (" - " if coef < 0 else " + ") + body


def _lin(pairs):
    return "".join(_coef_term(coef, var, i == 0)
                   for i, (coef, var) in enumerate(pairs))


def _distinct(vals):
    flat = [_flat(v) for v in vals]
    for i in range(len(flat)):
        for j in range(i):
            if len(flat[i]) == len(flat[j]) and all(
                    abs(a - b) <= 1e-9 * max(1.0, abs(a), abs(b))
                    for a, b in zip(flat[i], flat[j])):
                return False
    return True


def _sphere_flux(field, radius, upper=False):
    """Numerical outward flux through a sphere (or upper hemisphere).

    Gauss-Legendre in u = cos(phi), uniform trapezoid in theta; the
    surface element is radius^2 du dtheta.
    """
    u, w = np.polynomial.legendre.leggauss(24)
    if upper:
        u, w = 0.5 * (u + 1.0), 0.5 * w
    theta = np.linspace(0.0, 2.0 * math.pi, 64, endpoint=False)
    uu, tt = np.meshgrid(u, theta, indexing="ij")
    ww = np.repeat(w[:, None], len(theta), axis=1)
    s = np.sqrt(np.maximum(0.0, 1.0 - uu ** 2))
    x = radius * s * np.cos(tt)
    y = radius * s * np.sin(tt)
    z = radius * uu
    fx, fy, fz = field(x, y, z)
    normal_dot = (fx * x + fy * y + fz * z) / radius
    return float(np.sum(normal_dot * radius ** 2 * ww) * (2.0 * math.pi / len(theta)))


def _disk_flux_up(field, radius):
    """Numerical upward flux through the disk z = 0 of the given radius."""
    r, w = np.polynomial.legendre.leggauss(20)
    r, w = 0.5 * radius * (r + 1.0), 0.5 * radius * w
    theta = np.linspace(0.0, 2.0 * math.pi, 64, endpoint=False)
    rr, tt = np.meshgrid(r, theta, indexing="ij")
    ww = np.repeat(w[:, None], len(theta), axis=1)
    x, y = rr * np.cos(tt), rr * np.sin(tt)
    _, _, fz = field(x, y, np.zeros_like(x))
    return float(np.sum(fz * rr * ww) * (2.0 * math.pi / len(theta)))


def _half_ball_div_integral(divergence, radius):
    """Numerical triple integral of a divergence over the upper half-ball."""
    rho, wr = np.polynomial.legendre.leggauss(16)
    rho, wr = 0.5 * radius * (rho + 1.0), 0.5 * radius * wr
    u, wu = np.polynomial.legendre.leggauss(16)
    u, wu = 0.5 * (u + 1.0), 0.5 * wu
    theta = np.linspace(0.0, 2.0 * math.pi, 32, endpoint=False)
    rr, uu, tt = np.meshgrid(rho, u, theta, indexing="ij")
    ww = (wr[:, None, None] * wu[None, :, None]
          * np.ones((1, 1, len(theta))))
    s = np.sqrt(np.maximum(0.0, 1.0 - uu ** 2))
    x = rr * s * np.cos(tt)
    y = rr * s * np.sin(tt)
    z = rr * uu
    vals = divergence(x, y, z) * rr ** 2
    return float(np.sum(vals * ww) * (2.0 * math.pi / len(theta)))


@family("muse_transfer.lagrange_sphere_linear_max", ["lagrange", "gradient"],
        4, "multi-topic", 150, "Maximum of a linear function on a sphere")
def lagrange_sphere_linear_max(rng):
    while True:
        a, b, c = nz(rng, -4, 4), nz(rng, -4, 4), nz(rng, -4, 4)
        radius = rng.randint(2, 4)
        norm2 = a * a + b * b + c * c
        answer = radius * sp.sqrt(norm2)
        wrong = [radius * (abs(a) + abs(b) + abs(c)),
                 sp.sqrt(norm2),
                 radius * sp.sqrt(a * a + b * b),
                 sp.Integer(norm2)]
        if _distinct([answer, *wrong]):
            break
    # Independent check: Cauchy-Schwarz, not Lagrange multipliers.
    check = sp.sqrt(a * a + b * b + c * c) * sp.sqrt(radius * radius)
    return Q(
        stem=fr"Find the maximum value of $f(x,y,z)={_lin([(a, 'x'), (b, 'y'), (c, 'z')])}$ subject to $x^2+y^2+z^2={radius * radius}$.",
        answer=answer,
        distractors=[
            (wrong[0], "concept", "This maximises each coordinate separately, which no single point on the sphere can do."),
            (wrong[1], "formula", "This is the length of the gradient, but the radius of the sphere was forgotten."),
            (wrong[2], "misread", "This drops the $z$-term and treats the problem as if it were in the plane."),
            (wrong[3], "concept", "This evaluates $f$ at the gradient itself, which is not on the sphere in general.")],
        solution=[
            fr"$\nabla f={vec([a, b, c])}$ and $\nabla g=\langle 2x,2y,2z\rangle$ for $g=x^2+y^2+z^2$.",
            fr"Lagrange's equations make $\langle x,y,z\rangle$ a positive multiple of ${vec([a, b, c])}$ at the maximum.",
            fr"Scaling that direction to length ${radius}$ and substituting gives the maximum value ${tex(answer)}$."],
        idea="On a sphere, a linear function is largest in the direction of its own gradient. The constraint fixes the length of that direction vector, not its components separately.",
        hints=["Write the Lagrange equations and look at what they say about the direction of the point.",
               "The optimum point is parallel to the gradient; use the constraint only to find its length."],
        check=check)


@family("muse_transfer.spherical_flux_divergence",
        ["theorem-selection", "spherical"], 4, "theorem-choice", 150,
        "Flux through a sphere, rotation included")
def spherical_flux_divergence(rng):
    while True:
        a, b, c, d = nz(rng, -3, 3), nz(rng, -3, 3), nz(rng, -3, 3), nz(rng, -3, 3)
        radius = rng.randint(2, 3)
        total = a + b + c
        answer = total * sp.Rational(4, 3) * sp.pi * radius ** 3
        wrong = [total * 4 * sp.pi * radius ** 2,
                 total * 4 * sp.pi * radius ** 3,
                 -answer,
                 (a + b) * sp.Rational(4, 3) * sp.pi * radius ** 3]
        if total and _distinct([answer, *wrong]):
            break
    # Independent check: direct numerical surface integral in spherical
    # coordinates, with no use of the divergence theorem.
    check = _sphere_flux(
        lambda x, y, z: (a * x - d * y, b * y + d * x, c * z), float(radius))
    return Q(
        stem=fr"Let $\mathbf F=\langle {_lin([(a, 'x'), (-d, 'y')])},\ {_lin([(b, 'y'), (d, 'x')])},\ {_lin([(c, 'z')])}\rangle$. Find the outward flux of $\mathbf F$ through the sphere $x^2+y^2+z^2={radius * radius}$.",
        answer=answer,
        distractors=[
            (wrong[0], "formula", "This multiplies the divergence by the surface area instead of by the enclosed volume."),
            (wrong[1], "formula", "This uses $4\\pi R^3$ for the volume and forgets the factor of one third."),
            (wrong[2], "orientation", "This is the inward flux; the problem asks for the outward normal."),
            (wrong[3], "calculation", "This omits the $z$-component when computing the divergence.")],
        solution=[
            fr"$\nabla\cdot\mathbf F={total}$; the rotational terms contribute nothing to the divergence.",
            r"The sphere is closed and $\mathbf F$ is smooth everywhere, so the divergence theorem applies.",
            fr"Flux $={total}\cdot\tfrac43\pi({radius})^3={tex(answer)}$."],
        idea="A rotational part can make a field look complicated while contributing nothing to divergence. For a closed surface, check divergence and enclosed volume before parametrising anything.",
        hints=["Decide whether the surface is closed and which theorem that suggests.",
               "Compute the divergence first; some terms may cancel or contribute zero."],
        check=check)


@family("muse_transfer.stokes_sphere_latitude_circulation",
        ["stokes", "spherical", "theorem-selection"], 4, "multi-topic", 180,
        "Circulation around a latitude circle of a sphere")
def stokes_sphere_latitude_circulation(rng):
    radius, height, circle_r = rng.choice(
        [(5, 3, 4), (5, 4, 3), (10, 6, 8), (10, 8, 6), (13, 5, 12), (13, 12, 5)])
    while True:
        a, b = nz(rng, -3, 3), nz(rng, -3, 3)
        answer = 2 * a * sp.pi * circle_r ** 2
        wrong = [2 * a * sp.pi * radius ** 2,
                 a * sp.pi * circle_r ** 2,
                 -answer,
                 2 * a * sp.pi * circle_r]
        if _distinct([answer, *wrong]):
            break
    # Independent check: numerical line integral around the latitude circle.
    t = np.linspace(0.0, 2.0 * math.pi, 512, endpoint=False)
    x, y = circle_r * np.cos(t), circle_r * np.sin(t)
    fx, fy = -a * y, a * x
    dx, dy = -circle_r * np.sin(t), circle_r * np.cos(t)
    check = float(np.sum(fx * dx + fy * dy) * (2.0 * math.pi / len(t)))
    return Q(
        stem=fr"Let $C$ be the circle where the sphere $x^2+y^2+z^2={radius * radius}$ meets the plane $z={height}$, traversed counterclockwise as viewed from above. For $\mathbf F=\langle {_lin([(-a, 'y')])},\ {_lin([(a, 'x')])},\ {_lin([(b, 'z')])}\rangle$, find $\oint_C\mathbf F\cdot d\mathbf r$.",
        answer=answer,
        distractors=[
            (wrong[0], "region", "This uses the radius of the sphere instead of the radius of the latitude circle."),
            (wrong[1], "formula", "This uses $a$ where the curl has $2a$, losing a factor of two."),
            (wrong[2], "orientation", "This reverses the stated counterclockwise orientation."),
            (wrong[3], "formula", "This uses the circumference scale instead of the area enclosed by the circle.")],
        solution=[
            fr"On $z={height}$ the sphere gives $x^2+y^2={radius * radius}-{height * height}={circle_r * circle_r}$, so $C$ bounds a flat disk of radius ${circle_r}$.",
            fr"$\nabla\times\mathbf F=\langle 0,0,{2 * a}\rangle$, and counterclockwise viewed from above matches the upward normal on that disk.",
            fr"By Stokes' theorem the circulation is ${2 * a}$ times the disk area $\pi({circle_r})^2$, namely ${tex(answer)}$."],
        idea="Stokes' theorem lets you replace a curved cap by the flat disk with the same boundary. The radius that matters is the boundary circle's radius, which the sphere and plane determine together.",
        hints=["First find the actual radius of the circle $C$, not the radius of the sphere.",
               "Choose the simplest surface bounded by $C$ and match its normal to the direction of travel."],
        check=check)


@family("muse_transfer.gradient_potential_line_integral",
        ["gradient", "theorem-selection"], 4, "theorem-choice", 150,
        "Line integral with no path specified")
def gradient_potential_line_integral(rng):
    while True:
        a, b = nz(rng, -3, 3), nz(rng, -3, 3)
        p = [rng.randint(-2, 2) for _ in range(3)]
        q = [rng.randint(-2, 2) for _ in range(3)]
        if p == q:
            continue

        def potential(pt):
            return a * pt[0] ** 2 * pt[1] + b * pt[2] ** 3

        answer = sp.Integer(potential(q) - potential(p))
        wrong = [sp.Integer(potential(p) - potential(q)),
                 sp.Integer(potential(q) + potential(p)),
                 sp.Integer(a * (q[0] ** 2 * q[1] - p[0] ** 2 * p[1])),
                 sp.Integer(a * (q[0] ** 2 * q[1] - p[0] ** 2 * p[1])
                            + b * (q[2] ** 2 - p[2] ** 2))]
        if _distinct([answer, *wrong]):
            break
    # Independent check: Simpson's rule along the straight segment P to Q
    # (exact here, since the integrand is a polynomial of degree two in t).
    n = 200
    t = np.linspace(0.0, 1.0, n + 1)
    pts = [p[i] + t * (q[i] - p[i]) for i in range(3)]
    field = [2 * a * pts[0] * pts[1], a * pts[0] ** 2, 3 * b * pts[2] ** 2]
    integrand = sum(field[i] * (q[i] - p[i]) for i in range(3))
    weights = np.ones(n + 1)
    weights[1:-1:2] = 4.0
    weights[2:-1:2] = 2.0
    check = float(np.sum(weights * integrand) / (3.0 * n))
    return Q(
        stem=fr"Let $\mathbf F=\langle {_lin([(2 * a, 'xy')])},\ {_lin([(a, 'x^2')])},\ {_lin([(3 * b, 'z^2')])}\rangle$ and let $C$ be any piecewise smooth curve from $P({p[0]},{p[1]},{p[2]})$ to $Q({q[0]},{q[1]},{q[2]})$. Find $\int_C\mathbf F\cdot d\mathbf r$.",
        answer=answer,
        distractors=[
            (wrong[0], "sign", "This subtracts the potential values in the wrong order, end minus start reversed."),
            (wrong[1], "algebra", "This adds the endpoint values instead of taking their difference."),
            (wrong[2], "misread", "This finds only part of the potential and ignores the $z$-term of the field."),
            (wrong[3], "formula", "This integrates the $z$-component to the wrong power when building the potential.")],
        solution=[
            fr"$\mathbf F=\nabla f$ for $f(x,y,z)={_lin([(a, 'x^2y'), (b, 'z^3')])}$, as differentiating $f$ confirms.",
            r"A gradient field is conservative, so the missing path does not matter; only the endpoints do.",
            fr"The integral is $f(Q)-f(P)={potential(q)}-({potential(p)})={tex(answer)}$."],
        idea="When no path is specified, that is itself a hint: the field must be conservative. Find a potential and subtract its endpoint values in the order end minus start.",
        hints=["Try to recognise each component as a partial derivative of one function.",
               "If the field is a gradient, what information about $C$ is actually needed?"],
        check=check)


@family("muse_transfer.lagrange_closest_point_plane",
        ["lagrange", "gradient"], 4, "multi-topic", 180,
        "Closest point on a plane to the origin")
def lagrange_closest_point_plane(rng):
    while True:
        base = rng.choice([(1, 2, 2), (2, 3, 6), (3, 6, 2), (1, 4, 8), (4, 4, 7)])
        coeffs = list(base)
        rng.shuffle(coeffs)
        a, b, c = [s * v for s, v in zip(
            [rng.choice([-1, 1]) for _ in range(3)], coeffs)]
        root = int(round(math.sqrt(a * a + b * b + c * c)))
        # |k| >= 2 keeps the distance and squared-distance options apart.
        k = rng.choice([-3, -2, 2, 3])
        d = k * root
        norm2 = a * a + b * b + c * c
        answer = sp.Rational(d * d, norm2)
        wrong = [sp.Rational(d * d, abs(a) + abs(b) + abs(c)),
                 sp.Rational(abs(d), root),
                 sp.Rational(d * d, a * a + b * b),
                 sp.Rational(d * d, norm2 * norm2)]
        if _distinct([answer, *wrong]):
            break
    # Independent check: solve the KKT linear system numerically.
    matrix = np.array([[2.0, 0.0, 0.0, -a], [0.0, 2.0, 0.0, -b],
                       [0.0, 0.0, 2.0, -c], [a, b, c, 0.0]])
    sol = np.linalg.solve(matrix, np.array([0.0, 0.0, 0.0, float(d)]))
    check = float(np.sum(sol[:3] ** 2))
    return Q(
        stem=fr"Find the minimum value of $f(x,y,z)=x^2+y^2+z^2$ subject to ${_lin([(a, 'x'), (b, 'y'), (c, 'z')])}={d}$.",
        answer=answer,
        distractors=[
            (wrong[0], "formula", "This adds the absolute values of the coefficients instead of their squares."),
            (wrong[1], "misread", "This is the minimum distance itself, but the problem asks for its square."),
            (wrong[2], "misread", "This ignores the $z$-coefficient of the plane, as if the problem were two-dimensional."),
            (wrong[3], "algebra", "This squares the denominator a second time when substituting back into $f$.")],
        solution=[
            fr"Lagrange: $\langle 2x,2y,2z\rangle=\lambda\langle {a},{b},{c}\rangle$, so the closest point is a multiple of ${vec([a, b, c])}$.",
            fr"Writing the point as $t{vec([a, b, c])}$ and using the plane gives $t({norm2})={d}$.",
            fr"Hence the minimum value is $t^2({norm2})=\dfrac{{{d * d}}}{{{norm2}}}={tex(answer)}$."],
        idea="Minimising squared distance on a plane is a Lagrange problem whose answer is a squared distance, not a distance. The closest point lies along the plane's normal direction.",
        hints=["The gradient of $f$ must be parallel to the normal vector of the plane.",
               "Parametrise the point as a multiple of that normal, then impose the plane equation."],
        check=check)


@family("muse_transfer.gradient_average_over_ball",
        ["spherical", "gradient"], 4, "multi-topic", 180,
        "Average of a squared gradient over a ball")
def gradient_average_over_ball(rng):
    while True:
        k = rng.randint(1, 3)
        radius = rng.randint(2, 7)
        answer = sp.Rational(3 * k * k * radius * radius, 5)
        wrong = [sp.Rational(k * k * radius * radius, 5),
                 sp.Integer(k * k * radius * radius),
                 k * k * sp.Rational(4, 5) * sp.pi * radius ** 5,
                 sp.Rational(k * k * radius * radius, 2)]
        if _distinct([answer, *wrong]):
            break
    # Independent check: numerical spherical-coordinate integration of the
    # average, with Gauss-Legendre nodes in rho and in u = cos(phi).
    rho, wr = np.polynomial.legendre.leggauss(20)
    rho, wr = 0.5 * radius * (rho + 1.0), 0.5 * radius * wr
    # u = cos(phi) runs over [-1, 1]; no rescaling of these nodes.
    u, wu = np.polynomial.legendre.leggauss(20)
    integral = (float(np.sum(wr * (k * rho) ** 2 * rho ** 2))
                * float(np.sum(wu)) * 2.0 * math.pi)
    check = integral / (4.0 / 3.0 * math.pi * radius ** 3)
    coeff = "" if k == 2 else tex(sp.Rational(k, 2))
    grad_coeff = "" if k == 1 else str(k)
    return Q(
        stem=fr"Let $f(x,y,z)={coeff}(x^2+y^2+z^2)$. Find the average value of $\lVert\nabla f\rVert^2$ over the solid ball $x^2+y^2+z^2\le {radius * radius}$.",
        answer=answer,
        distractors=[
            (wrong[0], "concept", "This is the average of just one squared coordinate, not the sum of all three."),
            (wrong[1], "concept", "This is the value on the boundary sphere, not the average over the solid ball."),
            (wrong[2], "misread", "This is the triple integral itself; an average must also divide by the volume."),
            (wrong[3], "coordinates", "This is the two-dimensional disk average, carried over unchanged to a ball.")],
        solution=[
            fr"$\nabla f={grad_coeff}\langle x,y,z\rangle$, so $\lVert\nabla f\rVert^2={k * k}(x^2+y^2+z^2)={k * k}\rho^2$ in spherical coordinates.",
            fr"The triple integral is ${k * k}\int_0^{{{radius}}}\rho^4\,d\rho\int_0^\pi\sin\phi\,d\phi\int_0^{{2\pi}}d\theta={tex(wrong[2])}$.",
            fr"Dividing by the volume $\tfrac43\pi({radius})^3$ gives the average ${tex(answer)}$."],
        idea="A squared gradient can turn into a purely radial function, which spherical coordinates handle in one line. An average is an integral divided by volume, and the Jacobian factor is essential.",
        hints=["Compute the gradient first and simplify its squared length before integrating.",
               "In spherical coordinates the integrand depends only on the radius; do not forget the Jacobian."],
        check=check)


@family("muse_transfer.gradient_field_must_hold",
        ["gradient", "stokes", "theorem-selection"], 5, "theorem-choice", 120,
        "What a gradient field does and does not force")
def gradient_field_must_hold(rng):
    letter = rng.choice(["f", "g", "h"])
    domain = rng.choice(["on all of $\\mathbb R^3$",
                         "on an open set containing every curve and surface below"])
    options = [
        fr"The circulation of $\mathbf F$ around every closed piecewise smooth curve is $0$.",
        r"The flux of $\mathbf F$ through every closed surface is $0$.",
        r"The divergence of $\mathbf F$ is $0$ at every point.",
        r"The line integral of $\mathbf F$ between two points depends on the path chosen.",
        r"The line integral of $\mathbf F$ along every open curve is $0$."]

    def check():
        # Test every option on concrete potentials, curves and surfaces.
        # Potentials: x^2 y + z^3, (x^2+y^2+z^2)/2, x z + y^2.
        grads = [lambda x, y, z: (2 * x * y, x ** 2, 3 * z ** 2),
                 lambda x, y, z: (x, y, z),
                 lambda x, y, z: (z, 2 * y, x)]
        divergences = [lambda x, y, z: 2 * y + 6 * z,
                       lambda x, y, z: 0 * x + 3.0,
                       lambda x, y, z: 0 * x + 2.0]
        t = np.linspace(0.0, 2.0 * math.pi, 256, endpoint=False)
        curves = [(np.cos(t), np.sin(t), 0 * t,
                   -np.sin(t), np.cos(t), 0 * t),
                  (2 * np.cos(t), np.sin(t), np.sin(t),
                   -2 * np.sin(t), np.cos(t), np.cos(t))]
        circulations = []
        for grad in grads:
            for cx, cy, cz, dx, dy, dz in curves:
                fx, fy, fz = grad(cx, cy, cz)
                circulations.append(
                    float(np.sum(fx * dx + fy * dy + fz * dz))
                    * 2.0 * math.pi / len(t))
        closed_curve_zero = all(abs(v) < 1e-8 for v in circulations)
        fluxes = [_sphere_flux(grad, 1.0) for grad in grads]
        closed_flux_zero = all(abs(v) < 1e-8 for v in fluxes)
        pts = [(0.3, -0.7, 1.1), (1.0, 2.0, -1.0)]
        divergence_zero = all(abs(float(div(*pt))) < 1e-9
                              for div in divergences for pt in pts)
        # Two paths from (0,0,0) to (1,1,1) for the first potential:
        # straight segment, then coordinate-by-coordinate segments.
        s = np.linspace(0.0, 1.0, 401)

        def simpson(vals):
            weights = np.ones_like(s)
            weights[1:-1:2] = 4.0
            weights[2:-1:2] = 2.0
            return float(np.sum(weights * vals) / (3.0 * (len(s) - 1)))

        straight = simpson(2 * s * s + s ** 2 + 3 * s ** 2)
        broken = 0.0 + simpson(np.ones_like(s)) + simpson(3 * s ** 2)
        path_depends = abs(straight - broken) > 1e-6
        open_curve_zero = abs(straight) < 1e-9
        return [closed_curve_zero, closed_flux_zero, divergence_zero,
                path_depends, open_curve_zero]

    return Q(
        stem=fr"Let ${letter}$ be smooth {domain} and let $\mathbf F=\nabla {letter}$. Which statement must be true?",
        answer=options[0],
        distractors=[
            (options[1], "theorem", "This confuses zero circulation with zero flux; divergence of a gradient need not vanish."),
            (options[2], "concept", "This confuses curl of a gradient, which vanishes, with divergence of a gradient."),
            (options[3], "theorem", "This is the opposite of path independence for a conservative field."),
            (options[4], "misread", "This extends the closed-curve result to open curves, where endpoint values matter.")],
        solution=[
            fr"By the fundamental theorem for line integrals, a closed curve starts and ends at the same point, so the integral is ${letter}(P)-{letter}(P)=0$; equivalently $\nabla\times\nabla {letter}=\mathbf 0$ in Stokes' theorem.",
            r"Nothing forces $\nabla\cdot\nabla " + letter + r"$ to vanish, so flux through a closed surface and integrals along open curves can be nonzero.",
            options[0]],
        idea="Gradient fields kill circulation, not flux. Curl of a gradient is zero, but divergence of a gradient is a Laplacian and is generally nonzero.",
        hints=["Separate statements about curves from statements about surfaces.",
               "Test the flux and divergence claims on the simplest quadratic potential you can think of."],
        check=check)


@family("muse_transfer.open_hemisphere_flux_method",
        ["theorem-selection", "spherical", "stokes"], 5, "theorem-choice", 180,
        "Flux through an open hemisphere: which method is valid")
def open_hemisphere_flux_method(rng):
    radius = rng.randint(2, 4)
    options = [
        fr"Close $S$ with the disk $x^2+y^2\le {radius * radius}$ in the plane $z=0$, apply the divergence theorem to the enclosed half-ball, and subtract the flux through that disk taken with its downward normal.",
        r"Apply the divergence theorem to $S$ alone, with no extra surface, because $S$ together with the origin encloses a region.",
        r"Replace the flux through $S$ by the circulation of $\mathbf F$ around its boundary circle, by Stokes' theorem.",
        r"Conclude the flux is $0$ whenever $\nabla\cdot\mathbf F=0$ throughout the half-ball, even though $S$ is open.",
        r"Replace the flux through $S$ by the flux through the flat disk with its upward normal, for every smooth $\mathbf F$."]

    def check():
        # Concrete fields, each with its divergence, tested numerically.
        fields = [
            (lambda x, y, z: (0 * x, 0 * y, 0 * z + 1.0),
             lambda x, y, z: 0 * x),
            (lambda x, y, z: (0 * x, 0 * y, z),
             lambda x, y, z: 0 * x + 1.0),
            (lambda x, y, z: (x, -y, 2 * z),
             lambda x, y, z: 0 * x + 2.0),
            (lambda x, y, z: (-y, x, 0 * z),
             lambda x, y, z: 0 * x),
        ]
        hemi, disk_up, volume, circulation = [], [], [], []
        t = np.linspace(0.0, 2.0 * math.pi, 256, endpoint=False)
        cx, cy = radius * np.cos(t), radius * np.sin(t)
        for field, divergence in fields:
            hemi.append(_sphere_flux(field, float(radius), upper=True))
            disk_up.append(_disk_flux_up(field, float(radius)))
            volume.append(_half_ball_div_integral(divergence, float(radius)))
            fx, fy, _ = field(cx, cy, np.zeros_like(cx))
            circulation.append(float(np.sum(
                fx * (-radius * np.sin(t)) + fy * (radius * np.cos(t))))
                * 2.0 * math.pi / len(t))
        tol = 1e-6
        # Option 1: hemi = volume - disk_downward = volume + disk_upward.
        cap_method = all(abs(h - (v + du)) < tol
                         for h, v, du in zip(hemi, volume, disk_up))
        direct = all(abs(h - v) < tol for h, v in zip(hemi, volume))
        stokes_flux = all(abs(h - circ) < tol
                          for h, circ in zip(hemi, circulation))
        # Fields 0 and 3 are the divergence-free examples.
        div_zero_open = all(abs(hemi[i]) < tol for i in (0, 3))
        disk_equal = all(abs(h - du) < tol
                         for h, du in zip(hemi, disk_up))
        return [cap_method, direct, stokes_flux, div_zero_open, disk_equal]

    return Q(
        stem=fr"Let $S$ be the upper hemisphere $x^2+y^2+z^2={radius * radius}$, $z\ge 0$, with outward normal, and let $\mathbf F$ be smooth on a neighbourhood of the enclosed half-ball. Which method correctly gives the flux of $\mathbf F$ through $S$ for every such $\mathbf F$?",
        answer=options[0],
        distractors=[
            (options[1], "theorem", "This applies the divergence theorem to a surface that is not closed."),
            (options[2], "theorem", "This confuses flux through a surface with the circulation that Stokes' theorem relates to curl flux."),
            (options[3], "concept", "This forgets that a divergence-free field can still flow through an open surface."),
            (options[4], "theorem", "This equality needs the divergence integral over the half-ball to vanish, which is not given.")],
        solution=[
            r"$S$ alone is open, so the divergence theorem does not apply to it directly; adding the flat disk makes a closed surface.",
            r"For the closed surface the disk's outward normal points downward, so flux through $S$ plus downward disk flux equals the divergence integral over the half-ball.",
            options[0]],
        idea="Open surfaces are handled by closing them, applying the theorem, and subtracting the cap with the correct orientation. Stokes' theorem is about curl flux and circulation, not about flux of the field itself.",
        hints=["Ask first whether $S$ is closed, and what extra piece would close it.",
               "Track the normal direction on the added disk as part of the closed solid."],
        check=check)


@family("muse_transfer.constrained_direction_on_sphere",
        ["gradient", "lagrange"], 5, "unfamiliar", 180,
        "Best tangent direction on a sphere")
def constrained_direction_on_sphere(rng):
    axis = rng.randint(0, 2)
    radius = rng.randint(2, 4)
    p_pair, q_pair = rng.choice([(3, 4), (4, 3), (6, 8), (8, 6), (5, 12), (12, 5)])
    p_pair *= rng.choice([-1, 1])
    q_pair *= rng.choice([-1, 1])
    others = [i for i in range(3) if i != axis]
    grad = [0, 0, 0]
    grad[axis] = nz(rng, -4, 4)
    grad[others[0]], grad[others[1]] = p_pair, q_pair
    point = [0, 0, 0]
    point[axis] = radius
    norm_t = math.hypot(p_pair, q_pair)

    def make_vec(axis_val, first, second):
        v = [None, None, None]
        v[axis] = axis_val
        v[others[0]] = first
        v[others[1]] = second
        return tuple(v)

    answer = make_vec(sp.Integer(0), sp.Rational(p_pair, int(norm_t)),
                      sp.Rational(q_pair, int(norm_t)))
    wrong = [tuple(sp.Rational(v, 1) / sp.sqrt(sum(u * u for u in grad))
                   for v in grad),
             make_vec(sp.Integer(0), sp.Integer(p_pair), sp.Integer(q_pair)),
             make_vec(sp.Integer(0), sp.Rational(-p_pair, int(norm_t)),
                      sp.Rational(-q_pair, int(norm_t))),
             make_vec(sp.Integer(0), sp.Rational(q_pair, int(norm_t)),
                      sp.Rational(p_pair, int(norm_t)))]
    while not _distinct([answer, *wrong]):
        # Only a swapped pair with equal entries could collide; nudge signs.
        q_pair = -q_pair
        grad[others[1]] = q_pair
        answer = make_vec(sp.Integer(0), sp.Rational(p_pair, int(norm_t)),
                          sp.Rational(q_pair, int(norm_t)))
        wrong[2] = make_vec(sp.Integer(0), sp.Rational(-p_pair, int(norm_t)),
                            sp.Rational(-q_pair, int(norm_t)))
        wrong[3] = make_vec(sp.Integer(0), sp.Rational(q_pair, int(norm_t)),
                            sp.Rational(p_pair, int(norm_t)))
    # Independent check: maximise the directional derivative over unit
    # tangent directions by a scan plus ternary refinement on the angle.
    def objective(theta):
        return p_pair * math.cos(theta) + q_pair * math.sin(theta)

    grid = [2.0 * math.pi * i / 720 for i in range(720)]
    best = max(grid, key=objective)
    lo, hi = best - 2.0 * math.pi / 720, best + 2.0 * math.pi / 720
    for _ in range(200):
        m1 = lo + (hi - lo) / 3.0
        m2 = hi - (hi - lo) / 3.0
        if objective(m1) < objective(m2):
            lo = m1
        else:
            hi = m2
    theta = 0.5 * (lo + hi)
    check = make_vec(0.0, math.cos(theta), math.sin(theta))
    names = ["x", "y", "z"]
    return Q(
        stem=fr"Let $f(x,y,z)={_lin([(grad[0], 'x'), (grad[1], 'y'), (grad[2], 'z')])}$ and $P=({point[0]},{point[1]},{point[2]})$ on the sphere $x^2+y^2+z^2={radius * radius}$. Among all unit vectors $\mathbf u$ tangent to the sphere at $P$, which one gives the largest directional derivative $D_{{\mathbf u}}f(P)$?",
        answer=answer,
        distractors=[
            (wrong[0], "concept", "This is the unconstrained gradient direction, which is not tangent to the sphere at $P$."),
            (wrong[1], "formula", "This has the right tangent direction but is not a unit vector as required."),
            (wrong[2], "orientation", "This tangent direction gives the smallest, most negative directional derivative instead."),
            (wrong[3], "algebra", "This swaps the two tangent components of the projected gradient.")],
        solution=[
            fr"$\nabla f={vec(grad)}$, and tangent vectors at $P$ have zero ${names[axis]}$-component, since the sphere's normal there points along the ${names[axis]}$-axis.",
            fr"Only the tangent part $\langle {p_pair},{q_pair}\rangle$ in the other two coordinates can contribute to $D_{{\mathbf u}}f(P)$.",
            fr"Normalising that tangent part gives $\mathbf u={vec(answer)}$."],
        idea="A constrained direction keeps only the part of the gradient lying in the allowed tangent space. Project first, then normalise; the normal component of the gradient is wasted motion.",
        hints=["Which component of a tangent vector at this point must be zero?",
               "Project the gradient onto the tangent plane, then make the result a unit vector."],
        check=check)


@family("muse_transfer.spherical_radial_directional_derivative",
        ["gradient", "spherical"], 4, "multi-topic", 150,
        "Radial directional derivative from spherical data")
def spherical_radial_directional_derivative(rng):
    while True:
        rho, cos_num = rng.choice([(5, 3), (5, 4), (10, 3), (10, 4),
                                   (13, 5), (13, 12), (5, -3), (13, -5)])
        cos_phi = sp.Rational(cos_num, rho)
        sin_phi = sp.sqrt(1 - cos_phi ** 2)
        theta = rng.choice([sp.pi / 6, sp.pi / 4, sp.pi / 3])
        a, b = nz(rng, -3, 3), nz(rng, -3, 3)
        answer = 2 * a * rho + b * cos_phi
        wrong = [sp.Integer(2 * a * rho + b),
                 2 * a * rho - b * cos_phi,
                 a * rho + b * cos_phi,
                 2 * a * rho + b * sin_phi]
        if _distinct([answer, *wrong]):
            break
    # Independent check: central finite difference along the radial line
    # through the Cartesian point determined by the spherical coordinates.
    phi = math.acos(float(cos_phi))
    th = float(theta)
    point = np.array([rho * math.sin(phi) * math.cos(th),
                      rho * math.sin(phi) * math.sin(th),
                      rho * math.cos(phi)])
    radial = point / rho

    def value(pt):
        return a * float(np.sum(pt ** 2)) + b * float(pt[2])

    h = 1e-6
    check = (value(point + h * radial) - value(point - h * radial)) / (2.0 * h)
    return Q(
        stem=fr"Use spherical coordinates with $\phi$ measured from the positive $z$-axis. At the point with $\rho={rho}$, $\phi=\arccos\left({tex(cos_phi)}\right)$ and $\theta={tex(theta)}$, find the directional derivative of $f(x,y,z)={_lin([(a, '(x^2+y^2+z^2)'), (b, 'z')])}$ in the outward radial direction.",
        answer=answer,
        distractors=[
            (wrong[0], "coordinates", "This treats the $z$-direction as if it were the radial direction."),
            (wrong[1], "sign", "This uses the inward radial component of the $z$-term instead of the outward one."),
            (wrong[2], "formula", "This differentiates the squared distance term without the factor of two."),
            (wrong[3], "coordinates", "This uses the sine of the polar angle where the cosine belongs, measuring from the wrong axis.")],
        solution=[
            fr"$\nabla f={2 * a}\langle x,y,z\rangle+({b})\mathbf k$, and the outward radial unit vector $\mathbf e_\rho$ satisfies $\langle x,y,z\rangle\cdot\mathbf e_\rho=\rho={rho}$.",
            fr"Also $\mathbf k\cdot\mathbf e_\rho=\cos\phi={tex(cos_phi)}$, whatever $\theta$ is.",
            fr"So $D_{{\mathbf e_\rho}}f=\nabla f\cdot\mathbf e_\rho={2 * a}({rho})+({b})\left({tex(cos_phi)}\right)={tex(answer)}$."],
        idea="Radial derivatives need only two dot products: the position vector with the radial direction, and the vertical direction with the radial direction. The azimuthal angle is a distraction for a function of this form.",
        hints=["Write the directional derivative as a dot product with the radial unit vector.",
               "You need the $z$-component of the radial unit vector, which the polar angle gives directly."],
        check=check)


@family("muse_transfer.stokes_gradient_plus_rotation",
        ["stokes", "gradient", "theorem-selection"], 4, "multi-topic", 180,
        "Circulation of a gradient plus a rotation")
def stokes_gradient_plus_rotation(rng):
    while True:
        a, b, c = nz(rng, -3, 3), nz(rng, -3, 3), nz(rng, -3, 3)
        radius = rng.randint(2, 4)
        height = rng.randint(-2, 2)
        answer = 2 * a * sp.pi * radius ** 2
        wrong = [-answer, sp.Integer(0), a * sp.pi * radius ** 2,
                 2 * a * sp.pi * radius]
        if _distinct([answer, *wrong]):
            break
    # Independent check: numerical line integral around the circle.
    t = np.linspace(0.0, 2.0 * math.pi, 512, endpoint=False)
    x, y = radius * np.cos(t), radius * np.sin(t)
    fx = 2 * b * x - a * y
    fy = c * height + a * x
    dx, dy = -radius * np.sin(t), radius * np.cos(t)
    check = float(np.sum(fx * dx + fy * dy) * (2.0 * math.pi / len(t)))
    return Q(
        stem=fr"Let $\mathbf F=\langle {_lin([(2 * b, 'x'), (-a, 'y')])},\ {_lin([(c, 'z'), (a, 'x')])},\ {_lin([(c, 'y')])}\rangle$ and let $C$ be the circle $x^2+y^2={radius * radius}$ in the plane $z={height}$, traversed counterclockwise as viewed from above. Find $\oint_C\mathbf F\cdot d\mathbf r$.",
        answer=answer,
        distractors=[
            (wrong[0], "orientation", "This reverses the stated counterclockwise orientation of the circle."),
            (wrong[1], "concept", "This treats the whole field as conservative, but only part of it is a gradient."),
            (wrong[2], "formula", "This loses the factor of two in the curl of the rotational part."),
            (wrong[3], "formula", "This uses the radius where Stokes' theorem needs the area of the enclosed disk.")],
        solution=[
            fr"Split $\mathbf F=\nabla({_lin([(b, 'x^2'), (c, 'yz')])})+\langle {_lin([(-a, 'y')])},{_lin([(a, 'x')])},0\rangle$; the gradient part has zero circulation around the closed curve $C$.",
            fr"The rotational part has curl $\langle 0,0,{2 * a}\rangle$, so by Stokes' theorem on the flat disk bounded by $C$ its circulation is ${2 * a}$ times the disk area.",
            fr"The total circulation is ${2 * a}\pi({radius})^2={tex(answer)}$."],
        idea="Decompose before integrating: a gradient part contributes nothing around a closed curve, and Stokes' theorem handles the rest. Recognising the potential hidden inside a field is half the problem.",
        hints=["Try to split the field into a gradient part and a simpler remaining part.",
               "For the remaining part, compare Stokes' theorem on a flat disk with direct parametrisation."],
        check=check)


@family("muse_transfer.singular_flux_through_sphere",
        ["theorem-selection", "spherical"], 5, "invalid-use", 150,
        "Zero divergence but nonzero flux: the singularity")
def singular_flux_through_sphere(rng):
    radius = rng.randint(2, 5)
    answer = 4 * sp.pi
    wrong = [sp.Integer(0), 4 * sp.pi * radius ** 2,
             4 * sp.pi * radius, -4 * sp.pi]
    # Independent check: direct numerical surface integral over the sphere.
    check = _sphere_flux(
        lambda x, y, z: tuple(v / (x ** 2 + y ** 2 + z ** 2) ** 1.5
                              for v in (x, y, z)), float(radius))
    return Q(
        stem=fr"Let $\mathbf F=\dfrac{{\langle x,y,z\rangle}}{{(x^2+y^2+z^2)^{{3/2}}}}$, defined for $(x,y,z)\ne(0,0,0)$. Find the outward flux of $\mathbf F$ through the sphere $x^2+y^2+z^2={radius * radius}$.",
        answer=answer,
        distractors=[
            (wrong[0], "theorem", "This applies the divergence theorem across the singularity at the origin, where the field is not defined."),
            (wrong[1], "formula", "This is the surface area alone, as if the field had unit magnitude on the sphere."),
            (wrong[2], "algebra", "This uses the wrong power of the radius for the magnitude of the field on the sphere."),
            (wrong[3], "orientation", "This is the inward flux; the problem asks for the outward normal.")],
        solution=[
            fr"On the sphere, $\mathbf F$ points radially outward with magnitude $1/{radius * radius}$, so $\mathbf F\cdot\mathbf n=1/{radius * radius}$ everywhere on it.",
            fr"The flux is therefore $\dfrac{{1}}{{{radius * radius}}}$ times the area $4\pi({radius})^2$.",
            fr"The flux is ${tex(answer)}$, independent of the radius; the divergence theorem cannot be applied across the singularity at the origin."],
        idea="Zero divergence away from a point does not give zero flux when the field is singular inside the surface. Always check the hypotheses of a theorem, not just its conclusion pattern.",
        hints=["Compute the field's magnitude and direction on the sphere itself before reaching for a theorem.",
               "Check whether the field is smooth at every point inside the sphere."],
        check=check)
