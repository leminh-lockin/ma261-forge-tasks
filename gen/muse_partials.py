"""Partial-derivative families built from tables, contours and point data.

The functions are mostly unknown: only values of the function and its
partials at one point (or a small table / contour description) are given.
Every check recomputes the answer by a different route than the solution:
differentiating a concrete model function that matches the given data,
finite differences of such a model, solving a linear system or a plane
equation, or (for the conceptual family) searching over concrete models
that match the stated data and testing each option on them.
"""
import sympy as sp
from gen.core import Q, family, nz, tex, vec

# Pythagorean direction vectors, so unit vectors have rational components.
_DIRS = [(3, 4), (4, 3), (-3, 4), (3, -4), (-4, 3), (4, -3),
         (5, 12), (12, 5), (-5, 12), (5, -12), (-12, 5), (12, -5)]


def _unit(v):
    m = sp.sqrt(v[0] ** 2 + v[1] ** 2)
    return (sp.Rational(v[0]) / m, sp.Rational(v[1]) / m)


def _flat(v):
    if isinstance(v, (tuple, list)):
        return tuple(float(sp.N(c)) for c in v)
    return (float(sp.N(v)),)


def _distinct(vals):
    flats = [_flat(v) for v in vals]
    for i in range(len(flats)):
        for j in range(i):
            if all(abs(x - y) < 1e-9 for x, y in zip(flats[i], flats[j])):
                return False
    return True


def _dec(r):
    """Short decimal string for a rational with denominator dividing 100."""
    r = sp.Rational(r)
    if r.q == 1:
        return str(r.p)
    s = f"{float(r):.2f}".rstrip("0").rstrip(".")
    return "0" if s in ("-0", "") else s


@family("muse_partials.chain_table_path", ["chain-rule"], 3, "compute", 120,
        "Chain rule from a table of point data")
def chain_table_path(rng):
    while True:
        t0, a, b = rng.randint(-2, 3), rng.randint(-3, 3), rng.randint(-3, 3)
        f0 = rng.randint(-5, 9)
        fx, fy = nz(rng, -5, 5), nz(rng, -5, 5)
        xp, yp = nz(rng, -4, 4), nz(rng, -4, 4)
        ans = fx * xp + fy * yp
        wrong = [fx * yp + fy * xp, fx * xp, fy * yp, fx + fy]
        if _distinct([ans, *wrong]):
            break
    # Check: differentiate the composition of concrete linear models that
    # match every number in the table.
    t = sp.symbols("t")
    x_m = a + xp * (t - t0)
    y_m = b + yp * (t - t0)
    z_m = f0 + fx * (x_m - a) + fy * (y_m - b)
    check = sp.diff(z_m, t).subs(t, t0)
    stem = (
        f"A differentiable function $f(x,y)$ and differentiable functions $x(t)$, $y(t)$ "
        f"satisfy the following data at $t={t0}$.\n\n"
        f"| quantity | value |\n|---|---|\n"
        f"| $x({t0}),\\ y({t0})$ | ${a},\\ {b}$ |\n"
        f"| $x'({t0}),\\ y'({t0})$ | ${xp},\\ {yp}$ |\n"
        f"| $f({a},{b})$ | ${f0}$ |\n"
        f"| $f_x({a},{b}),\\ f_y({a},{b})$ | ${fx},\\ {fy}$ |\n\n"
        f"For $z(t)=f(x(t),y(t))$, find $z'({t0})$."
    )
    return Q(
        stem=stem,
        answer=ans,
        distractors=[(wrong[0], "formula", "The two rates $x'$ and $y'$ were attached to the wrong partial derivatives."),
                     (wrong[1], "concept", "Only the $x$-path was counted; $z$ also changes because $y$ moves."),
                     (wrong[2], "concept", "Only the $y$-path was counted; $z$ also changes because $x$ moves."),
                     (wrong[3], "formula", "The partials were added without weighting them by how fast $x$ and $y$ move.")],
        solution=[f"Chain rule: $z'(t)=f_x\\,x'(t)+f_y\\,y'(t)$, with the partials evaluated at $(x(t),y(t))$.",
                  f"At $t={t0}$ the point is $({a},{b})$, so $z'({t0})=({fx})({xp})+({fy})({yp})$.",
                  f"$z'({t0})={tex(ans)}$."],
        idea="Each variable path contributes its partial derivative times the speed along that path. The value $f(a,b)$ itself is not needed for the rate.",
        hints=["Write $z'(t)$ in terms of $f_x$, $f_y$, $x'(t)$ and $y'(t)$ first.",
               "The partials must be read at the point $(x(t),y(t))$, which the table identifies."],
        check=check)


@family("muse_partials.gradient_from_two_directional", ["gradient", "directional"], 4, "reverse", 180,
        "Recover the gradient from two directional derivatives")
def gradient_from_two_directional(rng):
    while True:
        u = _unit(rng.choice(_DIRS))
        v = _unit(rng.choice(_DIRS))
        gx, gy = nz(rng, -6, 6), nz(rng, -6, 6)
        A = gx * u[0] + gy * u[1]
        B = gx * v[0] + gy * v[1]
        det = u[0] * v[1] - u[1] * v[0]
        if abs(float(det)) < 0.3:
            continue
        # What a student gets after swapping the two given values.
        swapped = sp.Matrix([[u[0], u[1]], [v[0], v[1]]]).LUsolve(sp.Matrix([B, A]))
        ans = (sp.Integer(gx), sp.Integer(gy))
        wrong = [(A, B), (sp.Integer(gy), sp.Integer(gx)),
                 (sp.Integer(-gx), sp.Integer(-gy)), (swapped[0], swapped[1])]
        if _distinct([ans, *wrong]):
            break
    a, b = rng.randint(-3, 3), rng.randint(-3, 3)
    # Check: solve the 2x2 system built from the stated data directly.
    sol = sp.Matrix([[u[0], u[1]], [v[0], v[1]]]).LUsolve(sp.Matrix([A, B]))
    check = (sol[0], sol[1])
    return Q(
        stem=(f"A differentiable function $f$ has directional derivatives "
              f"$D_{{\\mathbf u}}f({a},{b})={tex(A)}$ in the unit direction $\\mathbf u={vec(u)}$ and "
              f"$D_{{\\mathbf v}}f({a},{b})={tex(B)}$ in the unit direction $\\mathbf v={vec(v)}$. "
              f"Find $\\nabla f({a},{b})$."),
        answer=ans,
        distractors=[(wrong[0], "concept", "The two directional derivatives were treated as if they were the components $f_x$ and $f_y$."),
                     (wrong[1], "misread", "The components of the gradient came out in the wrong order."),
                     (wrong[2], "sign", "Both components have the wrong sign, as if the directions had been reversed."),
                     (wrong[3], "misread", "The two given directional values were swapped before solving the system.")],
        solution=[f"Write $\\nabla f({a},{b})=\\langle g_x,g_y\\rangle$. Then $\\mathbf u\\cdot\\nabla f={tex(A)}$ and $\\mathbf v\\cdot\\nabla f={tex(B)}$.",
                  f"That is ${tex(u[0])}g_x+{tex(u[1])}g_y={tex(A)}$ and ${tex(v[0])}g_x+{tex(v[1])}g_y={tex(B)}$, two linear equations for $g_x,g_y$ (the directions are not parallel, so the solution is unique).",
                  f"Solving gives $\\nabla f({a},{b})={vec(ans)}$."],
        idea="A directional derivative is the dot product of the gradient with a unit vector. Two non-parallel directions give two equations that determine both components.",
        hints=["Name the unknown components of the gradient and write one equation per direction.",
               "Each directional derivative is a dot product, not a component."],
        check=check)


@family("muse_partials.contour_gradient_vector", ["gradient", "directional"], 4, "diagram", 180,
        "Gradient from contour direction, spacing and labels")
def contour_gradient_vector(rng):
    while True:
        N = rng.choice(_DIRS)                       # integer normal direction
        q = int(sp.sqrt(N[0] ** 2 + N[1] ** 2))
        T = (-N[1], N[0])                           # integer tangent direction
        n = (sp.Rational(N[0], q), sp.Rational(N[1], q))
        t_unit = (sp.Rational(T[0], q), sp.Rational(T[1], q))
        m = rng.randint(2, 7)                       # |grad f|
        d = rng.choice([sp.Rational(1, 2), sp.Rational(2, 5), sp.Rational(3, 2), sp.Rational(5, 4)])
        delta = m * d                               # label step between contours
        w = (N[0] + T[0], N[1] + T[1])              # points to the increasing side
        ans = (m * n[0], m * n[1])
        wrong = [(-ans[0], -ans[1]),
                 (m * t_unit[0], m * t_unit[1]),
                 (ans[1], ans[0]),
                 (delta * d * n[0], delta * d * n[1])]
        if _distinct([ans, *wrong]):
            break
    a, b = rng.randint(-3, 3), rng.randint(-3, 3)
    # Check: rebuild the gradient from the stated contour data alone.
    # The two unit normals to the contour direction are the rotations of T;
    # keep the one pointing toward the increasing side, scale by delta/d.
    cand = [(sp.Rational(T[1], q), sp.Rational(-T[0], q)),
            (sp.Rational(-T[1], q), sp.Rational(T[0], q))]
    n_check = max(cand, key=lambda c: float(c[0] * w[0] + c[1] * w[1]))
    check = (delta / d * n_check[0], delta / d * n_check[1])
    return Q(
        stem=(f"Near the point $P({a},{b})$, the level curves of a differentiable function $f$ are "
              f"modelled as parallel straight lines in the direction ${vec(T)}$. Consecutive labelled "
              f"contours differ in value by ${tex(delta)}$, the perpendicular distance between consecutive "
              f"contours is ${tex(d)}$, and the labels increase on the side of the contour through $P$ "
              f"toward which the vector ${vec(w)}$ points. Find $\\nabla f(P)$ in this local model."),
        answer=ans,
        distractors=[(wrong[0], "orientation", "The gradient points toward increasing values, not decreasing ones."),
                     (wrong[1], "concept", "This vector runs along a contour, where $f$ does not change at all."),
                     (wrong[2], "misread", "The two components of the gradient were written in the wrong order."),
                     (wrong[3], "formula", "The magnitude was computed by multiplying the label step by the spacing instead of dividing.")],
        solution=[f"The gradient is perpendicular to the contours, so it is parallel to a unit normal of ${vec(T)}$, namely $\\pm{vec(n)}$.",
                  f"Labels increase toward the side ${vec(w)}$ points to, and ${vec(w)}\\cdot{vec(n)}>0$, so the sign is $+{vec(n)}$.",
                  f"The magnitude is the rate across contours: ${tex(delta)}/{tex(d)}={m}$.",
                  f"$\\nabla f(P)={m}{vec(n)}={vec(ans)}$."],
        idea="Contour direction gives the gradient's line, the side where labels increase gives its sign, and label step over spacing gives its magnitude.",
        hints=["The gradient is perpendicular to a level curve; find both unit normals first.",
               "Use the increasing side to pick the sign, and the spacing to get the magnitude."],
        check=check)


@family("muse_partials.linear_approx_from_table", ["linear-approx", "gradient"], 3, "compute", 150,
        "Linear approximation from tabulated partials")
def linear_approx_from_table(rng):
    while True:
        a, b = rng.randint(-3, 3), rng.randint(-3, 3)
        f0 = nz(rng, -6, 9)
        fx, fy = nz(rng, -6, 6), nz(rng, -6, 6)
        dx = rng.choice([sp.Rational(k, 10) for k in (-3, -2, -1, 1, 2, 3)])
        dy = rng.choice([sp.Rational(k, 10) for k in (-3, -2, -1, 1, 2, 3)])
        ans = f0 + fx * dx + fy * dy
        wrong = [fx * dx + fy * dy, f0 + fx * dy + fy * dx,
                 f0 - fx * dx - fy * dy, f0 + fx * dx]
        if _distinct([ans, *wrong]):
            break
    # Check: solve the tangent-plane equation (normal <-fx,-fy,1>) for z at
    # the target point, instead of evaluating the linearisation formula.
    X, Y, Z = sp.symbols("X Y Z")
    plane = -fx * (X - a) - fy * (Y - b) + (Z - f0)
    check = sp.solve(plane.subs({X: a + dx, Y: b + dy}), Z)[0]
    stem = (
        f"The table gives data for a differentiable function $f$ at $({a},{b})$.\n\n"
        f"| quantity | value |\n|---|---|\n"
        f"| $f({a},{b})$ | ${f0}$ |\n"
        f"| $f_x({a},{b})$ | ${fx}$ |\n"
        f"| $f_y({a},{b})$ | ${fy}$ |\n\n"
        f"Use the linear approximation at $({a},{b})$ to estimate $f({_dec(a + dx)},{_dec(b + dy)})$."
    )
    return Q(
        stem=stem,
        answer=ans,
        distractors=[(wrong[0], "formula", "The starting value $f(a,b)$ was left out; this is only the estimated change."),
                     (wrong[1], "misread", "The displacements in $x$ and $y$ were attached to the wrong partial derivatives."),
                     (wrong[2], "sign", "Both displacement terms were subtracted instead of added to the starting value."),
                     (wrong[3], "concept", "Only the change due to moving in $x$ was counted; the move in $y$ also matters.")],
        solution=[f"The linearisation is $L(x,y)={f0}+({fx})(x-{a})+({fy})(y-{b})$.",
                  f"The displacements are $\\Delta x={_dec(dx)}$ and $\\Delta y={_dec(dy)}$, so the estimate is ${f0}+({fx})({_dec(dx)})+({fy})({_dec(dy)})$.",
                  f"The estimate is ${tex(ans)}$."],
        idea="A linear approximation starts from the known value and adds each partial derivative times the displacement in its own variable.",
        hints=["Write the linearisation $L(x,y)$ at the tabulated point first.",
               "Track the sign and size of each displacement separately."],
        check=check)


@family("muse_partials.implicit_surface_partial", ["implicit-diff"], 4, "compute", 150,
        "Implicit partial from a table of partials of the defining function")
def implicit_surface_partial(rng):
    while True:
        a, b, c = rng.randint(-3, 3), rng.randint(-3, 3), rng.randint(-3, 3)
        Gx, Gy, Gz = nz(rng, -6, 6), nz(rng, -6, 6), nz(rng, -6, 6)
        ans = sp.Rational(-Gx, Gz)
        wrong = [sp.Rational(Gx, Gz), sp.Rational(-Gz, Gx),
                 sp.Rational(-Gx, Gy), sp.Rational(-Gy, Gz)]
        if _distinct([ans, *wrong]):
            break
    # Check: take the linear model of G matching the table, solve it for z
    # as an explicit function of x and y, and differentiate that.
    X, Y, Z = sp.symbols("X Y Z")
    G_model = Gx * (X - a) + Gy * (Y - b) + Gz * (Z - c)
    z_explicit = sp.solve(G_model, Z)[0]
    check = sp.diff(z_explicit, X)
    stem = (
        f"The equation $G(x,y,z)=0$ defines $z$ implicitly as a differentiable function of $x$ and $y$ "
        f"near $({a},{b},{c})$, where $G({a},{b},{c})=0$ and the partial derivatives of $G$ there are:\n\n"
        f"| $G_x$ | $G_y$ | $G_z$ |\n|---|---|---|\n| ${Gx}$ | ${Gy}$ | ${Gz}$ |\n\n"
        f"Find $\\dfrac{{\\partial z}}{{\\partial x}}$ at $(x,y)=({a},{b})$."
    )
    return Q(
        stem=stem,
        answer=ans,
        distractors=[(wrong[0], "sign", "The minus sign from moving the $z$-term across the equation was dropped."),
                     (wrong[1], "formula", "The ratio was inverted; the derivative of the solved-for variable belongs in the denominator."),
                     (wrong[2], "misread", "The denominator uses $G_y$, but $z$ is the variable being solved for, so it should be $G_z$."),
                     (wrong[3], "misread", "This is the partial derivative with respect to $y$, not with respect to $x$.")],
        solution=[f"Differentiate $G(x,y,z(x,y))=0$ with respect to $x$, holding $y$ fixed: $G_x+G_z\\,z_x=0$.",
                  f"So $z_x=-G_x/G_z=-({Gx})/({Gz})$ at the given point.",
                  f"$\\dfrac{{\\partial z}}{{\\partial x}}={tex(ans)}$."],
        idea="Implicit differentiation gives $z_x=-G_x/G_z$: minus sign, the differentiated variable's partial on top, the solved-for variable's partial below.",
        hints=["Differentiate the identity $G(x,y,z(x,y))=0$ with respect to $x$.",
               "Only two terms survive when $y$ is held fixed."],
        check=check)


@family("muse_partials.chain_missing_info", ["chain-rule"], 5, "missing-info", 120,
        "Chain rule data that do not determine the rate")
def chain_missing_info(rng):
    while True:
        t0, a, b = rng.randint(-2, 3), rng.randint(-3, 3), rng.randint(-3, 3)
        fx, xp = nz(rng, -5, 5), nz(rng, -4, 4)
        known = fx * xp
        claims = [known, 0, fx + xp, -known]
        if len(set(claims)) == 4:
            break
    options = [f"The value of $z'({t0})$ cannot be determined from the given data alone."] + \
              [f"$z'({t0})$ must equal ${c}$." for c in claims]

    def check():
        # Search concrete models matching every stated datum (same fx at the
        # point, same x'(t0), same point) while the unstated quantities
        # f_y and y'(t0) vary, and test each option on the models found.
        t, X, Y = sp.symbols("t X Y")
        values = []
        for fy in (-2, -1, 0, 1, 2):
            for yp in (-2, -1, 1, 2):
                f_model = fx * (X - a) + fy * (Y - b)
                x_model = a + xp * (t - t0)
                y_model = b + yp * (t - t0)
                if sp.diff(f_model, X).subs({X: a, Y: b}) != fx:
                    continue
                if sp.diff(x_model, t).subs(t, t0) != xp:
                    continue
                z_model = f_model.subs({X: x_model, Y: y_model})
                values.append(sp.diff(z_model, t).subs(t, t0))
        predicates = [lambda vals: len(set(vals)) > 1] + \
                     [(lambda c: (lambda vals: all(v == c for v in vals)))(c) for c in claims]
        return [bool(p(values)) for p in predicates]

    return Q(
        stem=(f"Let $z(t)=f(x(t),y(t))$ with $f$, $x$ and $y$ differentiable. At $t={t0}$ it is known that "
              f"$x({t0})={a}$, $y({t0})={b}$, $f_x({a},{b})={fx}$ and $x'({t0})={xp}$. "
              f"No information about $f_y({a},{b})$ or $y'({t0})$ is given. Which statement must be true?"),
        answer=options[0],
        distractors=[(options[1], "concept", "This counts only the $x$-path and silently assumes the $y$-path contributes nothing."),
                     (options[2], "concept", "Nothing given forces the two path contributions to cancel out exactly."),
                     (options[3], "formula", "The chain rule multiplies each partial by a rate; it does not add a partial to a rate."),
                     (options[4], "sign", "This is the negative of the $x$-path contribution, with the $y$-path still ignored.")],
        solution=[f"The chain rule gives $z'({t0})=f_x({a},{b})\\,x'({t0})+f_y({a},{b})\\,y'({t0})=({fx})({xp})+f_y({a},{b})\\,y'({t0})$.",
                  f"The second term is unknown: with $f_y({a},{b})\\,y'({t0})=0$ the rate would be ${known}$, and with $f_y({a},{b})\\,y'({t0})=1$ it would be ${known + 1}$, both consistent with the data.",
                  options[0]],
        idea="The chain rule needs every path's contribution. One missing partial or rate leaves the total rate free to vary.",
        hints=["Write out both terms of the chain rule and mark which factors are known.",
               "Try to build two examples that fit the data but give different rates."],
        check=check)


@family("muse_partials.max_rate_from_perp_directional", ["directional", "gradient"], 3, "compute", 150,
        "Maximum rate from directional derivatives in perpendicular directions")
def max_rate_from_perp_directional(rng):
    while True:
        u = _unit(rng.choice(_DIRS))
        v = (-u[1], u[0])
        p, qq, m = rng.choice([(3, 4, 5), (6, 8, 10), (5, 12, 13), (9, 12, 15), (8, 15, 17)])
        if rng.random() < 0.5:
            p, qq = qq, p
        A = rng.choice([-1, 1]) * p
        B = rng.choice([-1, 1]) * qq
        ans = sp.Integer(m)
        wrong = [sp.Integer(abs(A) + abs(B)), sp.Integer(A * A + B * B),
                 sp.Integer(max(abs(A), abs(B))), sp.sqrt(abs(A * A - B * B))]
        if _distinct([ans, *wrong]):
            break
    a, b = rng.randint(-3, 3), rng.randint(-3, 3)
    # Check: rebuild the gradient vector in xy-coordinates from its
    # components along u and v, then take its length.
    grad = (A * u[0] + B * v[0], A * u[1] + B * v[1])
    check = sp.sqrt(sp.simplify(grad[0] ** 2 + grad[1] ** 2))
    return Q(
        stem=(f"A differentiable function $f$ satisfies $D_{{\\mathbf u}}f({a},{b})={A}$ for the unit vector "
              f"$\\mathbf u={vec(u)}$ and $D_{{\\mathbf v}}f({a},{b})={B}$ for the unit vector "
              f"$\\mathbf v={vec(v)}$, which is perpendicular to $\\mathbf u$. "
              f"What is the maximum rate of increase of $f$ at $({a},{b})$?"),
        answer=ans,
        distractors=[(wrong[0], "formula", "Perpendicular components combine by Pythagoras, not by adding their sizes."),
                     (wrong[1], "calculation", "This is the squared magnitude; the square root was forgotten."),
                     (wrong[2], "concept", "The steepest direction is generally neither of the two given directions."),
                     (wrong[3], "formula", "The component squares should be added for a magnitude, not subtracted.")],
        solution=[f"The maximum rate of increase is $\\lVert\\nabla f({a},{b})\\rVert$.",
                  f"Since $\\mathbf u$ and $\\mathbf v$ are perpendicular unit vectors, they form an orthonormal basis, and the components of $\\nabla f$ in that basis are exactly ${A}$ and ${B}$.",
                  f"Hence $\\lVert\\nabla f({a},{b})\\rVert=\\sqrt{{({A})^2+({B})^2}}={tex(ans)}$."],
        idea="Directional derivatives in two perpendicular unit directions are the gradient's components in that basis, so its length follows from Pythagoras.",
        hints=["The maximum rate is the length of the gradient.",
               "In a perpendicular unit basis, directional derivatives are just components."],
        check=check)


@family("muse_partials.table_central_diff_directional", ["directional", "gradient"], 4, "compute", 210,
        "Directional derivative estimated from a table of values")
def table_central_diff_directional(rng):
    while True:
        a, b = rng.randint(-2, 2), rng.randint(-2, 2)
        c = rng.randint(-5, 9)
        px, py = nz(rng, -4, 4), nz(rng, -4, 4)
        qq, r, s = nz(rng, -2, 2), nz(rng, -2, 2), nz(rng, -2, 2)
        v = rng.choice(_DIRS)
        u = _unit(v)
        ans = px * u[0] + py * u[1]
        fwd = (px + qq) * u[0] + (py + s) * u[1]      # forward differences
        wrong = [fwd, px * v[0] + py * v[1], py * u[0] + px * u[1], -ans]
        if _distinct([ans, *wrong]):
            break

    def fval(X, Y):
        return c + px * (X - a) + py * (Y - b) + qq * (X - a) ** 2 + r * (X - a) * (Y - b) + s * (Y - b) ** 2

    rows = "\n".join(
        f"| ${Y}$ | ${fval(a - 1, Y)}$ | ${fval(a, Y)}$ | ${fval(a + 1, Y)}$ |"
        for Y in (b + 1, b, b - 1))
    stem = (
        f"The table gives values of a function $f(x,y)$ near $({a},{b})$.\n\n"
        f"| row $y$, column $x$ | ${a - 1}$ | ${a}$ | ${a + 1}$ |\n|---|---|---|---|\n{rows}\n\n"
        f"Estimate the directional derivative of $f$ at $({a},{b})$ in the direction of the vector "
        f"${vec(v)}$, estimating each partial derivative by a central difference from the table."
    )
    # Check: exact directional derivative of the underlying quadratic model
    # whose values fill the table (central differences are exact for it).
    X, Y = sp.symbols("X Y")
    f_model = c + px * (X - a) + py * (Y - b) + qq * (X - a) ** 2 + r * (X - a) * (Y - b) + s * (Y - b) ** 2
    check = (sp.diff(f_model, X).subs({X: a, Y: b}) * u[0]
             + sp.diff(f_model, Y).subs({X: a, Y: b}) * u[1])
    return Q(
        stem=stem,
        answer=ans,
        distractors=[(wrong[0], "formula", "Forward differences from the centre were used instead of the requested central differences."),
                     (wrong[1], "formula", "The direction vector was never normalised to a unit vector."),
                     (wrong[2], "misread", "The estimates of $f_x$ and $f_y$ were swapped before taking the dot product."),
                     (wrong[3], "sign", "This is the rate in the opposite direction to the one requested.")],
        solution=[f"Central differences along the middle row and column: $f_x({a},{b})\\approx\\dfrac{{{fval(a + 1, b)}-({fval(a - 1, b)})}}{{2}}={px}$ and $f_y({a},{b})\\approx\\dfrac{{{fval(a, b + 1)}-({fval(a, b - 1)})}}{{2}}={py}$.",
                  f"The unit vector in the direction ${vec(v)}$ is $\\mathbf u={vec(u)}$.",
                  f"So $D_{{\\mathbf u}}f({a},{b})\\approx\\langle {px},{py}\\rangle\\cdot{vec(u)}={tex(ans)}$."],
        idea="A table of values yields partial derivatives by central differences along a row and a column; the directional derivative is then the gradient estimate dotted with a unit vector.",
        hints=["Estimate $f_x$ from the middle row and $f_y$ from the middle column.",
               "A directional derivative needs a unit vector, so normalise the given direction."],
        check=check)


@family("muse_partials.chain_reverse_partial", ["chain-rule"], 4, "reverse", 150,
        "Recover an unknown partial from a known total rate")
def chain_reverse_partial(rng):
    while True:
        t0, a, b = rng.randint(-2, 3), rng.randint(-3, 3), rng.randint(-3, 3)
        fx, fy = nz(rng, -5, 5), nz(rng, -5, 5)
        xp, yp = nz(rng, -4, 4), nz(rng, -4, 4)
        dz = fx * xp + fy * yp
        ans = sp.Integer(fy)
        wrong = [sp.Rational(dz + fx * xp, yp), sp.Rational(dz, yp),
                 sp.Rational(dz - fx * xp, xp), sp.Rational(dz - fx, yp)]
        if _distinct([ans, *wrong]):
            break
    # Check: put an unknown coefficient for f_y into a concrete model,
    # differentiate the composition, and solve for the coefficient that
    # reproduces the stated total rate.
    t, X, Y, K = sp.symbols("t X Y K")
    f_model = fx * (X - a) + K * (Y - b)
    z_model = f_model.subs({X: a + xp * (t - t0), Y: b + yp * (t - t0)})
    check = sp.solve(sp.Eq(sp.diff(z_model, t).subs(t, t0), dz), K)[0]
    return Q(
        stem=(f"Let $z(t)=f(x(t),y(t))$ with $f$, $x$ and $y$ differentiable. At $t={t0}$, "
              f"$x({t0})={a}$, $y({t0})={b}$, $x'({t0})={xp}$, $y'({t0})={yp}$, "
              f"$f_x({a},{b})={fx}$ and $z'({t0})={dz}$. Find $f_y({a},{b})$."),
        answer=ans,
        distractors=[(wrong[0], "algebra", "The known $x$-path contribution was added instead of subtracted when isolating the unknown."),
                     (wrong[1], "concept", "The whole rate was blamed on the $y$-path, ignoring the known $x$-path contribution."),
                     (wrong[2], "formula", "After subtracting, the result was divided by $x'$ instead of by $y'$."),
                     (wrong[3], "formula", "The known contribution was taken as $f_x$ alone, forgetting to multiply by $x'$.")],
        solution=[f"Chain rule at $t={t0}$: $z'({t0})=f_x({a},{b})\\,x'({t0})+f_y({a},{b})\\,y'({t0})$, i.e. ${dz}=({fx})({xp})+f_y({a},{b})({yp})$.",
                  f"Subtract the known contribution and divide by $y'({t0})={yp}$: $f_y({a},{b})=\\dfrac{{{dz}-({fx})({xp})}}{{{yp}}}$.",
                  f"$f_y({a},{b})={tex(ans)}$."],
        idea="The chain rule is one linear equation in the unknown partial once the total rate and the other path are known.",
        hints=["Write the chain rule equation with the unknown partial as a symbol.",
               "Subtract the known path's contribution before dividing."],
        check=check)


@family("muse_partials.implicit_tangent_approx", ["implicit-diff", "linear-approx"], 4, "compute", 180,
        "Tangent-line estimate on an implicitly defined curve")
def implicit_tangent_approx(rng):
    while True:
        a, b = rng.randint(-3, 3), nz(rng, -4, 4)
        Fx, Fy = nz(rng, -6, 6), nz(rng, -6, 6)
        h = rng.choice([sp.Rational(k, 10) for k in (-3, -2, -1, 1, 2, 3)])
        slope = sp.Rational(-Fx, Fy)
        ans = b + slope * h
        wrong = [b - slope * h, b - sp.Rational(Fy, Fx) * h, slope * h, b - Fx * h]
        if _distinct([ans, *wrong]):
            break
    # Check: the linear model of F matching the table defines a line; solve
    # it explicitly for y at the target x.
    X, Y = sp.symbols("X Y")
    F_model = Fx * (X - a) + Fy * (Y - b)
    check = sp.solve(F_model.subs(X, a + h), Y)[0]
    stem = (
        f"A curve is defined implicitly by $F(x,y)=0$ near $({a},{b})$, where $F({a},{b})=0$ and\n\n"
        f"| $F_x({a},{b})$ | $F_y({a},{b})$ |\n|---|---|\n| ${Fx}$ | ${Fy}$ |\n\n"
        f"Use the tangent line to the curve at $({a},{b})$ to estimate the $y$-coordinate on the curve "
        f"when $x={_dec(a + h)}$."
    )
    return Q(
        stem=stem,
        answer=ans,
        distractors=[(wrong[0], "sign", "The slope of the tangent line has the wrong sign; implicit differentiation gives $-F_x/F_y$."),
                     (wrong[1], "formula", "The slope was inverted, as if $x$ were being estimated as a function of $y$."),
                     (wrong[2], "formula", "This is only the estimated change in $y$; the starting value at the point was forgotten."),
                     (wrong[3], "formula", "The slope was taken as $-F_x$, forgetting to divide by $F_y$.")],
        solution=[f"Implicit differentiation gives the slope $\\dfrac{{dy}}{{dx}}=-\\dfrac{{F_x}}{{F_y}}=-\\dfrac{{{Fx}}}{{{Fy}}}={tex(slope)}$ at $({a},{b})$.",
                  f"The tangent line is $y={b}+{tex(slope)}(x-{a})$, and the displacement is $\\Delta x={_dec(h)}$.",
                  f"At $x={_dec(a + h)}$ the estimate is $y\\approx{tex(ans)}$."],
        idea="For an implicit curve the tangent slope is $-F_x/F_y$; the estimate is the starting $y$ plus slope times the displacement in $x$.",
        hints=["Find the slope first by differentiating $F(x,y)=0$ implicitly.",
               "The estimate starts from the known point, not from zero."],
        check=check)


@family("muse_partials.chain_two_variable_partial", ["chain-rule", "gradient"], 5, "multi-topic", 180,
        "Chain rule for a partial derivative from a table")
def chain_two_variable_partial(rng):
    while True:
        s0, t0 = rng.randint(-2, 3), rng.randint(-2, 3)
        a, b = rng.randint(-3, 3), rng.randint(-3, 3)
        fx, fy = nz(rng, -5, 5), nz(rng, -5, 5)
        xs, xt = nz(rng, -4, 4), nz(rng, -4, 4)
        ys, yt = nz(rng, -4, 4), nz(rng, -4, 4)
        ans = fx * xs + fy * ys
        wrong = [fx * xt + fy * yt, fx * ys + fy * xs, fx * xs, fx * xs - fy * ys]
        if _distinct([ans, *wrong]):
            break
    # Check: differentiate a concrete composition of linear models matching
    # the table, with respect to s.
    S, T, X, Y = sp.symbols("S T X Y")
    x_m = a + xs * (S - s0) + xt * (T - t0)
    y_m = b + ys * (S - s0) + yt * (T - t0)
    z_m = (fx * (X - a) + fy * (Y - b)).subs({X: x_m, Y: y_m})
    check = sp.diff(z_m, S).subs({S: s0, T: t0})
    stem = (
        f"Let $z=f(x(s,t),y(s,t))$ with all functions differentiable. At $(s,t)=({s0},{t0})$, "
        f"$x={a}$, $y={b}$, $f_x({a},{b})={fx}$, $f_y({a},{b})={fy}$, and the partial derivatives "
        f"of $x$ and $y$ are:\n\n"
        f"|  | $\\partial/\\partial s$ | $\\partial/\\partial t$ |\n|---|---|---|\n"
        f"| $x$ | ${xs}$ | ${xt}$ |\n| $y$ | ${ys}$ | ${yt}$ |\n\n"
        f"Find $\\dfrac{{\\partial z}}{{\\partial s}}$ at $(s,t)=({s0},{t0})$."
    )
    return Q(
        stem=stem,
        answer=ans,
        distractors=[(wrong[0], "misread", "This is the partial derivative with respect to $t$, read from the wrong column of the table."),
                     (wrong[1], "formula", "The $s$-derivatives of $x$ and $y$ were attached to the wrong partials of $f$."),
                     (wrong[2], "concept", "Only the path through $x$ was counted; $z$ also depends on $s$ through $y$."),
                     (wrong[3], "sign", "The contribution through $y$ was subtracted instead of added.")],
        solution=[f"Chain rule: $\\dfrac{{\\partial z}}{{\\partial s}}=f_x\\dfrac{{\\partial x}}{{\\partial s}}+f_y\\dfrac{{\\partial y}}{{\\partial s}}$, using the $s$-column of the table.",
                  f"Substituting, $\\dfrac{{\\partial z}}{{\\partial s}}=({fx})({xs})+({fy})({ys})$ at $(s,t)=({s0},{t0})$.",
                  f"$\\dfrac{{\\partial z}}{{\\partial s}}={tex(ans)}$."],
        idea="For a partial derivative, freeze the other variable and apply the one-variable chain rule along each path, reading the correct column of the table.",
        hints=["Treat $t$ as a constant and differentiate through both $x$ and $y$.",
               "Check which column of the table belongs to the variable you differentiate by."],
        check=check)


@family("muse_partials.contour_spacing_directional", ["directional", "gradient"], 4, "diagram", 210,
        "Directional derivative estimated from contour crossings")
def contour_spacing_directional(rng):
    while True:
        a, b = rng.randint(-3, 3), rng.randint(-3, 3)
        fx, fy = nz(rng, -5, 5), nz(rng, -5, 5)
        v = rng.choice(_DIRS)
        u = _unit(v)
        delta = sp.Rational(abs(fx * fy), 10)       # label step to next contour
        dx = delta / fx                             # crossing offset, horizontal line
        dy = delta / fy                             # crossing offset, vertical line
        ans = fx * u[0] + fy * u[1]
        wrong = [fy * u[0] + fx * u[1],
                 sp.Rational(1, fx) * u[0] + sp.Rational(1, fy) * u[1],
                 fx * v[0] + fy * v[1], -ans]
        if _distinct([ans, *wrong]):
            break
    c = rng.randint(-4, 8)
    # Check: central finite difference, along the unit direction, of the
    # locally linear model that produces exactly these contour crossings.
    h = sp.Rational(1, 10)

    def model(X, Y):
        return c + fx * (X - a) + fy * (Y - b)

    check = (model(a + h * u[0], b + h * u[1]) - model(a - h * u[0], b - h * u[1])) / (2 * h)
    stem = (
        f"A contour map of a differentiable function $f$ shows the contour $f={c}$ passing through "
        f"$P({a},{b})$. The next labelled contour, $f={_dec(c + delta)}$, crosses the horizontal line "
        f"$y={b}$ at $x={_dec(a + dx)}$ and crosses the vertical line $x={a}$ at $y={_dec(b + dy)}$. "
        f"Treating $f$ as locally linear near $P$, estimate the directional derivative of $f$ at $P$ "
        f"in the direction of the vector ${vec(v)}$."
    )
    return Q(
        stem=stem,
        answer=ans,
        distractors=[(wrong[0], "misread", "The estimates of $f_x$ and $f_y$ from the two crossings were swapped."),
                     (wrong[1], "formula", "Each partial was estimated as spacing over label step instead of label step over spacing."),
                     (wrong[2], "formula", "The direction vector was never normalised to a unit vector."),
                     (wrong[3], "sign", "This is the rate in the opposite direction to the one requested.")],
        solution=[f"Along $y={b}$, $f$ rises by ${_dec(delta)}$ over a run of ${_dec(dx)}$, so $f_x(P)\\approx\\dfrac{{{_dec(delta)}}}{{{_dec(dx)}}}={fx}$. Along $x={a}$, $f_y(P)\\approx\\dfrac{{{_dec(delta)}}}{{{_dec(dy)}}}={fy}$.",
                  f"The unit vector in the direction ${vec(v)}$ is $\\mathbf u={vec(u)}$, so $D_{{\\mathbf u}}f(P)\\approx\\langle {fx},{fy}\\rangle\\cdot{vec(u)}$.",
                  f"The estimate is ${tex(ans)}$."],
        idea="Where contours cross a horizontal or vertical line, label step over signed spacing estimates the corresponding partial derivative.",
        hints=["Estimate $f_x$ and $f_y$ separately from the two crossings, watching the signs of the offsets.",
               "Normalise the direction before taking the dot product."],
        check=check)


@family("muse_partials.linear_approx_reverse_partial", ["linear-approx", "gradient"], 4, "reverse", 180,
        "Recover a partial from a linear approximation value")
def linear_approx_reverse_partial(rng):
    while True:
        a, b = rng.randint(-3, 3), rng.randint(-3, 3)
        f0 = nz(rng, -6, 9)
        fx, fy = nz(rng, -6, 6), nz(rng, -6, 6)
        dx = rng.choice([sp.Rational(k, 10) for k in (-3, -2, -1, 1, 2, 3)])
        dy = rng.choice([sp.Rational(k, 10) for k in (-3, -2, -1, 1, 2, 3)])
        Lval = f0 + fx * dx + fy * dy
        ans = sp.Integer(fy)
        wrong = [(Lval - f0) / dy, (Lval - f0 + fx * dx) / dy,
                 (Lval - f0 - fx * dx) / dx, (Lval - fx * dx) / dy]
        if _distinct([ans, *wrong]):
            break
    # Check: put an unknown coefficient for the y-term into the tangent
    # plane equation and solve for the coefficient matching the stated value.
    K = sp.symbols("K")
    plane_at_target = f0 + fx * dx + K * dy
    check = sp.solve(sp.Eq(plane_at_target, Lval), K)[0]
    stem = (
        f"The linear approximation to a differentiable function $f$ at $({a},{b})$ satisfies "
        f"$f({a},{b})={f0}$, $f_x({a},{b})={fx}$, and it gives the estimate "
        f"$L({_dec(a + dx)},{_dec(b + dy)})={_dec(Lval)}$. Find $f_y({a},{b})$."
    )
    return Q(
        stem=stem,
        answer=ans,
        distractors=[(wrong[0], "concept", "The whole change was blamed on the $y$-displacement, ignoring the known $x$-contribution."),
                     (wrong[1], "algebra", "The known $x$-contribution was added instead of subtracted when isolating the unknown."),
                     (wrong[2], "formula", "After subtracting, the result was divided by the $x$-displacement instead of the $y$-displacement."),
                     (wrong[3], "formula", "The starting value $f(a,b)$ was left out of the linear approximation equation.")],
        solution=[f"The linearisation is $L(x,y)={f0}+({fx})(x-{a})+f_y({a},{b})(y-{b})$.",
                  f"At the target point the displacements are $\\Delta x={_dec(dx)}$ and $\\Delta y={_dec(dy)}$, so ${_dec(Lval)}={f0}+({fx})({_dec(dx)})+f_y({a},{b})({_dec(dy)})$.",
                  f"Solving, $f_y({a},{b})={tex(ans)}$."],
        idea="A linear approximation value is one linear equation; with the starting value and one partial known, the other partial can be recovered.",
        hints=["Write the linearisation with $f_y$ as an unknown symbol.",
               "Subtract the starting value and the known contribution before dividing."],
        check=check)
