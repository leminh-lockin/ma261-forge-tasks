"""Line integrals: domain holes, orientation, method choice, circulation vs flux."""
import math

import sympy as sp

from gen.core import Q, family, nz, tex, vec

X, Y = sp.symbols("x y")


def _distinct(vals):
    nums = [float(sp.N(v)) for v in vals]
    return all(abs(nums[i] - nums[j]) > 1e-8
               for i in range(len(nums)) for j in range(i))


def _periodic(g, period=2 * math.pi, n=720):
    """Trapezoid rule over one full period (spectrally accurate for smooth g)."""
    return period / n * sum(g(period * i / n) for i in range(n))


def _simpson(g, a, b, n=240):
    h = (b - a) / n
    total = g(a) + g(b)
    for i in range(1, n):
        total += (4 if i % 2 else 2) * g(a + i * h)
    return total * h / 3


def _segment(P, Qf, A, B, mode="circ"):
    """Numeric line integral along segment A->B; mode 'circ' or outward 'flux'
    (outward assumes the polygon is traversed counterclockwise)."""
    dx, dy = B[0] - A[0], B[1] - A[1]

    def g(t):
        x, y = A[0] + dx * t, A[1] + dy * t
        if mode == "circ":
            return P(x, y) * dx + Qf(x, y) * dy
        return P(x, y) * dy - Qf(x, y) * dx

    return _simpson(g, 0.0, 1.0, 120)


def _polygon(P, Qf, corners, mode="circ"):
    return sum(_segment(P, Qf, corners[i], corners[(i + 1) % len(corners)], mode)
               for i in range(len(corners)))


@family("muse_line_integrals.hole_enclosed", ["greens-circulation", "conservative-test"],
        4, "invalid-use", 180, "Circulation around a hole in the domain")
def hole_enclosed(rng):
    while True:
        a = nz(rng, -4, 4)
        R = rng.randint(2, 5)
        s = rng.choice([1, -1])
        ans = s * 2 * sp.pi * a
        wrong = [sp.Integer(0), -ans, s * 2 * sp.pi * a * R ** 2, s * sp.pi * a]
        if _distinct([ans, *wrong]):
            break
    orient = "counterclockwise" if s > 0 else "clockwise"
    P, Qf = -a * Y / (X ** 2 + Y ** 2), a * X / (X ** 2 + Y ** 2)

    def check():
        def g(t):
            x, y = R * math.cos(t), s * R * math.sin(t)
            dx, dy = -R * math.sin(t), s * R * math.cos(t)
            return (-a * y / (x * x + y * y)) * dx + (a * x / (x * x + y * y)) * dy
        return _periodic(g)

    return Q(
        stem=(fr"Let $F(x,y)={vec([P, Qf])}$, defined on the plane with the origin removed. "
              fr"$C$ is the circle of radius ${R}$ centered at the origin, traversed {orient}. "
              fr"Compute $\oint_C F\cdot dr$."),
        answer=ans,
        distractors=[(wrong[0], "theorem", "Green's theorem on the disk seems to give zero, but the field is undefined at the origin inside."),
                     (wrong[1], "orientation", "This is the value for the opposite direction of traversal."),
                     (wrong[2], "formula", "This drops the denominator, as if the field were a plain rotation field."),
                     (wrong[3], "calculation", "This counts only half a turn of angle around the origin.")],
        solution=[r"The curl $Q_x-P_y$ is $0$ wherever $F$ is defined, but Green's theorem on the disk is invalid: $F$ is undefined at the origin inside $C$.",
                  fr"Parametrize $C$ in the given direction; then $F(r(t))\cdot r'(t)={tex(s * a)}$, a constant, for $0\le t\le 2\pi$.",
                  fr"Hence $\oint_C F\cdot dr=\int_0^{{2\pi}}{tex(s * a)}\,dt={tex(ans)}$."],
        idea="Zero curl does not force zero circulation when the domain has a hole inside the loop. Parametrize, or deform the loop, instead of applying Green's theorem across the singularity.",
        hints=["Where is this field undefined, and is that point inside the loop?",
               "Try parametrizing the circle directly; the integrand simplifies a lot."],
        check=check)


@family("muse_line_integrals.hole_not_enclosed", ["greens-circulation", "conservative-test"],
        4, "theorem-choice", 180, "A loop that misses the hole")
def hole_not_enclosed(rng):
    while True:
        a = nz(rng, -4, 4)
        R = rng.randint(2, 3)
        d = R + rng.randint(2, 4)
        s = rng.choice([1, -1])
        ans = sp.Integer(0)
        wrong = [s * 2 * sp.pi * a, -s * 2 * sp.pi * a, s * sp.pi * a,
                 s * 2 * sp.pi * a * R ** 2]
        if _distinct([ans, *wrong]):
            break
    orient = "counterclockwise" if s > 0 else "clockwise"
    P, Qf = -a * Y / (X ** 2 + Y ** 2), a * X / (X ** 2 + Y ** 2)

    def check():
        def g(t):
            x, y = d + R * math.cos(t), s * R * math.sin(t)
            dx, dy = -R * math.sin(t), s * R * math.cos(t)
            return (-a * y / (x * x + y * y)) * dx + (a * x / (x * x + y * y)) * dy
        return _periodic(g)

    return Q(
        stem=(fr"Let $F(x,y)={vec([P, Qf])}$, defined on the plane with the origin removed. "
              fr"$C$ is the circle of radius ${R}$ centered at $({d},0)$, traversed {orient}. "
              fr"Compute $\oint_C F\cdot dr$."),
        answer=ans,
        distractors=[(wrong[0], "concept", "This is the value when the loop encloses the origin, which this loop does not."),
                     (wrong[1], "orientation", "This assumes the origin is enclosed and also reverses the direction."),
                     (wrong[2], "calculation", "This treats the loop as sweeping half a turn of angle about the origin."),
                     (wrong[3], "formula", "This drops the denominator and uses the curl of a plain rotation field.")],
        solution=[fr"The disk bounded by $C$ stays at distance at least ${d - R}$ from the origin, so $F$ is smooth on the whole disk.",
                  r"There $Q_x-P_y=0$, so Green's theorem applies legitimately.",
                  fr"Hence $\oint_C F\cdot dr=\iint_D 0\,dA={tex(ans)}$."],
        idea="What matters is whether the singularity lies inside the loop. If the enclosed disk avoids the hole, Green's theorem is valid and zero curl gives zero circulation.",
        hints=["Compare the center's distance from the origin with the radius.",
               "Is the field smooth on the entire disk bounded by the curve?"],
        check=check)


@family("muse_line_integrals.annulus_boundary", ["greens-circulation"],
        4, "region", 200, "Positively oriented boundary of an annulus")
def annulus_boundary(rng):
    while True:
        b = nz(rng, -3, 3)
        g = rng.randint(-2, 2)
        r = rng.randint(1, 2)
        R = r + rng.randint(1, 3)
        ans = 2 * b * sp.pi * (R ** 2 - r ** 2)
        wrong = [2 * b * sp.pi * (R ** 2 + r ** 2), 2 * b * sp.pi * R ** 2,
                 -ans, b * sp.pi * (R ** 2 - r ** 2)]
        if _distinct([ans, *wrong]):
            break
    P, Qf = -b * Y + g * X, b * X + g * Y

    def check():
        total = 0.0
        for rho, s in ((R, 1), (r, -1)):  # outer CCW, inner CW
            def integrand(t, rho=rho, s=s):
                x, y = rho * math.cos(t), s * rho * math.sin(t)
                dx, dy = -rho * math.sin(t), s * rho * math.cos(t)
                return (-b * y + g * x) * dx + (b * x + g * y) * dy
            total += _periodic(integrand)
        return total

    return Q(
        stem=(fr"Let $F(x,y)={vec([P, Qf])}$ and let $D$ be the annulus "
              fr"${r}\le\sqrt{{x^2+y^2}}\le{R}$. The boundary of $D$ is positively oriented: "
              fr"the outer circle counterclockwise and the inner circle clockwise. "
              fr"Compute the total $\oint_{{\partial D}} F\cdot dr$."),
        answer=ans,
        distractors=[(wrong[0], "orientation", "This adds the inner circle as if it were also traversed counterclockwise."),
                     (wrong[1], "region", "This ignores the hole and uses the full outer disk."),
                     (wrong[2], "orientation", "This reverses the orientation of the whole boundary."),
                     (wrong[3], "calculation", "This uses half the correct curl, missing one of the two contributions.")],
        solution=[fr"Here $Q_x-P_y={tex(2 * b)}$, a constant.",
                  fr"By Green's theorem the boundary integral equals ${tex(2 * b)}$ times the area of the annulus, $\pi({R}^2-{r}^2)$.",
                  fr"So $\oint_{{\partial D}} F\cdot dr={tex(ans)}$."],
        idea="For a region with a hole, positive orientation means the inner boundary runs clockwise, so the region stays on the left. Green's theorem then subtracts the hole's area.",
        hints=["What is the curl of this field?",
               "The area involved is the annulus, not the outer disk."],
        check=check)


@family("muse_line_integrals.flux_not_circulation", ["greens-flux", "greens-circulation"],
        3, "compute", 150, "Outward flux versus circulation")
def flux_not_circulation(rng):
    while True:
        a = nz(rng, -3, 3)
        b = nz(rng, -3, 3)
        R = rng.randint(3, 5)
        ans = 2 * a * sp.pi * R ** 2
        wrong = [2 * b * sp.pi * R ** 2, -ans, a * sp.pi * R ** 2, 2 * a * sp.pi * R]
        if _distinct([ans, *wrong]):
            break
    P, Qf = a * X - b * Y, b * X + a * Y

    def check():
        def g(t):
            x, y = R * math.cos(t), R * math.sin(t)
            nx, ny = math.cos(t), math.sin(t)  # outward unit normal, ds = R dt
            return ((a * x - b * y) * nx + (b * x + a * y) * ny) * R
        return _periodic(g)

    return Q(
        stem=(fr"Let $F(x,y)={vec([P, Qf])}$ and let $C$ be the circle of radius ${R}$ "
              fr"centered at the origin, with $n$ the outward unit normal. "
              fr"Compute the outward flux $\oint_C F\cdot n\,ds$."),
        answer=ans,
        distractors=[(wrong[0], "concept", "This is the circulation around the circle, which uses the curl instead of the divergence."),
                     (wrong[1], "orientation", "This uses the inward normal instead of the outward one."),
                     (wrong[2], "calculation", "This uses half the divergence, counting only one component's derivative."),
                     (wrong[3], "formula", "This multiplies by the circumference instead of the enclosed area.")],
        solution=[fr"Flux calls for the divergence: $P_x+Q_y={tex(2 * a)}$.",
                  fr"By the flux form of Green's theorem, the flux is ${tex(2 * a)}$ times the disk area $\pi\cdot{R}^2$.",
                  fr"Hence $\oint_C F\cdot n\,ds={tex(ans)}$."],
        idea="Circulation pairs with curl and the tangent; flux pairs with divergence and the normal. The rotational part of a field contributes nothing to flux.",
        hints=["Which derivative combination belongs to flux, and which to circulation?",
               "Separate the field into its radial and rotational parts."],
        check=check)


@family("muse_line_integrals.ftli_endpoints", ["ftli", "work-integrals", "conservative-test"],
        3, "compute", 180, "Work from endpoints only")
def ftli_endpoints(rng):
    while True:
        a, b, c = nz(rng, -3, 3), nz(rng, -3, 3), nz(rng, -3, 3)
        A = (rng.randint(-2, 2), rng.randint(-2, 2))
        B = (rng.randint(-2, 2), rng.randint(-2, 2))
        if A == B:
            continue
        f = lambda x, y: a * x ** 2 * y + b * x * y ** 2 + c * x
        fA, fB = f(*A), f(*B)
        ans = sp.Integer(fB - fA)
        wrong = [sp.Integer(fA - fB), sp.Integer(fB + fA),
                 sp.Integer(fB), sp.Integer(-fA)]
        if ans != 0 and _distinct([ans, *wrong]):
            break
    P = 2 * a * X * Y + b * Y ** 2 + c
    Qf = a * X ** 2 + 2 * b * X * Y
    pot = a * X ** 2 * Y + b * X * Y ** 2 + c * X

    def check():
        # Numeric work along the straight segment A->B, a different path.
        return _segment(lambda x, y: 2 * a * x * y + b * y ** 2 + c,
                        lambda x, y: a * x ** 2 + 2 * b * x * y,
                        (float(A[0]), float(A[1])), (float(B[0]), float(B[1])))

    return Q(
        stem=(fr"Let $F(x,y)={vec([P, Qf])}$ on the whole plane, and let $C$ be a smooth "
              fr"curve from $A({A[0]},{A[1]})$ to $B({B[0]},{B[1]})$ that winds around "
              fr"several times on the way. Compute $\int_C F\cdot dr$."),
        answer=ans,
        distractors=[(wrong[0], "orientation", "This subtracts the potential values in the wrong order, as if going from B to A."),
                     (wrong[1], "formula", "This adds the endpoint potential values instead of subtracting them."),
                     (wrong[2], "formula", "This keeps only the final potential value and forgets the initial one."),
                     (wrong[3], "misread", "This uses only the starting point, with a sign, and ignores the endpoint.")],
        solution=[fr"$F$ is a gradient field: $F=\nabla f$ for $f(x,y)={tex(pot)}$.",
                  fr"By the fundamental theorem for line integrals the winding is irrelevant; only endpoints matter: $f(B)-f(A)={tex(fB)}-({tex(fA)})$.",
                  fr"Hence $\int_C F\cdot dr={tex(ans)}$."],
        idea="Once a field is recognized as a gradient, the path is a distraction. The work is the potential difference between the endpoints, final minus initial.",
        hints=["Check whether the cross partials match, then hunt for a potential.",
               "For a gradient field, what besides the endpoints could matter?"],
        check=check)


@family("muse_line_integrals.find_k_conservative", ["conservative-test"],
        3, "reverse", 120, "Find the constant making a field conservative")
def find_k_conservative(rng):
    a = rng.choice([-4, -3, -2, 2, 3, 4, 5])
    c = rng.randint(-3, 3)
    d = rng.randint(-3, 3)
    ans = sp.Integer(a)
    wrong = [sp.Integer(2 * a), sp.Rational(a, 2), sp.Integer(-a), sp.Integer(0)]
    K = sp.symbols("k")
    P = a * X * Y ** 2 + c * Y
    Qf = K * X ** 2 * Y + c * X + d * Y ** 2

    def check():
        # Test every candidate value at concrete points: the right one kills the curl.
        for cand in [ans, *wrong]:
            curl = sp.diff(Qf.subs(K, cand), X) - sp.diff(P, Y)
            if all(curl.subs({X: px, Y: py}) == 0
                   for px, py in [(1, 2), (-2, 1), (3, -1)]):
                return cand
        return sp.Integer(999)

    return Q(
        stem=(fr"For which constant $k$ is $F(x,y)={vec([P, Qf])}$ conservative "
              fr"on the whole plane?"),
        answer=ans,
        distractors=[(wrong[0], "algebra", "This matches coefficients before differentiating, forgetting the factor from the power rule."),
                     (wrong[1], "algebra", "This applies the power-rule factor on the wrong side of the equation."),
                     (wrong[2], "sign", "This comes from setting the cross partials equal with a sign error."),
                     (wrong[3], "concept", "This deletes the mixed term instead of matching the cross partials.")],
        solution=[fr"$P_y={tex(sp.diff(P, Y))}$ and $Q_x={tex(sp.diff(Qf, X))}$.",
                  r"On the whole plane, conservativeness is equivalent to $P_y=Q_x$ for all $x$ and $y$, which forces the coefficients of $xy$ to agree.",
                  fr"Hence $k={tex(ans)}$."],
        idea="Matching cross partials is an identity in x and y, not an equation at one point. Compare the coefficients of each monomial after differentiating.",
        hints=["Differentiate first, then compare; do not compare the original terms.",
               "The equality must hold for every x and y simultaneously."],
        check=check)


@family("muse_line_integrals.rectangle_green", ["greens-circulation", "greens-flux"],
        3, "compute", 180, "Circulation around a rectangle")
def rectangle_green(rng):
    while True:
        a, b = nz(rng, -3, 3), nz(rng, -3, 3)
        w, h = rng.randint(2, 4), rng.randint(1, 3)
        s = rng.choice([1, -1])
        core = b * w ** 2 * h - a * w * h ** 2
        ans = sp.Integer(s * core)
        wrong = [sp.Integer(-s * core), sp.Integer(0),
                 sp.Integer(s * (b * h ** 2 * w - a * h * w ** 2)),
                 sp.Rational(s * core, 2)]
        if core != 0 and _distinct([ans, *wrong]):
            break
    orient = "counterclockwise" if s > 0 else "clockwise"
    P, Qf = a * Y ** 2, b * X ** 2

    def check():
        corners = [(0.0, 0.0), (float(w), 0.0), (float(w), float(h)), (0.0, float(h))]
        if s < 0:
            corners = corners[::-1]
        return _polygon(lambda x, y: a * y ** 2, lambda x, y: b * x ** 2, corners)

    return Q(
        stem=(fr"Let $F(x,y)={vec([P, Qf])}$ and let $C$ be the boundary of the rectangle "
              fr"$0\le x\le{w}$, $0\le y\le{h}$, traversed {orient}. "
              fr"Compute $\oint_C F\cdot dr$."),
        answer=ans,
        distractors=[(wrong[0], "orientation", "This is the value for the opposite direction around the rectangle."),
                     (wrong[1], "concept", "This is the outward flux, since the divergence vanishes; circulation is different."),
                     (wrong[2], "region", "This swaps the width and height when integrating the curl."),
                     (wrong[3], "calculation", "This loses the factor of two when differentiating the squared terms.")],
        solution=[fr"The curl is $Q_x-P_y={tex(2 * b * X - 2 * a * Y)}$.",
                  fr"Green's theorem (with the given orientation) gives the sign ${tex(s)}$ times "
                  fr"$\int_0^{{{w}}}\int_0^{{{h}}}({tex(2 * b * X - 2 * a * Y)})\,dy\,dx$.",
                  fr"Evaluating, $\oint_C F\cdot dr={tex(ans)}$."],
        idea="A closed loop with a polynomial field is usually faster through Green's theorem than edge by edge, but the traversal direction fixes the sign.",
        hints=["Closed loop plus polynomial field: which theorem converts this to a double integral?",
               "Track the orientation sign separately from the double integral."],
        check=check)


@family("muse_line_integrals.semicircle_flux", ["greens-flux", "work-integrals"],
        4, "sign-orientation", 200, "Flux across an open semicircle")
def semicircle_flux(rng):
    while True:
        a, b = rng.randint(1, 5), rng.randint(1, 5)
        R = rng.randint(2, 4)
        ans = (a + b) * sp.pi * R ** 2 / 2
        wrong = [sp.Integer(0), -ans, (a + b) * sp.pi * R ** 2,
                 (a - b) * sp.pi * R ** 2 / 2]
        if a != b and _distinct([ans, *wrong]):
            break
    P, Qf = a * X, b * Y

    def check():
        def g(t):
            x, y = R * math.cos(t), R * math.sin(t)
            return (a * x * math.cos(t) + b * y * math.sin(t)) * R
        return _periodic(g, period=math.pi)  # integrand has period pi

    return Q(
        stem=(fr"Let $F(x,y)={vec([P, Qf])}$. Let $C$ be the upper semicircle of radius ${R}$ "
              fr"centered at the origin, from $({R},0)$ to $(-{R},0)$, and let $n$ be the unit "
              fr"normal pointing away from the origin. Compute $\int_C F\cdot n\,ds$."),
        answer=ans,
        distractors=[(wrong[0], "concept", "This is the tangential (circulation-type) integral along the arc, not the normal flux."),
                     (wrong[1], "orientation", "This uses the normal pointing toward the origin instead of away from it."),
                     (wrong[2], "region", "This is the flux through the full circle, doubling the semicircle."),
                     (wrong[3], "sign", "This subtracts the two components' contributions instead of adding them.")],
        solution=[fr"Parametrize by angle: $r(\theta)=\langle {R}\cos\theta,{R}\sin\theta\rangle$, "
                  fr"$0\le\theta\le\pi$, with $n=\langle\cos\theta,\sin\theta\rangle$ and $ds={R}\,d\theta$.",
                  fr"Then $F\cdot n\,ds={R ** 2}({a}\cos^2\theta+{b}\sin^2\theta)\,d\theta$, and each squared trig term integrates to $\pi/2$ on $[0,\pi]$.",
                  fr"Hence $\int_C F\cdot n\,ds={tex(ans)}$."],
        idea="Flux across an open curve is not a closed-loop theorem problem until you close the curve. Here the radial normal makes direct parametrization clean.",
        hints=["Write the outward normal and arc length element in terms of the angle.",
               "What are the integrals of the squared sine and cosine over a half period?"],
        check=check)


@family("muse_line_integrals.parabola_work", ["work-integrals", "conservative-test"],
        3, "compute", 150, "Work along a parabola, path matters")
def parabola_work(rng):
    while True:
        a, b = nz(rng, -4, 4), nz(rng, -4, 4)
        m = rng.randint(1, 2)
        ans = sp.Rational((a + 2 * b) * m ** 3, 3)
        wrong = [sp.Rational((a + b) * m ** 3, 2), -ans,
                 sp.Rational(a * m ** 3, 3), sp.Rational(2 * b * m ** 3, 3)]
        if a != b and _distinct([ans, *wrong]):
            break
    P, Qf = a * Y, b * X

    def check():
        def g(t):
            x, y = t, t * t
            return a * y * 1.0 + b * x * (2 * t)  # F(r(t)) dot r'(t)
        return _simpson(g, 0.0, float(m))

    return Q(
        stem=(fr"Let $F(x,y)={vec([P, Qf])}$ and let $C$ be the parabola $y=x^2$ from "
              fr"$(0,0)$ to $({m},{m ** 2})$. Compute the work $\int_C F\cdot dr$."),
        answer=ans,
        distractors=[(wrong[0], "concept", "This is the work along the straight segment, wrongly assuming path independence."),
                     (wrong[1], "orientation", "This traverses the parabola from the endpoint back to the origin."),
                     (wrong[2], "formula", r"This keeps only the $P\,dx$ part and drops the $Q\,dy$ part."),
                     (wrong[3], "formula", r"This keeps only the $Q\,dy$ part and drops the $P\,dx$ part.")],
        solution=[fr"First note $P_y={tex(a)}\ne{tex(b)}=Q_x$, so the field is not conservative and the actual path matters.",
                  fr"Parametrize $r(t)=\langle t,t^2\rangle$, $0\le t\le{m}$; then $F(r(t))\cdot r'(t)=({tex(a + 2 * b)})t^2$.",
                  fr"Hence $\int_C F\cdot dr=\int_0^{{{m}}}({tex(a + 2 * b)})t^2\,dt={tex(ans)}$."],
        idea="When cross partials disagree, endpoints alone do not determine the work. Parametrize the given path and dot the field with the velocity.",
        hints=["Check the cross partials before assuming the path is irrelevant.",
               "Parametrize the parabola by x itself."],
        check=check)


@family("muse_line_integrals.curl_zero_not_conservative",
        ["conservative-test", "greens-circulation"],
        5, "invalid-use", 150, "Zero curl on a domain with a hole")
def curl_zero_not_conservative(rng):
    a = nz(rng, -3, 3)
    R = rng.randint(1, 3)
    s = rng.choice([1, -1])
    orient = "counterclockwise" if s > 0 else "clockwise"
    P, Qf = -a * Y / (X ** 2 + Y ** 2), a * X / (X ** 2 + Y ** 2)
    val = s * 2 * sp.pi * a
    options = [
        fr"$P_y=Q_x$ at every point of $D$, yet $F$ is not conservative on $D$; the circulation around $C$ is ${tex(val)}$.",
        r"$P_y=Q_x$ on $D$, so $F$ must be conservative on $D$ and the circulation around $C$ is $0$.",
        fr"$F$ is conservative on $D$ with potential $f(x,y)={tex(a)}\arctan(y/x)$, defined at every point of $D$.",
        r"Green's theorem applied to the disk bounded by $C$ shows the circulation is $0$, since the curl vanishes wherever $F$ is defined.",
        r"$F$ is not conservative because $P_y\ne Q_x$ at some point of $D$.",
    ]

    def check():
        curl = sp.diff(Qf, X) - sp.diff(P, Y)
        pts = [(1, 0), (0, 2), (-1, 1), (2, -3)]
        curl_zero = all(abs(float(curl.subs({X: px, Y: py}))) < 1e-12 for px, py in pts)
        curl_nonzero = not curl_zero

        def g(t):
            x, y = R * math.cos(t), s * R * math.sin(t)
            dx, dy = -R * math.sin(t), s * R * math.cos(t)
            return (-a * y / (x * x + y * y)) * dx + (a * x / (x * x + y * y)) * dy
        circ = _periodic(g)
        circ_is_val = abs(circ - float(sp.N(val))) < 1e-9 and abs(circ) > 0.1
        circ_zero = abs(circ) < 1e-9
        # Is the proposed potential defined at every point of D? Test (0,1), which is in D.
        try:
            math.atan(1.0 / 0.0)
            potential_defined = True
        except ZeroDivisionError:
            potential_defined = False
        # Is F defined at the origin, as Green's theorem on the disk would need?
        try:
            _ = -a * 0.0 / (0.0 * 0.0 + 0.0 * 0.0)
            defined_at_origin = True
        except ZeroDivisionError:
            defined_at_origin = False
        return [curl_zero and circ_is_val,
                curl_zero and circ_zero,
                potential_defined,
                defined_at_origin and circ_zero,
                curl_nonzero]

    return Q(
        stem=(fr"Let $F(x,y)=\langle P,Q\rangle={vec([P, Qf])}$ on the domain $D$ consisting of "
              fr"the plane with the origin removed, and let $C$ be the circle of radius ${R}$ "
              fr"centered at the origin, traversed {orient}. Which statement is true?"),
        answer=options[0],
        distractors=[(options[1], "theorem", "Equal cross partials imply conservative only on a simply connected domain, which D is not."),
                     (options[2], "concept", "The arctangent formula breaks down where x is zero and cannot be one potential on all of D."),
                     (options[3], "theorem", "The disk contains the origin, where the field is undefined, so Green's theorem does not apply."),
                     (options[4], "calculation", "Direct differentiation shows the cross partials agree everywhere the field is defined.")],
        solution=[r"Direct differentiation gives $Q_x-P_y=0$ at every point of $D$.",
                  fr"But parametrizing $C$ gives circulation ${tex(val)}\ne0$, so $F$ cannot be conservative on $D$; the hole at the origin is the obstruction.",
                  options[0]],
        idea="The cross-partial test needs a simply connected domain. A hole can support nonzero circulation even when the curl vanishes everywhere the field exists.",
        hints=["Compute the curl, then separately compute the circulation around the circle.",
               "What hypothesis of the conservative test does this domain fail?"],
        check=check)


@family("muse_line_integrals.circulation_flux_pairing",
        ["greens-circulation", "greens-flux"],
        4, "theorem-choice", 120, "Which double integral goes with which line integral")
def circulation_flux_pairing(rng):
    p, q = rng.choice([("P", "Q"), ("M", "N"), ("u", "v")])
    region = rng.choice(["a disk", "a rectangle", "a triangle"])
    letter = rng.choice(["F", "G", "H"])
    circ = lambda expr: fr"$\oint_C {letter}\cdot dr=\iint_D ({expr})\,dA$"
    flux = lambda expr: fr"$\oint_C {letter}\cdot n\,ds=\iint_D ({expr})\,dA$"
    options = [
        circ(fr"{q}_x-{p}_y") + " and " + flux(fr"{p}_x+{q}_y"),
        circ(fr"{p}_x+{q}_y") + " and " + flux(fr"{q}_x-{p}_y"),
        circ(fr"{p}_y-{q}_x") + " and " + flux(fr"{p}_x+{q}_y"),
        circ(fr"{q}_x-{p}_y") + " and " + flux(fr"-{p}_x-{q}_y"),
        circ(fr"{q}_x+{p}_y") + " and " + flux(fr"{p}_x-{q}_y"),
    ]
    # Integrands claimed by each option, as functions of the derivative values.
    claims = [
        (lambda d: d["Qx"] - d["Py"], lambda d: d["Px"] + d["Qy"]),
        (lambda d: d["Px"] + d["Qy"], lambda d: d["Qx"] - d["Py"]),
        (lambda d: d["Py"] - d["Qx"], lambda d: d["Px"] + d["Qy"]),
        (lambda d: d["Qx"] - d["Py"], lambda d: -d["Px"] - d["Qy"]),
        (lambda d: d["Qx"] + d["Py"], lambda d: d["Px"] - d["Qy"]),
    ]

    def check():
        # Concrete test fields on the unit square, traversed CCW, n outward.
        fields = [
            (lambda x, y: -y, lambda x, y: x,
             lambda x, y: {"Px": 0.0, "Py": -1.0, "Qx": 1.0, "Qy": 0.0}),
            (lambda x, y: x, lambda x, y: y,
             lambda x, y: {"Px": 1.0, "Py": 0.0, "Qx": 0.0, "Qy": 1.0}),
            (lambda x, y: y, lambda x, y: 0.0,
             lambda x, y: {"Px": 0.0, "Py": 1.0, "Qx": 0.0, "Qy": 0.0}),
            (lambda x, y: 0.0, lambda x, y: x,
             lambda x, y: {"Px": 0.0, "Py": 0.0, "Qx": 1.0, "Qy": 0.0}),
            (lambda x, y: x * x, lambda x, y: y * y,
             lambda x, y: {"Px": 2 * x, "Py": 0.0, "Qx": 0.0, "Qy": 2 * y}),
        ]
        square = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]

        def double(integrand, derivs):
            n = 20
            total = 0.0
            for i in range(n + 1):
                for j in range(n + 1):
                    w = (0.5 if i in (0, n) else 1.0) * (0.5 if j in (0, n) else 1.0)
                    total += w * integrand(derivs(i / n, j / n))
            return total / (n * n)

        results = []
        for circ_claim, flux_claim in claims:
            ok = True
            for P, Qf, derivs in fields:
                if abs(double(circ_claim, derivs) - _polygon(P, Qf, square, "circ")) > 1e-6:
                    ok = False
                if abs(double(flux_claim, derivs) - _polygon(P, Qf, square, "flux")) > 1e-6:
                    ok = False
            results.append(ok)
        return results

    return Q(
        stem=(fr"Let ${letter}=\langle {p},{q}\rangle$ be smooth on a neighborhood of the region "
              fr"$D$, which is {region}, and let $C$ be its boundary traversed counterclockwise "
              fr"with outward unit normal $n$. Which pairing is correct?"),
        answer=options[0],
        distractors=[(options[1], "concept", "This swaps the roles of curl and divergence between circulation and flux."),
                     (options[2], "sign", "This reverses the curl, which corresponds to clockwise traversal."),
                     (options[3], "orientation", "This negates the flux, as if the normal pointed inward."),
                     (options[4], "formula", "This mixes the cross partials with the wrong signs in both formulas.")],
        solution=[r"Circulation measures tangential flow and pairs with the scalar curl.",
                  r"Outward flux measures normal flow and pairs with the divergence.",
                  options[0]],
        idea="Tangent goes with curl, normal goes with divergence. Keeping that pairing straight prevents the most common Green's theorem swap.",
        hints=["Test both formulas on a pure rotation field and a pure radial field.",
               "Which combination of derivatives is the divergence?"],
        check=check)


@family("muse_line_integrals.one_loop_zero", ["conservative-test", "ftli"],
        5, "counterexample", 150, "Zero circulation on one loop proves little")
def one_loop_zero(rng):
    R = rng.randint(1, 4)
    phrasing = rng.choice([
        "Which statement must be true?",
        "What can be concluded?",
        "Which conclusion is forced by this information alone?",
    ])
    options = [
        r"$F$ need not be conservative on the plane.",
        r"$F$ is conservative on the plane.",
        r"$Q_x-P_y=0$ at every point inside $C$.",
        r"$P_x+Q_y=0$ at every point inside $C$.",
        r"The work of $F$ is path independent between any two points of the plane.",
    ]

    def check():
        # Pool of fields all having zero circulation around this circle; a universal
        # claim survives only if it holds for every field in the pool.
        pool = [
            (lambda x, y: 0.0, lambda x, y: x * x,
             lambda x, y: (2 * x, 0.0)),          # (curl, divergence)
            (lambda x, y: x, lambda x, y: 0.0,
             lambda x, y: (0.0, 1.0)),
            (lambda x, y: 0.0, lambda x, y: y,
             lambda x, y: (0.0, 1.0)),
            (lambda x, y: y * y, lambda x, y: 0.0,
             lambda x, y: (-2 * y, 0.0)),
        ]
        square = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
        premise, square_circ, path_gap = [], [], []
        for P, Qf, _ in pool:
            def g(t, P=P, Qf=Qf):
                x, y = R * math.cos(t), R * math.sin(t)
                return P(x, y) * (-R * math.sin(t)) + Qf(x, y) * (R * math.cos(t))
            premise.append(abs(_periodic(g)) < 1e-8)
            square_circ.append(_polygon(P, Qf, square, "circ"))
            diag = _segment(P, Qf, (0.0, 0.0), (1.0, 1.0))
            broken = (_segment(P, Qf, (0.0, 0.0), (1.0, 0.0))
                      + _segment(P, Qf, (1.0, 0.0), (1.0, 1.0)))
            path_gap.append(abs(diag - broken))
        inside = [(0.3 * R, 0.2 * R), (-0.4 * R, 0.1 * R), (0.1 * R, -0.5 * R)]
        return [
            any(premise[i] and abs(square_circ[i]) > 0.1 for i in range(len(pool))),
            all(abs(square_circ[i]) < 1e-8 for i in range(len(pool)) if premise[i]),
            all(abs(pool[i][2](x, y)[0]) < 1e-12
                for i in range(len(pool)) if premise[i] for x, y in inside),
            all(abs(pool[i][2](x, y)[1]) < 1e-12
                for i in range(len(pool)) if premise[i] for x, y in inside),
            all(path_gap[i] < 1e-8 for i in range(len(pool)) if premise[i]),
        ]

    return Q(
        stem=(fr"A smooth field $F=\langle P,Q\rangle$ on the whole plane has "
              fr"$\oint_C F\cdot dr=0$ for the circle $C$ of radius ${R}$ centered at the "
              fr"origin, traversed counterclockwise. {phrasing}"),
        answer=options[0],
        distractors=[(options[1], "theorem", "Conservativeness requires zero circulation around every closed loop, not just one."),
                     (options[2], "concept", "Green's theorem only forces the total integral of the curl over the disk to vanish."),
                     (options[3], "concept", "Circulation involves the curl, not the divergence, so this says nothing about divergence."),
                     (options[4], "theorem", "Path independence is equivalent to conservativeness, which one loop cannot establish.")],
        solution=[r"Consider $F=\langle 0,x^2\rangle$: its curl is $2x$, whose integral over the disk is $0$ by symmetry, so the circulation around $C$ is $0$.",
                  r"Yet $P_y=0\ne2x=Q_x$, and the circulation around the unit square $[0,1]\times[0,1]$ is $1$, so this field is not conservative.",
                  options[0]],
        idea="One vanishing loop integral is one scalar condition; conservativeness is a condition on every loop. Symmetric cancellation can hide a nonzero curl.",
        hints=["Try to build a field whose curl is odd in x, so it cancels over a centered disk.",
               "What does Green's theorem actually say about the curl here: pointwise, or only in total?"],
        check=check)
