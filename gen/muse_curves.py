"""Reverse questions on curves and motion: deduce the motion from speed,
curvature or acceleration facts."""
import math
import sympy as sp
from gen.core import Q, family, tex, vec


def _distinct(vals):
    xs = [float(sp.N(v)) for v in vals]
    return all(abs(xs[i] - xs[j]) > 1e-9 * max(1.0, abs(xs[i]), abs(xs[j]))
               for i in range(len(xs)) for j in range(i))


def _bisect(f, lo, hi):
    flo = f(lo)
    for _ in range(80):
        mid = (lo + hi) / 2
        if flo * f(mid) <= 0:
            hi = mid
        else:
            lo, flo = mid, f(mid)
    return (lo + hi) / 2


def _simpson(f, a, b, n=60):
    h = (b - a) / n
    return h / 3 * (f(a) + f(b) + sum((4 if i % 2 else 2) * f(a + i * h) for i in range(1, n)))


@family("muse_curves.speed_from_normal_acceleration", ["motion", "curvature"], 3, "reverse", 90,
        "Speed from normal acceleration and curvature")
def speed_from_normal_acceleration(rng):
    while True:
        v = rng.randint(2, 8)
        a_t, a_n = rng.choice([(3, 4), (4, 3), (6, 8), (8, 6), (5, 12), (12, 5), (9, 12), (12, 9)])
        kappa = sp.Rational(a_n, v * v)
        if a_t == a_n or kappa == 1:
            continue
        ans = sp.Integer(v)
        wrong = [sp.Integer(v * v), sp.sqrt(a_n * kappa),
                 sp.sqrt(sp.sqrt(a_t ** 2 + a_n ** 2) / kappa), sp.sqrt(sp.Rational(a_t, 1) / kappa)]
        if _distinct([ans, *wrong]):
            break
    who = rng.choice(["A particle", "A drone", "A bead on a wire"])
    return Q(
        stem=rf"{who} moves along a curve. At one instant its tangential acceleration is $a_T={a_t}$, "
             rf"its normal acceleration is $a_N={a_n}$, and the curvature of the curve there is $\kappa={tex(kappa)}$. "
             rf"Find its speed $u$ at that instant.",
        answer=ans,
        distractors=[(wrong[0], "algebra", "This solves for the squared speed but forgets to take the square root."),
                     (wrong[1], "formula", "This multiplies by the curvature instead of dividing by it."),
                     (wrong[2], "concept", "This feeds the total acceleration magnitude into a formula that needs only the normal part."),
                     (wrong[3], "misread", "This uses the tangential acceleration where the normal acceleration belongs.")],
        solution=[rf"The normal component satisfies $a_N=\kappa u^2$, so ${a_n}={tex(kappa)}u^2$.",
                  rf"Hence $u^2={tex(sp.Rational(a_n, 1) / kappa)}$ and, since speed is positive, $u={tex(ans)}$."],
        idea="Curvature links the normal acceleration to the squared speed: a_N = kappa times speed squared. The tangential part is irrelevant here.",
        hints=["Which component of acceleration is tied to curvature?", r"Solve $a_N=\kappa u^2$ for the positive speed $u$."],
        check=lambda: _bisect(lambda x: float(kappa) * x * x - a_n, 0.0, float(v * v + a_n + 10)))


@family("muse_curves.accel_magnitude_from_speed_function", ["motion", "curvature", "vector-derivatives"], 4,
        "reverse", 150, "Acceleration magnitude from a speed function and curvature")
def accel_magnitude_from_speed_function(rng):
    t = sp.symbols("t")
    while True:
        t0 = rng.randint(1, 2)
        v0, radius, slope_mag = rng.choice([(6, 9, 3), (4, 2, 6), (6, 3, 5), (4, 4, 3),
                                            (8, 8, 6), (3, 3, 4), (8, 4, 12), (9, 9, 12)])
        slope = rng.choice([-1, 1]) * slope_mag
        b = v0 - slope * t0
        if b <= 0 or b == abs(slope):
            continue
        kappa = sp.Rational(1, radius)
        a_n = sp.Rational(v0 * v0, radius)
        ans = sp.sqrt(slope ** 2 + a_n ** 2)
        wrong = [abs(slope) + a_n, sp.sqrt(slope ** 2 + (kappa * v0) ** 2), a_n,
                 sp.sqrt(v0 ** 2 + a_n ** 2)]
        if _distinct([ans, *wrong]):
            break

    def check():
        # Realise the data on a circle of radius 1/kappa whose angle is chosen
        # so the speed is b + slope*t, then differentiate the position twice.
        theta = (b * t + slope * t ** 2 / 2) / radius
        r = sp.Matrix([radius * sp.cos(theta), radius * sp.sin(theta)])
        acc = r.diff(t, 2).subs(t, t0)
        return float(sp.N(sp.sqrt(acc.dot(acc))))

    return Q(
        stem=rf"A particle moves along a plane curve of constant curvature $\kappa={tex(kappa)}$. "
             rf"Its speed is $v(t)={tex(b + slope * t)}$ for $t$ near ${t0}$. "
             rf"Find the magnitude of its acceleration at $t={t0}$.",
        answer=ans,
        distractors=[(wrong[0], "formula", "This adds the tangential and normal components instead of combining them by Pythagoras."),
                     (wrong[1], "formula", "This uses a normal acceleration of kappa times speed instead of kappa times speed squared."),
                     (wrong[2], "concept", "This reports only the normal component and ignores the tangential component."),
                     (wrong[3], "misread", "This uses the speed itself as the tangential acceleration instead of its rate of change.")],
        solution=[rf"The tangential component is the rate of change of speed: $a_T=v'({t0})={slope}$, and the speed then is $v({t0})={v0}$.",
                  rf"The normal component is $a_N=\kappa v({t0})^2={tex(kappa)}\cdot{v0}^2={tex(a_n)}$.",
                  rf"Since the components are perpendicular, $\lVert\mathbf{{a}}\rVert=\sqrt{{a_T^2+a_N^2}}={tex(ans)}$."],
        idea="A speed function gives the tangential acceleration by differentiation, while curvature and speed give the normal part. Pythagoras combines the perpendicular components.",
        hints=["Differentiate the speed to get one component of acceleration.",
               "Curvature times squared speed gives the other component; then combine perpendicular parts."],
        check=check)


@family("muse_curves.time_from_distance_traveled", ["arc-length", "motion"], 3, "reverse", 120,
        "Time to travel a given distance at a given speed")
def time_from_distance_traveled(rng):
    t = sp.symbols("t")
    while True:
        b = rng.randint(1, 5)
        c = rng.randint(1, 4)
        big_t = rng.randint(2, 6)
        dist = b * big_t + sp.Rational(c * big_t ** 2, 2)
        ans = sp.Integer(big_t)
        wrong = [dist / (b + c * big_t), dist / b, sp.sqrt(2 * dist / c),
                 (-b + sp.sqrt(b ** 2 + 4 * c * dist)) / (2 * c)]
        if _distinct([ans, *wrong]):
            break
    who = rng.choice(["A particle", "A rover", "A cyclist on a curved track"])
    return Q(
        stem=rf"{who} moves along a curve with speed $v(t)={tex(b + c * t)}$ for $t\ge 0$. "
             rf"Starting at $t=0$, how long does it take to travel a distance of ${tex(dist)}$ along the curve?",
        answer=ans,
        distractors=[(wrong[0], "concept", "This divides the distance by the final speed, as if that speed had held throughout."),
                     (wrong[1], "concept", "This divides the distance by the initial speed, ignoring that the particle speeds up."),
                     (wrong[2], "algebra", "This drops the linear term of the distance equation when solving for the time."),
                     (wrong[3], "formula", "This comes from integrating the speed without the factor of one half on the quadratic term.")],
        solution=[rf"Distance travelled is the integral of speed: $\int_0^T {tex(b + c * t)}\,dt={tex(dist)}$.",
                  rf"This gives ${tex(sp.Rational(c, 2))}T^2+{b}T-{tex(dist)}=0$, whose positive root is $T={tex(ans)}$."],
        idea="Arc length travelled is the integral of speed over time. Given the distance, solve that integral equation for the elapsed time.",
        hints=["Distance along the curve is accumulated speed, not speed at one instant.",
               "Integrate the speed from the start to the unknown time and solve the resulting equation."],
        check=lambda: _bisect(lambda x: _simpson(lambda u: b + c * u, 0.0, x) - float(dist),
                               0.0, float(dist) / b + 1))


@family("muse_curves.initial_velocity_from_endpoints", ["motion", "vector-derivatives"], 4, "reverse", 150,
        "Initial velocity from two positions under constant acceleration")
def initial_velocity_from_endpoints(rng):
    while True:
        big_t = rng.randint(2, 4)
        acc = tuple(rng.choice([-4, -3, -2, -1, 1, 2, 3, 4]) for _ in range(2))
        r0 = tuple(rng.choice([-3, -2, -1, 1, 2, 3]) for _ in range(2))
        v0 = tuple(rng.randint(-5, 5) for _ in range(2))
        i = rng.randrange(2)
        r_t = tuple(r0[k] + v0[k] * big_t + sp.Rational(acc[k] * big_t ** 2, 2) for k in range(2))
        ans = sp.Integer(v0[i])
        wrong = [sp.Rational(r_t[i] - r0[i], big_t),
                 sp.Rational(r_t[i] - r0[i] - acc[i] * big_t ** 2, big_t),
                 sp.Rational(r_t[i] - r0[i] + sp.Rational(acc[i] * big_t ** 2, 2), big_t),
                 sp.Rational(r_t[i] - sp.Rational(acc[i] * big_t ** 2, 2), big_t)]
        if _distinct([ans, *wrong]):
            break
    comp = "x" if i == 0 else "y"

    def check():
        # Shooting: integrate the component ODE numerically (RK4) for two
        # trial initial velocities and interpolate to hit the target position.
        def simulate(u):
            r, vel, dt = float(r0[i]), u, big_t / 40
            for _ in range(40):
                k1 = (vel, float(acc[i]))
                k2 = (vel + dt / 2 * k1[1], float(acc[i]))
                k3 = (vel + dt / 2 * k2[1], float(acc[i]))
                k4 = (vel + dt * k3[1], float(acc[i]))
                r += dt / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0])
                vel += dt / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
            return r
        lo, hi = simulate(0.0), simulate(1.0)
        return (float(r_t[i]) - lo) / (hi - lo)

    return Q(
        stem=rf"A particle moves in the plane with constant acceleration $\mathbf{{a}}={vec(acc)}$. "
             rf"Its position satisfies $\mathbf{{r}}(0)={vec(r0)}$ and $\mathbf{{r}}({big_t})={vec(r_t)}$. "
             rf"Find the ${comp}$-component of its initial velocity $\mathbf{{v}}(0)$.",
        answer=ans,
        distractors=[(wrong[0], "concept", "This is the average velocity over the interval, not the initial velocity."),
                     (wrong[1], "formula", "This forgets the factor of one half in the acceleration term of the displacement."),
                     (wrong[2], "sign", "This moves the acceleration term to the wrong side, flipping its sign."),
                     (wrong[3], "misread", "This forgets to subtract the initial position when forming the displacement.")],
        solution=[rf"With constant acceleration, $\mathbf{{r}}(t)=\mathbf{{r}}(0)+t\mathbf{{v}}(0)+\frac12t^2\mathbf{{a}}$.",
                  rf"The ${comp}$-component at $t={big_t}$ gives ${tex(r_t[i])}={r0[i]}+{big_t}v_{{0{comp}}}+\frac12({acc[i]})({big_t})^2$.",
                  rf"Solving, the ${comp}$-component of $\mathbf{{v}}(0)$ is ${tex(ans)}$."],
        idea="Under constant acceleration the displacement splits into an initial-velocity part and a half-acceleration-times-time-squared part. Knowing both endpoints lets you solve backwards for the initial velocity.",
        hints=["Write the position as initial position plus velocity and acceleration contributions.",
               "Work with one component at a time and isolate the unknown initial component."],
        check=check)


@family("muse_curves.velocity_from_speed_and_direction", ["motion", "vector-derivatives"], 3, "reverse", 90,
        "Velocity component from speed and direction")
def velocity_from_speed_and_direction(rng):
    while True:
        p, q, h = rng.choice([(3, 4, 5), (5, 12, 13), (8, 15, 17)])
        if rng.random() < 0.5:
            p, q = q, p
        d = (rng.choice([-1, 1]) * p, rng.choice([-1, 1]) * q)
        speed = rng.randint(5, 20)
        i = rng.randrange(2)
        ans = sp.Rational(speed * d[i], h)
        wrong = [sp.Integer(speed * d[i]), sp.Rational(speed * d[i], h * h), -ans,
                 sp.Rational(speed * d[1 - i], h)]
        if _distinct([ans, *wrong]):
            break
    comp = "x" if i == 0 else "y"

    def check():
        theta = math.atan2(d[1], d[0])
        return speed * (math.cos(theta) if i == 0 else math.sin(theta))

    return Q(
        stem=rf"At one instant a particle has speed ${speed}$, and its velocity points in the same direction as "
             rf"the vector $\mathbf{{d}}={vec(d)}$. Find the ${comp}$-component of its velocity.",
        answer=ans,
        distractors=[(wrong[0], "formula", "This multiplies the speed by the direction vector without normalising it first."),
                     (wrong[1], "algebra", "This divides by the squared length of the direction vector, normalising twice."),
                     (wrong[2], "orientation", "This points opposite to the given direction, reversing the sign."),
                     (wrong[3], "misread", "This uses the other component of the direction vector.")],
        solution=[rf"The unit tangent is $\mathbf{{T}}=\mathbf{{d}}/\lVert\mathbf{{d}}\rVert={vec([sp.Rational(d[0], h), sp.Rational(d[1], h)])}$, since $\lVert\mathbf{{d}}\rVert={h}$.",
                  rf"Velocity is speed times unit tangent, so its ${comp}$-component is ${speed}\cdot{tex(sp.Rational(d[i], h))}={tex(ans)}$."],
        idea="Velocity is speed times the unit tangent vector. A direction vector must be normalised before the speed is attached to it.",
        hints=["Turn the direction vector into a unit vector first.", "Velocity equals speed times that unit vector, keeping the given orientation."],
        check=check)


@family("muse_curves.curvature_from_constant_speed", ["curvature", "motion"], 3, "reverse", 90,
        "Curvature from constant speed and acceleration magnitude")
def curvature_from_constant_speed(rng):
    t = sp.symbols("t")
    while True:
        c = rng.randint(2, 8)
        acc_mag = rng.randint(2, 12)
        ans = sp.Rational(acc_mag, c * c)
        wrong = [sp.Rational(acc_mag, c), sp.Rational(c * c, acc_mag), sp.Integer(acc_mag),
                 sp.Rational(c, acc_mag)]
        if _distinct([ans, *wrong]):
            break

    def check():
        # Realise the data by uniform circular motion and apply the curvature
        # formula to that explicit position function.
        radius = sp.Rational(c * c, acc_mag)
        w = sp.Rational(acc_mag, c)
        r = sp.Matrix([radius * sp.cos(w * t), radius * sp.sin(w * t)])
        vel = r.diff(t).subs(t, 0)
        acc = r.diff(t, 2).subs(t, 0)
        cross = vel[0] * acc[1] - vel[1] * acc[0]
        return sp.simplify(sp.Abs(cross) / (vel.dot(vel)) ** sp.Rational(3, 2))

    return Q(
        stem=rf"A particle moves along a curve at the constant speed ${c}$. At one instant the magnitude of "
             rf"its acceleration is ${acc_mag}$. Find the curvature of the curve at that instant.",
        answer=ans,
        distractors=[(wrong[0], "formula", "This divides by the speed once instead of by the squared speed."),
                     (wrong[1], "concept", "This is the radius of curvature, the reciprocal of the curvature."),
                     (wrong[2], "concept", "This just repeats the acceleration magnitude, ignoring the speed entirely."),
                     (wrong[3], "formula", "This inverts the roles of speed and acceleration in the curvature relation.")],
        solution=[r"Constant speed means the tangential acceleration is $a_T=0$, so the whole acceleration is normal: $a_N=" + str(acc_mag) + "$.",
                  rf"From $a_N=\kappa(\text{{speed}})^2$ we get $\kappa={acc_mag}/{c}^2={tex(ans)}$."],
        idea="At constant speed there is no tangential acceleration, so the full acceleration is the normal part, which equals curvature times squared speed.",
        hints=["What does constant speed say about the tangential component?",
               r"Use $a_N=\kappa(\text{speed})^2$ once you know which component the given magnitude is."],
        check=check)


@family("muse_curves.chord_from_curvature_and_arc", ["curvature", "arc-length"], 4, "reverse", 150,
        "Endpoint distance from constant curvature and arc length")
def chord_from_curvature_and_arc(rng):
    while True:
        radius = rng.randint(2, 9)
        theta = rng.choice([sp.pi / 3, sp.pi / 2, 2 * sp.pi / 3])
        kappa = sp.Rational(1, radius)
        arc = radius * theta
        ans = sp.simplify(2 * radius * sp.sin(theta / 2))
        wrong = [arc, sp.Integer(2 * radius), sp.simplify(radius * sp.sin(theta)), theta]
        if _distinct([ans, *wrong]):
            break

    def check():
        th = float(theta)
        return math.hypot(radius * math.cos(th) - radius, radius * math.sin(th))

    return Q(
        stem=rf"A particle moves along a smooth plane curve whose curvature is the constant $\kappa={tex(kappa)}$ "
             rf"at every point. It travels an arc length of ${tex(arc)}$ along the curve. "
             rf"Find the straight-line distance between its starting and finishing points.",
        answer=ans,
        distractors=[(wrong[0], "concept", "This is the distance along the curve, not the straight-line distance between endpoints."),
                     (wrong[1], "misread", "This is the diameter of the circle, as if the particle had travelled halfway around it."),
                     (wrong[2], "formula", "This drops the factor of two and the half-angle in the chord formula."),
                     (wrong[3], "concept", "This is the angle turned through, measured in radians, not a length.")],
        solution=[rf"Constant curvature $\kappa={tex(kappa)}$ means the curve lies on a circle of radius $R=1/\kappa={radius}$.",
                  rf"The angle swept out is arc length over radius: $\theta={tex(arc)}/{radius}={tex(theta)}$.",
                  rf"The chord spanning that angle has length $2R\sin(\theta/2)={tex(ans)}$."],
        idea="Constant curvature forces a circle whose radius is the reciprocal of the curvature. Arc length then gives the swept angle, and the chord formula gives the endpoint distance.",
        hints=["First recover the radius of the circle from the curvature.",
               "Arc length divided by radius is the angle; the endpoints are joined by a chord of that circle."],
        check=check)


@family("muse_curves.rate_of_speed_change", ["motion", "vector-derivatives"], 3, "sign-orientation", 90,
        "Signed rate of change of speed from velocity and acceleration")
def rate_of_speed_change(rng):
    t = sp.symbols("t")
    while True:
        v = tuple(rng.randint(-4, 4) for _ in range(2))
        a = tuple(rng.randint(-4, 4) for _ in range(2))
        dot = v[0] * a[0] + v[1] * a[1]
        v2 = v[0] ** 2 + v[1] ** 2
        a2 = a[0] ** 2 + a[1] ** 2
        if not dot or v2 <= 1 or not a2 or v[0] * a[1] == v[1] * a[0]:
            continue
        ans = dot / sp.sqrt(v2)
        wrong = [sp.sqrt(a2), sp.Integer(dot), dot / sp.sqrt(a2), -ans]
        if _distinct([ans, *wrong]):
            break

    def check():
        # Differentiate the speed of the explicit quadratic motion directly.
        speed_expr = sp.sqrt((v[0] + a[0] * t) ** 2 + (v[1] + a[1] * t) ** 2)
        return sp.diff(speed_expr, t).subs(t, 0)

    verdict = "speeding up" if dot > 0 else "slowing down"
    return Q(
        stem=rf"At one instant a particle has velocity $\mathbf{{v}}={vec(v)}$ and acceleration "
             rf"$\mathbf{{a}}={vec(a)}$. Find the signed rate of change of its speed at that instant "
             rf"(positive if it is speeding up, negative if it is slowing down).",
        answer=ans,
        distractors=[(wrong[0], "concept", "This is the magnitude of the whole acceleration, including the part that only turns the particle."),
                     (wrong[1], "formula", "This is the dot product itself, without dividing by the speed to project onto the direction of motion."),
                     (wrong[2], "formula", "This divides by the magnitude of the acceleration instead of the magnitude of the velocity."),
                     (wrong[3], "sign", "This reverses the sign, confusing speeding up with slowing down.")],
        solution=[rf"The rate of change of speed is the tangential component $a_T=\mathbf{{a}}\cdot\mathbf{{T}}$, where $\mathbf{{T}}=\mathbf{{v}}/\lVert\mathbf{{v}}\rVert$.",
                  rf"So $a_T=(\mathbf{{v}}\cdot\mathbf{{a}})/\lVert\mathbf{{v}}\rVert={dot}/({tex(sp.sqrt(v2))})={tex(ans)}$, and the particle is {verdict}."],
        idea="Only the component of acceleration along the velocity changes the speed; the perpendicular component only turns the particle. Its sign says whether the particle speeds up or slows down.",
        hints=["Project the acceleration onto the direction of motion.",
               "The sign of that projection tells you whether the speed grows or shrinks."],
        check=check)


@family("muse_curves.curvature_from_velocity_acceleration", ["curvature", "vector-derivatives"], 4, "reverse", 150,
        "Curvature from velocity and acceleration vectors")
def curvature_from_velocity_acceleration(rng):
    t = sp.symbols("t")
    while True:
        base = rng.choice([(2, 1, 2), (1, 2, 2), (2, 2, 1), (3, 4, 0), (0, 3, 4), (2, 3, 6), (6, 2, 3)])
        v = tuple(rng.choice([-1, 1]) * x for x in base)
        a = tuple(rng.randint(-3, 3) for _ in range(3))
        cross = sp.Matrix(v).cross(sp.Matrix(a))
        cross2 = int(cross.dot(cross))
        v2 = sum(x * x for x in v)
        a2 = sum(x * x for x in a)
        dot = sum(v[k] * a[k] for k in range(3))
        if not cross2 or not dot or not a2:
            continue
        ans = sp.sqrt(cross2) / sp.Integer(v2) ** sp.Rational(3, 2)
        wrong = [sp.sqrt(cross2) / v2, sp.sqrt(cross2) / sp.sqrt(v2), sp.sqrt(a2) / v2, 1 / ans]
        if _distinct([ans, *wrong]):
            break

    def check():
        # Curvature from its definition: rate of turning of the unit tangent
        # per unit arc length, for the explicit quadratic motion.
        vel = sp.Matrix(v) + sp.Matrix(a) * t
        tangent = vel / sp.sqrt(vel.dot(vel))
        dtangent = tangent.diff(t).subs(t, 0)
        return float(sp.N(sp.sqrt(dtangent.dot(dtangent)) / sp.sqrt(v2)))

    return Q(
        stem=rf"At one instant a particle in space has velocity $\mathbf{{v}}={vec(v)}$ and acceleration "
             rf"$\mathbf{{a}}={vec(a)}$. Find the curvature of its path at that instant.",
        answer=ans,
        distractors=[(wrong[0], "formula", "This is the normal acceleration, stopping one division by the squared speed too early."),
                     (wrong[1], "formula", "This divides the cross product magnitude by the speed only once."),
                     (wrong[2], "concept", "This uses the total acceleration magnitude instead of only its normal component."),
                     (wrong[3], "concept", "This is the radius of curvature, the reciprocal of the curvature.")],
        solution=[rf"$\mathbf{{v}}\times\mathbf{{a}}={vec(list(cross))}$, with magnitude ${tex(sp.sqrt(cross2))}$, and the speed is $\lVert\mathbf{{v}}\rVert={tex(sp.sqrt(v2))}$.",
                  rf"The normal component is $a_N=\lVert\mathbf{{v}}\times\mathbf{{a}}\rVert/\lVert\mathbf{{v}}\rVert={tex(sp.sqrt(cross2) / sp.sqrt(v2))}$.",
                  rf"Hence $\kappa=a_N/\lVert\mathbf{{v}}\rVert^2={tex(ans)}$."],
        idea="The cross product of velocity and acceleration isolates the normal component of acceleration. Dividing that by the squared speed gives the curvature.",
        hints=["Find the normal component of acceleration first; a cross product extracts it.",
               "Curvature is normal acceleration divided by squared speed."],
        check=check)


@family("muse_curves.helix_height_from_arc_length", ["arc-length", "motion"], 4, "reverse", 120,
        "Height on a helix after travelling a given arc length")
def helix_height_from_arc_length(rng):
    while True:
        radius, rise, speed = rng.choice([(3, 4, 5), (4, 3, 5), (5, 12, 13), (12, 5, 13), (6, 8, 10), (8, 6, 10)])
        t_end = rng.randint(2, 6)
        arc = speed * t_end
        ans = sp.Integer(rise * t_end)
        wrong = [sp.Integer(arc), sp.Rational(rise * arc, radius), sp.Rational(radius * arc, speed),
                 sp.Rational(arc, speed)]
        if _distinct([ans, *wrong]):
            break

    def check():
        # Numerically integrate the speed along the helix to find the
        # parameter value reached, then read off the height.
        def integrand(u):
            return math.sqrt((radius * math.sin(u)) ** 2 + (radius * math.cos(u)) ** 2 + rise ** 2)
        reached = _bisect(lambda x: _simpson(integrand, 0.0, x) - arc, 0.0, arc / speed + 1)
        return rise * reached

    return Q(
        stem=rf"A particle moves along the helix $\mathbf{{r}}(t)=\langle {radius}\cos t, {radius}\sin t, {rise}t\rangle$ "
             rf"in the direction of increasing $t$, starting at $t=0$. After it has travelled an arc length of "
             rf"${arc}$ along the helix, what is its $z$-coordinate?",
        answer=ans,
        distractors=[(wrong[0], "concept", "This treats the whole arc length travelled as vertical rise."),
                     (wrong[1], "formula", "This divides the arc length by the radius instead of by the speed to recover the parameter."),
                     (wrong[2], "misread", "This swaps the roles of the radius and the vertical coefficient."),
                     (wrong[3], "misread", "This is the parameter value reached, not the height at that parameter.")],
        solution=[rf"$\mathbf{{r}}'(t)=\langle -{radius}\sin t, {radius}\cos t, {rise}\rangle$ has constant magnitude $\sqrt{{{radius}^2+{rise}^2}}={speed}$.",
                  rf"Arc length is speed times parameter, so the parameter reached is $t={arc}/{speed}={t_end}$.",
                  rf"The height then is $z={rise}t={tex(ans)}$."],
        idea="On a helix the speed is constant, so arc length is just speed times the parameter. Recover the parameter from the arc length, then read off the coordinate.",
        hints=["Compute the speed along the helix; it does not depend on the parameter.",
               "Divide the arc length by that speed to find how far the parameter has advanced."],
        check=check)


@family("muse_curves.reparametrized_normal_acceleration", ["curvature", "motion"], 5, "equivalent", 120,
        "Normal acceleration when the same curve is traversed faster")
def reparametrized_normal_acceleration(rng):
    t = sp.symbols("t")
    while True:
        v = rng.randint(2, 5)
        radius = rng.randint(3, 8)
        k = rng.randint(2, 3)
        kappa = sp.Rational(1, radius)
        ans = kappa * (k * v) ** 2
        wrong = [kappa * v ** 2, k * kappa * v ** 2, kappa * k * v, sp.Integer(k * k * v * v)]
        if _distinct([ans, *wrong]):
            break

    def check():
        # Realise the faster traversal as uniform circular motion at the new
        # speed on a circle of radius 1/kappa; there the acceleration is
        # purely normal, so its magnitude is the normal acceleration.
        w = sp.Rational(k * v, radius)
        r = sp.Matrix([radius * sp.cos(w * t), radius * sp.sin(w * t)])
        acc = r.diff(t, 2).subs(t, 0)
        return sp.sqrt(acc.dot(acc))

    return Q(
        stem=rf"A curve has curvature $\kappa={tex(kappa)}$ at a point $P$. One particle passes through $P$ "
             rf"with speed ${v}$. A second particle traverses the same curve in the same direction and passes "
             rf"through $P$ exactly ${k}$ times as fast. Find the second particle's normal acceleration at $P$.",
        answer=ans,
        distractors=[(wrong[0], "concept", "This keeps the normal acceleration unchanged, confusing it with the curvature, which is what stays the same."),
                     (wrong[1], "formula", "This scales the normal acceleration linearly with the speed instead of quadratically."),
                     (wrong[2], "formula", "This uses curvature times speed instead of curvature times squared speed."),
                     (wrong[3], "formula", "This squares the new speed but forgets to multiply by the curvature.")],
        solution=[rf"Curvature is a property of the curve, so it is still $\kappa={tex(kappa)}$ at $P$; the second particle's speed there is ${k}\cdot{v}={k * v}$.",
                  rf"Its normal acceleration is $a_N=\kappa(\text{{speed}})^2={tex(kappa)}\cdot{k * v}^2={tex(ans)}$."],
        idea="Curvature belongs to the geometry of the curve and does not change with timing, but normal acceleration is curvature times squared speed, so traversing faster multiplies it by the square of the speed factor.",
        hints=["Separate what belongs to the curve from what belongs to the timing of the traversal.",
               "Normal acceleration depends on the square of the speed."],
        check=check)


@family("muse_curves.constant_curvature_plane_curve", ["curvature"], 5, "theorem-choice", 120,
        "What constant curvature forces in the plane")
def constant_curvature_plane_curve(rng):
    radius = rng.randint(2, 7)
    kappa = sp.Rational(1, radius)
    options = [rf"The curve lies on a circle of radius ${radius}$.",
               rf"The curve lies on a circle of radius ${tex(kappa)}$.",
               "The curve must be a straight line.",
               "The particle's speed must be constant.",
               "The particle's tangential acceleration must be zero."]

    def check():
        # Test every option on explicit motions along a circle of radius
        # 1/kappa traversed with several different speed profiles.
        profiles = [lambda t: (t + t * t / 4, 1 + t / 2, 0.5),
                    lambda t: (2 * t, 2.0, 0.0),
                    lambda t: (t + math.sin(t) / 2, 1 + math.cos(t) / 2, -math.sin(t) / 2)]
        times = [0.0, 0.7, 1.3]
        circumradii, curvatures, speeds, tangentials, collinear = [], [], [], [], []
        for profile in profiles:
            pts = []
            for time in times:
                theta, tp, tpp = profile(time)
                pts.append((radius * math.cos(theta), radius * math.sin(theta)))
                vel = (-radius * tp * math.sin(theta), radius * tp * math.cos(theta))
                acc = (-radius * tpp * math.sin(theta) - radius * tp ** 2 * math.cos(theta),
                       radius * tpp * math.cos(theta) - radius * tp ** 2 * math.sin(theta))
                speeds.append(math.hypot(*vel))
                tangentials.append((vel[0] * acc[0] + vel[1] * acc[1]) / math.hypot(*vel))
                curvatures.append(abs(vel[0] * acc[1] - vel[1] * acc[0]) / math.hypot(*vel) ** 3)
            sides = [math.dist(pts[i], pts[j]) for i, j in [(0, 1), (1, 2), (2, 0)]]
            area = abs((pts[1][0] - pts[0][0]) * (pts[2][1] - pts[0][1])
                       - (pts[1][1] - pts[0][1]) * (pts[2][0] - pts[0][0])) / 2
            collinear.append(area < 1e-12)
            circumradii.append(sides[0] * sides[1] * sides[2] / (4 * area))
        premise = all(abs(k - float(kappa)) < 1e-9 for k in curvatures)
        return [premise and all(abs(r - radius) < 1e-9 for r in circumradii),
                all(abs(r - float(kappa)) < 1e-9 for r in circumradii),
                all(collinear),
                max(speeds) - min(speeds) < 1e-12,
                all(abs(x) < 1e-12 for x in tangentials)]

    return Q(
        stem=rf"A particle moves along a smooth plane curve whose curvature is the constant $\kappa={tex(kappa)}$ "
             rf"at every point. Which statement must be true?",
        answer=options[0],
        distractors=[(options[1], "concept", "This uses the curvature itself as the radius instead of its reciprocal."),
                     (options[2], "concept", "A straight line has curvature zero, not a positive constant."),
                     (options[3], "concept", "Curvature describes the path, not the timing; the same circle can be traversed at varying speed."),
                     (options[4], "concept", "Tangential acceleration reflects changing speed, which constant curvature does not forbid.")],
        solution=[rf"Constant curvature means the tangent turns at a constant rate per unit arc length, which is exactly the behaviour of a circle.",
                  rf"Its radius is the reciprocal of the curvature, $R=1/\kappa={radius}$, while the speed along it may still vary.",
                  options[0]],
        idea="In the plane, constant positive curvature forces a circle of radius one over the curvature. It says nothing about how fast the circle is traversed.",
        hints=["Curvature is the turning rate of the tangent per unit arc length.",
               "Think about which plane curves turn at a constant rate, and whether timing is constrained at all."],
        check=check)


@family("muse_curves.speed_alone_does_not_fix_position", ["motion", "arc-length"], 5, "missing-info", 120,
        "What constant speed alone does and does not determine")
def speed_alone_does_not_fix_position(rng):
    start = (rng.randint(-3, 3), rng.randint(-3, 3))
    c = rng.randint(2, 6)
    big_t = rng.randint(2, 5)
    max_dist = c * big_t
    options = [rf"Its distance from $P$ is at most ${max_dist}$, and its exact position is not determined by the given information.",
               rf"It is exactly a distance ${max_dist}$ from $P$.",
               r"It must still be at $P$.",
               "Its acceleration must be zero.",
               "Its curvature must be zero."]

    def check():
        # Test every option on two motions satisfying the given information:
        # straight-line motion and circular motion, both at speed c from P.
        w = math.pi / big_t
        rho = c / w
        positions = [(start[0] + c * big_t, start[1]),
                     (start[0] + rho * math.sin(w * big_t), start[1] + rho * (1 - math.cos(w * big_t)))]
        distances = [math.dist(pos, start) for pos in positions]
        accel_mags = [0.0, c * w]
        curvatures = [0.0, 1 / rho]
        return [all(d <= max_dist + 1e-12 for d in distances) and math.dist(*positions) > 1e-9,
                all(abs(d - max_dist) < 1e-12 for d in distances),
                all(math.dist(pos, start) < 1e-12 for pos in positions),
                all(x < 1e-12 for x in accel_mags),
                all(x < 1e-12 for x in curvatures)]

    return Q(
        stem=rf"A particle starts at $P({start[0]},{start[1]})$ and moves with constant speed ${c}$, but nothing "
             rf"is given about its direction or path. After a time of ${big_t}$, which statement must be true?",
        answer=options[0],
        distractors=[(options[1], "concept", "This confuses the distance travelled along the path with the straight-line displacement from the start."),
                     (options[2], "concept", "This ignores the possibility of moving straight away from the starting point."),
                     (options[3], "concept", "Constant speed still allows acceleration that turns the particle, as in circular motion."),
                     (options[4], "concept", "A curved path such as a circle is perfectly compatible with constant speed.")],
        solution=[rf"In time ${big_t}$ at speed ${c}$ the particle travels a path length of ${max_dist}$, and displacement never exceeds path length.",
                  "Going straight and following a circular arc both fit the given information but end at different places, so the exact position is not determined.",
                  options[0]],
        idea="Speed determines distance travelled along the path, not displacement. Without direction information, the endpoint can lie anywhere within reach of that path length.",
        hints=["Distinguish distance travelled along the path from straight-line displacement.",
               "Picture two different paths, one straight and one curved, travelled at the same constant speed."],
        check=check)
