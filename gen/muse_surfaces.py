"""Surface integrals: closing and swapping surfaces, orientation, singularities,
and the hypotheses of Stokes' theorem and the divergence theorem.

Computational checks recompute the answer by direct numerical surface or line
integration over the original surface/curve, while the worked solutions use
closing, swapping, or a theorem. Conceptual checks test every option on
concrete fields and surfaces.
"""
import math

import numpy as np
import sympy as sp

from gen.core import Q, family, nz, tex, vec

x, y, z = sp.symbols("x y z")


# --------------------------------------------------------------------------
# Numerical integration helpers (used only for the independent checks).
# Gauss-Legendre quadrature is far more accurate than needed here because
# every integrand below is smooth on the surface/curve being integrated.
# --------------------------------------------------------------------------

def _gl(n, a, b):
    t, w = np.polynomial.legendre.leggauss(n)
    return 0.5 * (a + b) + 0.5 * (b - a) * t, 0.5 * (b - a) * w


def _int1(f, a, b, n=96):
    t, w = _gl(n, a, b)
    return float(np.sum(w * f(t)))


def _int2(f, a1, b1, a2, b2, n=56):
    t, wt = _gl(n, a1, b1)
    s, ws = _gl(n, a2, b2)
    T, S = np.meshgrid(t, s, indexing="ij")
    return float(np.sum((wt[:, None] * ws[None, :]) * f(T, S)))


def _sphere_flux(field, R, phi0, phi1, center=(0.0, 0.0, 0.0), sign=1, n=72):
    """Flux of field (a function of arrays X, Y, Z) through part of a sphere."""
    cx, cy, cz = center

    def integrand(phi, theta):
        sp_ = np.sin(phi)
        ux, uy, uz = sp_ * np.cos(theta), sp_ * np.sin(theta), np.cos(phi)
        fx, fy, fz = field(cx + R * ux, cy + R * uy, cz + R * uz)
        return sign * (fx * ux + fy * uy + fz * uz) * R ** 2 * sp_

    return _int2(integrand, phi0, phi1, 0.0, 2.0 * math.pi, n=n)


def _distinct(values):
    vals = [float(sp.N(v)) for v in values]
    return all(abs(vals[i] - vals[j]) > 1e-6 * max(1.0, abs(vals[i]), abs(vals[j]))
               for i in range(len(vals)) for j in range(i))


def _F(components):
    return rf"$\mathbf F(x,y,z)={vec(components)}$"


def _val(e):
    return f"${tex(e)}$"


def _coef(k):
    """Coefficient in front of a vector, omitting a leading 1."""
    return "" if k == 1 else "-" if k == -1 else tex(k)


# --------------------------------------------------------------------------
# 1. Closing an open hemisphere with a disk.
# --------------------------------------------------------------------------

@family("muse_surfaces.close_hemisphere", ["divergence-open", "divergence-theorem"],
        4, "compute", 240, "Close a hemisphere with a disk")
def close_hemisphere(rng):
    while True:
        a, b, c, d = nz(rng, -3, 3), nz(rng, -3, 3), nz(rng, -3, 3), nz(rng, -4, 4)
        R = rng.randint(1, 3)
        s = a + b + c
        closed = s * sp.Rational(2, 3) * sp.pi * R ** 3
        answer = closed + d * sp.pi * R ** 2
        wrong = [closed,
                 closed - d * sp.pi * R ** 2,
                 s * sp.Rational(4, 3) * sp.pi * R ** 3 + d * sp.pi * R ** 2,
                 (a + b) * sp.Rational(2, 3) * sp.pi * R ** 3 + d * sp.pi * R ** 2]
        if _distinct([answer, *wrong]):
            break

    def field(X, Y, Z):
        return a * X, b * Y, c * Z + d

    check = _sphere_flux(field, R, 0.0, math.pi / 2)
    return Q(
        stem=(rf"Let {_F([a * x, b * y, c * z + d])} and let $S$ be the upper hemisphere "
              rf"$x^2+y^2+z^2={R ** 2}$, $z\ge 0$, oriented with the outward normal "
              rf"(away from the origin). Find the flux of $\mathbf F$ through $S$."),
        answer=answer,
        distractors=[(wrong[0], "concept",
                      "This is the flux through the closed surface; the closing disk still has to be removed."),
                     (wrong[1], "orientation",
                      "The disk is subtracted with the wrong sign: as part of the closed surface it faces downward."),
                     (wrong[2], "region",
                      "This uses the volume of the whole ball instead of the solid hemisphere."),
                     (wrong[3], "calculation",
                      "The divergence was computed without the contribution of the third component.")],
        solution=[rf"Close $S$ with the disk $D$: $x^2+y^2\le {R ** 2}$, $z=0$. As part of the boundary of the solid hemisphere, $D$ is oriented downward.",
                  rf"$\nabla\cdot\mathbf F={s}$, so the closed flux is ${s}$ times the volume $\tfrac23\pi\cdot{R}^3$, which is {_val(closed)}.",
                  rf"On $D$ the outward normal is $-\mathbf k$ and $\mathbf F\cdot(-\mathbf k)={-d}$, so the flux through $D$ is {_val(-d * sp.pi * R ** 2)}.",
                  rf"Subtracting the disk: flux through $S$ is {_val(closed)} $-\left({tex(-d * sp.pi * R ** 2)}\right)={tex(answer)}$."],
        idea="An open surface can be closed with a simpler piece so the divergence theorem applies. Then subtract the flux through the piece you added, with the orientation it has as part of the closed surface.",
        hints=["The divergence theorem needs a closed surface. What flat piece closes this one?",
               "As part of the boundary of the solid, which way does the closing disk face?"],
        check=check)


# --------------------------------------------------------------------------
# 2. Swapping a cap for a flat disk when the field is divergence free.
# --------------------------------------------------------------------------

@family("muse_surfaces.swap_cap_divergence_free", ["divergence-open", "surface-flux"],
        4, "equivalent", 240, "Swap a cap for a disk")
def swap_cap(rng):
    shapes = [
        ("paraboloid", lambda r, R, h: h * (1 - (r / R) ** 2),
         lambda r, R, h: -2 * h * r / R ** 2,
         lambda R, h: rf"$z={h}\left(1-\dfrac{{x^2+y^2}}{{{R ** 2}}}\right)$"),
        ("cone", lambda r, R, h: h * (1 - r / R),
         lambda r, R, h: -h / R + 0 * r,
         lambda R, h: rf"$z={h}\left(1-\dfrac{{\sqrt{{x^2+y^2}}}}{{{R}}}\right)$"),
        ("quartic cap", lambda r, R, h: h * (1 - (r / R) ** 4),
         lambda r, R, h: -4 * h * r ** 3 / R ** 4,
         lambda R, h: rf"$z={h}\left(1-\left(\dfrac{{x^2+y^2}}{{{R ** 2}}}\right)^2\right)$"),
    ]
    while True:
        name, f, fp, describe = rng.choice(shapes)
        a, b, c, d, e = (nz(rng, -3, 3) for _ in range(5))
        R, h = rng.randint(2, 3), rng.randint(1, 3)
        answer = c * sp.pi * R ** 2
        wrong = [-answer, sp.Integer(0), 2 * answer,
                 c * sp.pi * R * sp.sqrt(R ** 2 + h ** 2)]
        if _distinct([answer, *wrong]):
            break

    def integrand(r, theta):
        X, Y = r * np.cos(theta), r * np.sin(theta)
        slope = fp(r, R, h)
        # Upward surface element <-z_x, -z_y, 1> r dr dtheta, z_x = f'(r) cos(theta).
        nx, ny = -slope * np.cos(theta), -slope * np.sin(theta)
        return (a * Y * nx + b * X * ny + (c + d * X + e * Y)) * r

    check = _int2(integrand, 0.0, float(R), 0.0, 2.0 * math.pi)
    return Q(
        stem=(rf"Let {_F([a * y, b * x, c + d * x + e * y])} and let $S$ be the {name} "
              rf"{describe(R, h)} over the disk $x^2+y^2\le {R ** 2}$, oriented upward "
              rf"(normal with positive $z$-component). Find the flux of $\mathbf F$ through $S$."),
        answer=answer,
        distractors=[(wrong[0], "orientation",
                      "This is the flux through the flat disk facing downward, with the sign kept."),
                     (wrong[1], "concept",
                      "Zero divergence makes the closed flux zero, not the flux through one open piece."),
                     (wrong[2], "formula",
                      "This doubles the disk flux, as if the cap had twice the projected area."),
                     (wrong[3], "formula",
                      "This multiplies by a slanted surface area instead of using the projected disk.")],
        solution=[rf"$\nabla\cdot\mathbf F=0$. Close $S$ with the disk $D$: $x^2+y^2\le {R ** 2}$, $z=0$, oriented downward as part of the closed surface.",
                  rf"On $D$, $\mathbf F\cdot(-\mathbf k)=-({tex(c + d * x + e * y)})$. The terms in $x$ and $y$ integrate to zero over the disk, leaving flux {_val(-answer)}.",
                  rf"The closed flux is $0$, so the flux through $S$ is the negative of the disk flux: {_val(answer)}."],
        idea="For a divergence-free field, two surfaces with the same boundary and compatible orientations carry the same flux. Swap a hard surface for a flat one.",
        hints=["Compute the divergence before trying to parametrize the cap.",
               "What flat surface has the same boundary circle, and how must it be oriented to close the solid?"],
        check=check)


# --------------------------------------------------------------------------
# 3. Stokes with a clockwise boundary.
# --------------------------------------------------------------------------

@family("muse_surfaces.stokes_clockwise", ["stokes"], 3, "sign-orientation",
        180, "Clockwise circulation via Stokes")
def stokes_clockwise(rng):
    while True:
        a, d, e = nz(rng, -3, 3), nz(rng, -3, 3), nz(rng, -3, 3)
        R, h = rng.randint(1, 3), rng.randint(0, 3)
        s = rng.choice([1, -1])
        answer = s * 2 * a * sp.pi * R ** 2
        wrong = [-answer, s * a * sp.pi * R ** 2, sp.Integer(0),
                 s * (2 * a + e) * sp.pi * R ** 2]
        if _distinct([answer, *wrong]):
            break
    direction = "counterclockwise" if s > 0 else "clockwise"

    def integrand(t):
        X, Y = R * np.cos(s * t), R * np.sin(s * t)
        dX, dY = -s * R * np.sin(s * t), s * R * np.cos(s * t)
        return (-a * Y + d * X) * dX + (a * X + d * Y) * dY

    check = _int1(integrand, 0.0, 2.0 * math.pi)
    return Q(
        stem=(rf"Let {_F([-a * y + d * x, a * x + d * y, e])} and let $C$ be the circle "
              rf"$x^2+y^2={R ** 2}$ in the plane $z={h}$, traversed {direction} when viewed "
              rf"from above (from positive $z$). Find $\oint_C\mathbf F\cdot d\mathbf r$."),
        answer=answer,
        distractors=[(wrong[0], "orientation",
                      "This uses the opposite traversal direction from the one stated."),
                     (wrong[1], "formula",
                      "The $z$-component of the curl is twice the rotation coefficient, not equal to it."),
                     (wrong[2], "concept",
                      "Only the gradient part of the field has zero circulation; the rotation part does not."),
                     (wrong[3], "calculation",
                      "The constant third component was wrongly included in the curl.")],
        solution=[rf"$\nabla\times\mathbf F={vec([0, 0, 2 * a])}$; the terms involving ${d}$ come from a gradient and the constant third component contributes nothing.",
                  rf"Use the flat disk in the plane $z={h}$. The {direction} traversal induces the normal ${tex(s)}\mathbf k$ on the disk.",
                  rf"By Stokes' theorem the circulation is $({tex(s * 2 * a)})$ times the disk area $\pi\cdot{R}^2$, which is {_val(answer)}."],
        idea="Stokes' theorem ties the boundary direction to the surface normal by the right-hand rule. Reversing the traversal reverses the sign.",
        hints=["Find the curl first; some terms of the field may not contribute.",
               "Which way does the disk's normal point for this direction of travel?"],
        check=check)


# --------------------------------------------------------------------------
# 4. Inverse-square field: singularity inside or outside the sphere.
# --------------------------------------------------------------------------

@family("muse_surfaces.inverse_square_enclosing", ["divergence-theorem", "theorem-selection"],
        4, "invalid-use", 240, "Flux of an inverse-square field")
def inverse_square(rng):
    while True:
        k = nz(rng, -3, 3)
        R = rng.randint(2, 4)
        c = rng.choice([0, 1, -1, R + 2, -(R + 2)])
        inside = abs(c) < R
        answer = 4 * sp.pi * k if inside else sp.Integer(0)
        other = sp.Integer(0) if inside else 4 * sp.pi * k
        wrong = [other, -4 * sp.pi * k, 4 * sp.pi * k * R ** 2, sp.pi * k]
        if _distinct([answer, *wrong]):
            break

    def field(X, Y, Z):
        rho3 = (X ** 2 + Y ** 2 + Z ** 2) ** 1.5
        return k * X / rho3, k * Y / rho3, k * Z / rho3

    check = _sphere_flux(field, R, 0.0, math.pi, center=(float(c), 0.0, 0.0), n=140)
    where = "inside" if inside else "outside"
    sphere_eq = (rf"x^2+y^2+z^2={R ** 2}" if c == 0
                 else rf"(x-{tex(c)})^2+y^2+z^2={R ** 2}")
    return Q(
        stem=(rf"Let $\mathbf F(x,y,z)={_coef(k)}\langle x,y,z\rangle/(x^2+y^2+z^2)^{{3/2}}$, "
              rf"defined for $(x,y,z)\ne(0,0,0)$, and let $S$ be the sphere "
              rf"${sphere_eq}$ oriented outward. "
              rf"Find the flux of $\mathbf F$ through $S$."),
        answer=answer,
        distractors=[(wrong[0], "theorem",
                      "This treats the singularity as if it were on the other side of the surface."),
                     (wrong[1], "orientation",
                      "The sphere is oriented outward, not inward."),
                     (wrong[2], "formula",
                      "The flux does not grow with the radius: the field decays exactly fast enough to cancel the area growth."),
                     (wrong[3], "calculation",
                      r"The flux through a sphere around the singularity is a full $4\pi$ factor, not $\pi$.")],
        solution=[rf"Wherever $\mathbf F$ is defined, $\nabla\cdot\mathbf F=0$; the only problem point is the origin, which lies {where} $S$.",
                  ("Excise a tiny sphere around the origin. The divergence theorem on the region between the two spheres shows the flux through $S$ equals the flux through the tiny sphere, where $\\mathbf F$ has radial component "
                   rf"${tex(k)}/r^2$ on a sphere of area $4\pi r^2$." if inside else
                   rf"$\mathbf F$ is smooth on the whole ball bounded by $S$, so the divergence theorem applies directly with divergence $0$."),
                  rf"The flux through $S$ is {_val(answer)}."],
        idea="Zero divergence away from a singularity does not give zero flux when the singularity is enclosed. What matters is whether the bad point is inside the closed surface.",
        hints=["Compute the divergence where the field is defined, and note where it is not defined.",
               "Is the origin inside this sphere? The answer depends only on that."],
        check=check)


# --------------------------------------------------------------------------
# 5. Closing the side of a cylinder with two caps.
# --------------------------------------------------------------------------

@family("muse_surfaces.cylinder_side_close", ["divergence-open", "divergence-theorem"],
        4, "compute", 240, "Flux through the side of a cylinder")
def cylinder_side(rng):
    while True:
        a, b, c, d = nz(rng, -3, 3), nz(rng, -3, 3), nz(rng, -3, 3), nz(rng, -4, 4)
        R, h = rng.randint(1, 3), rng.randint(2, 4)
        answer = (a + b) * sp.pi * R ** 2 * h
        wrong = [(a + b + c) * sp.pi * R ** 2 * h,
                 (a + b + 2 * c) * sp.pi * R ** 2 * h,
                 (a + b) * 2 * sp.pi * R * h,
                 (a + b) * sp.pi * R ** 2]
        if _distinct([answer, *wrong]):
            break

    def integrand(theta, zz):
        X, Y = R * np.cos(theta), R * np.sin(theta)
        return (a * X * np.cos(theta) + b * Y * np.sin(theta)) * R

    check = _int2(integrand, 0.0, 2.0 * math.pi, 0.0, float(h))
    top = (c * h + d) * sp.pi * R ** 2
    bottom = -d * sp.pi * R ** 2
    closed = (a + b + c) * sp.pi * R ** 2 * h
    return Q(
        stem=(rf"Let {_F([a * x, b * y, c * z + d])} and let $S$ be the side of the cylinder "
              rf"$x^2+y^2={R ** 2}$, $0\le z\le {h}$, oriented outward (away from the $z$-axis), "
              rf"without the top and bottom caps. Find the flux of $\mathbf F$ through $S$."),
        answer=answer,
        distractors=[(wrong[0], "concept",
                      "This is the flux through the whole closed cylinder, caps included."),
                     (wrong[1], "sign",
                      "The cap fluxes were added to the closed flux instead of subtracted from it."),
                     (wrong[2], "formula",
                      "This uses the circumference where the projected area of a cap belongs."),
                     (wrong[3], "calculation",
                      "The height of the cylinder was dropped from the volume.")],
        solution=[rf"Close $S$ with the caps $z={h}$ (normal $\mathbf k$) and $z=0$ (normal $-\mathbf k$). Since $\nabla\cdot\mathbf F={a + b + c}$, the closed flux is {_val(closed)}.",
                  rf"The top cap contributes {_val(top)} and the bottom cap contributes {_val(bottom)}.",
                  rf"Subtracting both caps, the flux through the side $S$ is {_val(answer)}."],
        idea="Close an open surface with every missing piece, apply the divergence theorem, then subtract each added piece with its outward orientation.",
        hints=["Which pieces must be added to close this surface?",
               "The two caps face in opposite directions; check the sign of each cap flux."],
        check=check)


# --------------------------------------------------------------------------
# 6. Flux of a curl through a cap, swapped for the flat disk.
# --------------------------------------------------------------------------

@family("muse_surfaces.curl_flux_cap_swap", ["stokes", "surface-flux"],
        4, "equivalent", 240, "Flux of a curl through a cap")
def curl_flux_cap(rng):
    while True:
        a, b, c = nz(rng, -3, 3), nz(rng, -3, 3), nz(rng, -3, 3)
        R, h = rng.randint(1, 3), rng.randint(1, 3)
        answer = 2 * a * sp.pi * R ** 2
        wrong = [-answer, a * sp.pi * R ** 2, (2 * a - b - c) * sp.pi * R ** 2,
                 sp.Integer(0)]
        if _distinct([answer, *wrong]):
            break
    curl = [-b, -c, 2 * a]

    def integrand(r, theta):
        X, Y = r * np.cos(theta), r * np.sin(theta)
        zx, zy = -2 * h * X / R ** 2, -2 * h * Y / R ** 2
        return (curl[0] * (-zx) + curl[1] * (-zy) + curl[2]) * r

    check = _int2(integrand, 0.0, float(R), 0.0, 2.0 * math.pi)
    return Q(
        stem=(rf"Let {_F([-a * y, a * x + b * z, c * x])} and let $S$ be the paraboloid "
              rf"$z={h}\left(1-\dfrac{{x^2+y^2}}{{{R ** 2}}}\right)$ over $x^2+y^2\le {R ** 2}$, "
              rf"oriented upward. Find the flux of $\nabla\times\mathbf F$ through $S$."),
        answer=answer,
        distractors=[(wrong[0], "orientation",
                      "This is the flux for the downward orientation of the cap."),
                     (wrong[1], "formula",
                      "The third component of the curl is twice the rotation coefficient."),
                     (wrong[2], "calculation",
                      "All three components of the curl were added, but only the vertical one crosses the flat disk."),
                     (wrong[3], "concept",
                      "The divergence of a curl is zero, which compares surfaces with the same boundary; it does not make this flux zero.")],
        solution=[rf"$\nabla\times\mathbf F={vec(curl)}$, a constant vector.",
                  rf"$S$ and the flat disk $x^2+y^2\le {R ** 2}$, $z=0$, oriented upward, have the same boundary with the same induced direction, so by Stokes' theorem the flux of the curl is the same for both.",
                  rf"On the disk only the vertical component ${2 * a}$ contributes, giving ${2 * a}$ times the area $\pi\cdot{R}^2$, which is {_val(answer)}."],
        idea="The flux of a curl depends only on the boundary curve, not on which spanning surface you choose. Pick the flattest one.",
        hints=["Compute the curl; it may be simpler than the field.",
               "Which flat surface shares this boundary, and does its orientation match?"],
        check=check)


# --------------------------------------------------------------------------
# 7. Constant field through a tilted disk: normalize the normal.
# --------------------------------------------------------------------------

@family("muse_surfaces.tilted_disk_constant_field", ["surface-flux"],
        3, "sign-orientation", 180, "Flux through a tilted disk")
def tilted_disk(rng):
    normals = [(1, 2, 2), (2, 1, 2), (2, 2, 1), (2, 3, 6), (3, 6, 2), (6, 2, 3)]
    while True:
        n = list(rng.choice(normals))
        n = [s * v for s, v in zip((rng.choice([1, -1]) for _ in range(3)), n)]
        F = [nz(rng, -3, 3) for _ in range(3)]
        R = rng.choice([1, 3])
        dot = sum(f * v for f, v in zip(F, n))
        norm = sp.sqrt(sum(v * v for v in n))
        answer = dot / norm * sp.pi * R ** 2
        wrong = [-answer, dot * sp.pi * R ** 2,
                 sp.sqrt(sum(f * f for f in F)) * sp.pi * R ** 2,
                 dot / norm * 2 * sp.pi * R]
        if dot and _distinct([answer, *wrong]):
            break

    nhat = np.array(n, dtype=float)
    nhat = nhat / np.linalg.norm(nhat)
    axis = np.array([1.0, 0.0, 0.0]) if abs(nhat[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    u = axis - axis.dot(nhat) * nhat
    u = u / np.linalg.norm(u)
    v = np.cross(nhat, u)  # then u x v = nhat, matching the stated orientation

    def integrand(rho, theta):
        # r_rho x r_theta = rho * (u x v); integrate F . (that) over the disk.
        cross = rho[..., None] * np.cross(u, v)
        return cross @ np.array(F, dtype=float)

    check = _int2(integrand, 0.0, float(R), 0.0, 2.0 * math.pi)
    return Q(
        stem=(rf"Let $\mathbf F={vec(F)}$ be a constant field and let $S$ be the disk of radius "
              rf"${R}$ centered at the origin in the plane ${tex(n[0] * x + n[1] * y + n[2] * z)}=0$, "
              rf"oriented so its normal points in the direction of ${vec(n)}$. "
              rf"Find the flux of $\mathbf F$ through $S$."),
        answer=answer,
        distractors=[(wrong[0], "orientation",
                      "This uses the normal pointing opposite to the stated direction."),
                     (wrong[1], "formula",
                      "The direction vector was used as if it were already a unit normal."),
                     (wrong[2], "concept",
                      "Only the component of the field along the normal crosses the disk, not the full magnitude."),
                     (wrong[3], "formula",
                      "This multiplies by the circumference of the disk instead of its area.")],
        solution=[rf"A unit normal in the stated direction is $\mathbf n={vec(n)}/{tex(norm)}$.",
                  rf"$\mathbf F\cdot\mathbf n={tex(dot)}/{tex(norm)}$, constant over the disk.",
                  rf"Flux $=(\mathbf F\cdot\mathbf n)$ times the area $\pi\cdot{R}^2$, which is {_val(answer)}."],
        idea="For a constant field, flux is the normal component of the field times the area. The normal must be a unit vector, with the sign fixed by the orientation.",
        hints=["The field is constant, so only one dot product is needed.",
               "Is the given direction vector a unit vector?"],
        check=check)


# --------------------------------------------------------------------------
# 8. Boundary of a spherical shell: the inner sphere faces inward.
# --------------------------------------------------------------------------

@family("muse_surfaces.shell_boundary_orientation", ["divergence-theorem"],
        4, "sign-orientation", 240, "Flux out of a spherical shell")
def shell_boundary(rng):
    while True:
        a, b, c = nz(rng, -3, 3), nz(rng, -3, 3), nz(rng, -3, 3)
        r1 = rng.randint(1, 2)
        r2 = r1 + rng.randint(1, 3)
        s = a + b + c
        answer = s * sp.Rational(4, 3) * sp.pi * (r2 ** 3 - r1 ** 3)
        wrong = [s * sp.Rational(4, 3) * sp.pi * r2 ** 3,
                 s * sp.Rational(4, 3) * sp.pi * (r2 ** 3 + r1 ** 3),
                 sp.Integer(0),
                 s * 4 * sp.pi * (r2 ** 2 - r1 ** 2)]
        if s and _distinct([answer, *wrong]):
            break

    def field(X, Y, Z):
        return a * X, b * Y, c * Z

    check = (_sphere_flux(field, r2, 0.0, math.pi)
             + _sphere_flux(field, r1, 0.0, math.pi, sign=-1))
    return Q(
        stem=(rf"Let {_F([a * x, b * y, c * z])} and let $E$ be the spherical shell "
              rf"${r1}^2\le x^2+y^2+z^2\le {r2}^2$. Find the flux of $\mathbf F$ through the "
              rf"boundary of $E$, oriented outward from $E$ (so on the inner sphere the normal "
              rf"points toward the origin)."),
        answer=answer,
        distractors=[(wrong[0], "region",
                      "This is the flux out of the whole outer ball; the hollow core was not removed."),
                     (wrong[1], "orientation",
                      "The inner sphere was given the outward-from-origin normal instead of the outward-from-shell normal."),
                     (wrong[2], "concept",
                      "The two spheres have different radii, so their fluxes do not cancel."),
                     (wrong[3], "formula",
                      "This multiplies the divergence by a surface area instead of the volume of the shell.")],
        solution=[rf"$\nabla\cdot\mathbf F={s}$, constant.",
                  rf"The volume of the shell is $\tfrac43\pi\left({r2}^3-{r1}^3\right)$.",
                  rf"By the divergence theorem the flux is ${s}$ times that volume, which is {_val(answer)}."],
        idea="The boundary of a region with a hole has two pieces, and the inner piece faces into the hole. The divergence theorem handles both at once through the volume of the region.",
        hints=["Apply the divergence theorem to the shell itself, not to a ball.",
               "Which way does the normal point on the inner sphere?"],
        check=check)


# --------------------------------------------------------------------------
# 9. Flux through a graph: slope terms and projection.
# --------------------------------------------------------------------------

@family("muse_surfaces.graph_flux_slopes", ["surface-flux"],
        3, "compute", 240, "Flux through a slanted graph")
def graph_flux(rng):
    while True:
        alpha, beta, gamma = nz(rng, -2, 2), nz(rng, -2, 2), nz(rng, -2, 2)
        p, q, r = nz(rng, -3, 3), nz(rng, -3, 3), nz(rng, -3, 3)
        R = rng.randint(1, 3)
        base = r - p * alpha - q * beta
        answer = base * sp.pi * R ** 2
        wrong = [(r + p * alpha + q * beta) * sp.pi * R ** 2,
                 r * sp.pi * R ** 2,
                 -answer,
                 base * sp.sqrt(1 + alpha ** 2 + beta ** 2) * sp.pi * R ** 2]
        if base and _distinct([answer, *wrong]):
            break

    def integrand(rho, theta):
        X, Y = rho * np.cos(theta), rho * np.sin(theta)
        zx, zy = alpha + 2 * gamma * X, beta + 2 * gamma * Y
        return (p * (-zx) + q * (-zy) + r) * rho

    check = _int2(integrand, 0.0, float(R), 0.0, 2.0 * math.pi)
    graph = alpha * x + beta * y + gamma * (x ** 2 + y ** 2)
    return Q(
        stem=(rf"Let $\mathbf F={vec([p, q, r])}$ be a constant field and let $S$ be the part of "
              rf"the graph $z={tex(graph)}$ over the disk $x^2+y^2\le {R ** 2}$, oriented upward. "
              rf"Find the flux of $\mathbf F$ through $S$."),
        answer=answer,
        distractors=[(wrong[0], "sign",
                      "The slope terms enter with a minus sign in the upward surface element."),
                     (wrong[1], "concept",
                      "This is the flux through the flat disk; the tilt of the graph also lets the horizontal components through."),
                     (wrong[2], "orientation",
                      "This is the flux for the downward orientation."),
                     (wrong[3], "formula",
                      "An extra area-stretch factor was applied after already projecting onto the disk.")],
        solution=[rf"For a graph oriented upward, $\mathbf F\cdot d\mathbf S=\mathbf F\cdot\langle -z_x,-z_y,1\rangle\,dA$ with $z_x={tex(alpha + 2 * gamma * x)}$ and $z_y={tex(beta + 2 * gamma * y)}$.",
                  rf"So the integrand is ${tex(base - 2 * gamma * p * x - 2 * gamma * q * y)}$. The terms in $x$ and $y$ integrate to zero over the centered disk.",
                  rf"The flux is ${tex(base)}$ times the disk area $\pi\cdot{R}^2$, which is {_val(answer)}."],
        idea="For a graph, project onto the flat domain: the upward element is the vector with components minus the slopes and one. Tilt lets horizontal field components contribute.",
        hints=["Write the upward surface element for a graph before integrating.",
               "Which terms survive integration over a disk centered at the origin?"],
        check=check)


# --------------------------------------------------------------------------
# 10. Vortex field: circulation around a singularity, or missing it.
# --------------------------------------------------------------------------

@family("muse_surfaces.vortex_circulation_singularity", ["stokes", "theorem-selection"],
        5, "invalid-use", 240, "Circulation of a vortex field")
def vortex_circulation(rng):
    k = nz(rng, -3, 3)
    R = rng.randint(2, 3)
    h = rng.randint(0, 2)
    c = rng.choice([0, R + 2, -(R + 2)])
    enclosing = c == 0
    answer = 2 * sp.pi * k if enclosing else sp.Integer(0)
    other = sp.Integer(0) if enclosing else 2 * sp.pi * k
    wrong = [other, -2 * sp.pi * k, 2 * sp.pi * k / R, 4 * sp.pi * k]
    assert _distinct([answer, *wrong])

    def integrand(t):
        X, Y = c + R * np.cos(t), R * np.sin(t)
        dX, dY = -R * np.sin(t), R * np.cos(t)
        denom = X ** 2 + Y ** 2
        return k * (-Y * dX + X * dY) / denom

    check = _int1(integrand, 0.0, 2.0 * math.pi, n=160)
    circle_eq = rf"x^2+y^2={R ** 2}" if c == 0 else rf"(x-{tex(c)})^2+y^2={R ** 2}"
    return Q(
        stem=(rf"Let $\mathbf F(x,y,z)={_coef(k)}\langle -y,x,0\rangle/(x^2+y^2)$, defined where "
              rf"$(x,y)\ne(0,0)$, and let $C$ be the circle ${circle_eq}$ in the "
              rf"plane $z={h}$, traversed counterclockwise viewed from above. "
              rf"Find $\oint_C\mathbf F\cdot d\mathbf r$."),
        answer=answer,
        distractors=[(wrong[0], "theorem",
                      "This treats the singular $z$-axis as if it were on the other side of the circle."),
                     (wrong[1], "orientation",
                      "The circle is traversed counterclockwise viewed from above, not clockwise."),
                     (wrong[2], "formula",
                      "The circulation does not shrink with the radius: the field decays exactly as the circle grows."),
                     (wrong[3], "calculation",
                      r"The angle around the axis increases by $2\pi$ on one trip, not by $4\pi$.")],
        solution=[r"Wherever $\mathbf F$ is defined, $\nabla\times\mathbf F=\mathbf 0$; the field is singular along the whole $z$-axis.",
                  (rf"The disk bounded by $C$ contains the point $(0,0,{h})$ of the axis, so Stokes' theorem cannot be applied to that disk. Parametrize $C$ directly: $\mathbf F\cdot d\mathbf r={tex(k)}\,dt$ along the circle."
                   if enclosing else
                   rf"The disk bounded by $C$ does not meet the $z$-axis, so $\mathbf F$ is smooth on it and Stokes' theorem applies with curl $\mathbf 0$."),
                  rf"The circulation is {_val(answer)}."],
        idea="Zero curl where a field is defined does not force zero circulation when the spanning surface would cross a singularity. Check whether the bad set is inside the loop.",
        hints=["Compute the curl, and note exactly where the field fails to be defined.",
               "Does the flat disk bounded by this circle meet the $z$-axis?"],
        check=check)


# --------------------------------------------------------------------------
# 11. Conceptual: which claimed application of a theorem is actually valid?
# --------------------------------------------------------------------------

@family("muse_surfaces.theorem_valid_application", ["theorem-selection", "divergence-theorem", "stokes"],
        4, "invalid-use", 240, "Which theorem claim is correct?")
def theorem_valid_application(rng):
    a = rng.randint(1, 3)
    R = rng.randint(2, 3)
    opening = rng.choice([
        "Each claim below uses",
        "In the claims below, the fields use",
        "The following claims all use",
    ])
    options = [
        rf"$\mathbf F={vec([a * x, 0, 0])}$, $S$ the sphere of radius ${R}$ oriented outward: the flux through $S$ equals the triple integral of $\nabla\cdot\mathbf F$ over the ball.",
        rf"$\mathbf F={_coef(a)}\langle x,y,z\rangle/(x^2+y^2+z^2)^{{3/2}}$, $S$ the sphere of radius ${R}$ oriented outward: the flux through $S$ equals the triple integral of $\nabla\cdot\mathbf F$ over the ball.",
        rf"$\mathbf F={vec([0, 0, a])}$, $S$ the upper hemisphere of radius ${R}$ oriented outward: the flux through $S$ equals the triple integral of $\nabla\cdot\mathbf F$ over the solid hemisphere.",
        rf"$\mathbf F={vec([a * x, 0, 0])}$, $S$ the sphere of radius ${R}$ oriented inward: the flux through $S$ equals the triple integral of $\nabla\cdot\mathbf F$ over the ball.",
        rf"$\mathbf F={vec([-a * y, a * x, 0])}$, $S$ the sphere of radius ${R}$ oriented outward: the flux through $S$ equals the circulation of $\mathbf F$ around the equator, traversed counterclockwise viewed from above.",
    ]

    def check():
        ball_vol = 4.0 / 3.0 * math.pi * R ** 3
        # Claim 1: polynomial field, closed outward sphere.
        flux1 = _sphere_flux(lambda X, Y, Z: (a * X, 0 * Y, 0 * Z), R, 0.0, math.pi)
        claim1 = abs(flux1 - a * ball_vol) < 1e-6
        # Claim 2: inverse-square field; divergence is 0 where defined, but the
        # flux is 4*pi*a, so the claimed equality fails (singularity inside).
        def inv(X, Y, Z):
            rho3 = (X ** 2 + Y ** 2 + Z ** 2) ** 1.5
            return a * X / rho3, a * Y / rho3, a * Z / rho3
        flux2 = _sphere_flux(inv, R, 0.0, math.pi)
        claim2 = abs(flux2 - 0.0) < 1e-6
        # Claim 3: open hemisphere; divergence is 0 but the flux is not.
        flux3 = _sphere_flux(lambda X, Y, Z: (0 * X, 0 * Y, a + 0 * Z),
                             R, 0.0, math.pi / 2)
        claim3 = abs(flux3 - 0.0) < 1e-6
        # Claim 4: inward orientation flips the sign of the flux.
        flux4 = _sphere_flux(lambda X, Y, Z: (a * X, 0 * Y, 0 * Z),
                             R, 0.0, math.pi, sign=-1)
        claim4 = abs(flux4 - a * ball_vol) < 1e-6
        # Claim 5: flux of a rotation field through a closed sphere vs the
        # circulation around the equator (Stokes misapplied to F itself).
        flux5 = _sphere_flux(lambda X, Y, Z: (-a * Y, a * X, 0 * Z), R, 0.0, math.pi)
        circ5 = _int1(lambda t: a * R ** 2 + 0 * t, 0.0, 2.0 * math.pi)
        claim5 = abs(flux5 - circ5) < 1e-6
        return [claim1, claim2, claim3, claim4, claim5]

    return Q(
        stem=(rf"{opening} the coefficient ${a}$ and a sphere or hemisphere of "
              rf"radius ${R}$. Exactly one of the claims is correct. Which one?"),
        answer=options[0],
        distractors=[(options[1], "theorem",
                      "The field is singular at the origin inside the sphere, so the divergence theorem does not apply as stated."),
                     (options[2], "theorem",
                      "A hemisphere is an open surface; the divergence theorem needs the closing disk as well."),
                     (options[3], "orientation",
                      "With the inward orientation the flux is the negative of the triple integral."),
                     (options[4], "theorem",
                      "Stokes' theorem relates circulation to the flux of the curl through an open surface, not to the flux of the field through a closed one.")],
        solution=["The divergence theorem needs a closed surface, outward orientation, and a field smooth on the whole solid; Stokes' theorem needs an open surface and the curl.",
                  "The inverse-square field is singular inside the ball, the hemisphere is not closed, the inward sphere flips the sign, and the last claim confuses the flux of the field with the flux of its curl.",
                  options[0]],
        idea="Before using a theorem, check its hypotheses: closed or open surface, orientation, and smoothness on the whole region, including interior points.",
        hints=["Check each claim against the hypotheses: closed surface, orientation, smoothness inside.",
               "One field is not even defined at a point inside its sphere."],
        check=check)


# --------------------------------------------------------------------------
# 12. Conceptual: what does one flux value plus zero divergence determine?
# --------------------------------------------------------------------------

@family("muse_surfaces.determined_by_closing", ["divergence-open", "theorem-selection"],
        5, "missing-info", 240, "What one flux value determines")
def determined_by_closing(rng):
    m = nz(rng, -3, 3)
    R = rng.randint(1, 3)
    given = m * sp.pi * R ** 2
    options = [
        rf"The flux through the upper hemisphere of radius ${R}$, oriented outward, is {_val(given)}.",
        rf"The flux through the lower hemisphere of radius ${R}$, oriented outward, is {_val(given)}.",
        rf"The flux through the sphere of radius ${R}$, oriented outward, is {_val(given)}.",
        rf"The circulation around the circle $x^2+y^2={R ** 2}$ in the plane $z=0$, counterclockwise viewed from above, is {_val(2 * given)}.",
        r"The $z$-component of $\mathbf F$ at the origin is $0$.",
    ]

    def check():
        # Test every claim on the concrete divergence-free field F = <0, 0, m>,
        # whose upward disk flux is exactly the given value.
        field = lambda X, Y, Z: (0 * X, 0 * Y, m + 0 * Z)
        target = float(sp.N(given))
        upper = _sphere_flux(field, R, 0.0, math.pi / 2)
        lower = _sphere_flux(field, R, math.pi / 2, math.pi)
        sphere = _sphere_flux(field, R, 0.0, math.pi)
        circ = _int1(lambda t: 0 * t, 0.0, 2.0 * math.pi)  # F is vertical, tangent horizontal
        return [abs(upper - target) < 1e-6,
                abs(lower - target) < 1e-6,
                abs(sphere - target) < 1e-6,
                abs(circ - 2 * target) < 1e-6,
                abs(m - 0) < 1e-6]

    return Q(
        stem=(rf"Suppose $\mathbf F$ is smooth on all of space, $\nabla\cdot\mathbf F=0$ "
              rf"everywhere, and the flux of $\mathbf F$ through the disk $x^2+y^2\le {R ** 2}$ "
              rf"in the plane $z=0$, oriented upward, is {_val(given)}. "
              rf"Which statement must be true?"),
        answer=options[0],
        distractors=[(options[1], "orientation",
                      "Closing the lower hemisphere uses the disk facing upward, which flips the sign."),
                     (options[2], "concept",
                      "Zero divergence makes the flux through any closed surface zero."),
                     (options[3], "concept",
                      "Flux data say nothing about circulation; a constant vertical field satisfies the hypotheses with zero circulation."),
                     (options[4], "misread",
                      "The hypotheses constrain integrals of the field, not its value at one point.")],
        solution=[rf"Close the upper hemisphere with the given disk. As part of the closed surface the disk faces downward, so its flux there is {_val(-given)}.",
                  rf"Zero divergence makes the closed flux $0$, so the hemisphere flux is {_val(given)}.",
                  options[0]],
        idea="With zero divergence, flux is determined by the boundary: surfaces sharing a boundary and orientation carry equal flux, while closed surfaces carry none.",
        hints=["Close each surface in the options with the given disk and watch the disk's orientation.",
               "Try the constant field that produces the given disk flux as a test case for the other claims."],
        check=check)


# --------------------------------------------------------------------------
# 13. Inner boundary of an annulus inherits the clockwise direction.
# --------------------------------------------------------------------------

@family("muse_surfaces.annulus_inner_boundary", ["stokes"],
        4, "reverse", 210, "Inner boundary orientation")
def annulus_inner(rng):
    while True:
        a, b = nz(rng, -3, 3), nz(rng, -3, 3)
        r1 = rng.randint(1, 2)
        R = r1 + rng.randint(1, 3)
        answer = -2 * a * sp.pi * r1 ** 2
        wrong = [2 * a * sp.pi * r1 ** 2, 2 * a * sp.pi * (R ** 2 - r1 ** 2),
                 2 * a * sp.pi * R ** 2, sp.Integer(0)]
        if _distinct([answer, *wrong]):
            break

    def integrand(t):
        # Inner circle traversed clockwise, as induced by the upward annulus.
        X, Y = r1 * np.cos(t), -r1 * np.sin(t)
        dX, dY = -r1 * np.sin(t), -r1 * np.cos(t)
        return (-a * Y) * dX + (a * X) * dY

    check = _int1(integrand, 0.0, 2.0 * math.pi)
    return Q(
        stem=(rf"Let {_F([-a * y, a * x, b])} and let $S$ be the flat annulus "
              rf"${r1}^2\le x^2+y^2\le {R}^2$ in the plane $z=0$, oriented upward. "
              rf"Find the circulation of $\mathbf F$ around the inner boundary circle "
              rf"$x^2+y^2={r1 ** 2}$, traversed in the direction induced by the orientation of $S$."),
        answer=answer,
        distractors=[(wrong[0], "orientation",
                      "This traverses the inner circle counterclockwise, but the upward annulus induces the clockwise direction there."),
                     (wrong[1], "concept",
                      "This is the flux of the curl through the whole annulus, which equals both boundary circulations together."),
                     (wrong[2], "misread",
                      "This is the circulation around the outer boundary, not the inner one."),
                     (wrong[3], "concept",
                      "The two boundary circulations do not cancel, because the circles have different radii.")],
        solution=[r"With $S$ oriented upward, the induced direction is counterclockwise on the outer circle and clockwise on the inner circle.",
                  rf"$\nabla\times\mathbf F={vec([0, 0, 2 * a])}$, so Stokes' theorem gives outer plus inner circulation $={tex(2 * a * sp.pi * (R ** 2 - r1 ** 2))}$, while the outer circulation alone is {_val(2 * a * sp.pi * R ** 2)}.",
                  rf"Subtracting, the inner circulation is {_val(answer)}."],
        idea="A surface with a hole has two boundary curves, and the induced directions are opposite when viewed from the same side. Stokes' theorem adds both.",
        hints=["Walk around the inner edge keeping the annulus on the side the normal dictates.",
               "Apply Stokes' theorem to the whole annulus, then subtract the outer circulation."],
        check=check)


# --------------------------------------------------------------------------
# 14. Conceptual: counterexample to "curl zero implies circulation zero".
# --------------------------------------------------------------------------

@family("muse_surfaces.counterexample_curl_zero", ["theorem-selection", "stokes"],
        5, "counterexample", 240, "Curl zero but circulation nonzero")
def counterexample_curl_zero(rng):
    k = rng.randint(1, 3)
    R = rng.randint(1, 3)
    options = [
        rf"$\mathbf F={_coef(k)}\langle -y,x,0\rangle/(x^2+y^2)$, defined where $(x,y)\ne(0,0)$",
        rf"$\mathbf F={vec([x, y, 0])}$",
        rf"$\mathbf F={vec([-k * y, k * x, 0])}$",
        rf"$\mathbf F={vec([k, 0, 0])}$",
        rf"$\mathbf F=\langle x,y,0\rangle/(x^2+y^2)$, defined where $(x,y)\ne(0,0)$",
    ]

    def check():
        fields = [
            lambda X, Y, Z: (-k * Y / (X ** 2 + Y ** 2), k * X / (X ** 2 + Y ** 2), 0 * Z),
            lambda X, Y, Z: (X, Y, 0 * Z),
            lambda X, Y, Z: (-k * Y, k * X, 0 * Z),
            lambda X, Y, Z: (k + 0 * X, 0 * Y, 0 * Z),
            lambda X, Y, Z: (X / (X ** 2 + Y ** 2), Y / (X ** 2 + Y ** 2), 0 * Z),
        ]
        samples = [(1.0, 0.3, 0.2), (-0.4, 1.2, -0.5), (0.7, -0.9, 1.1)]
        results = []
        for field in fields:
            # Curl by finite differences at points where the field is defined.
            curl_small = True
            for px, py, pz in samples:
                hstep = 1e-5
                def comp(i, X, Y, Z):
                    return float(field(np.float64(X), np.float64(Y), np.float64(Z))[i])
                curl = [
                    (comp(2, px, py + hstep, pz) - comp(2, px, py - hstep, pz)) / (2 * hstep)
                    - (comp(1, px, py, pz + hstep) - comp(1, px, py, pz - hstep)) / (2 * hstep),
                    (comp(0, px, py, pz + hstep) - comp(0, px, py, pz - hstep)) / (2 * hstep)
                    - (comp(2, px + hstep, py, pz) - comp(2, px - hstep, py, pz)) / (2 * hstep),
                    (comp(1, px + hstep, py, pz) - comp(1, px - hstep, py, pz)) / (2 * hstep)
                    - (comp(0, px, py + hstep, pz) - comp(0, px, py - hstep, pz)) / (2 * hstep),
                ]
                if max(abs(v) for v in curl) > 1e-3:
                    curl_small = False
            def integrand(t, field=field):
                X, Y = R * np.cos(t), R * np.sin(t)
                fx, fy, _ = field(X, Y, 0 * t)
                return fx * (-R * np.sin(t)) + fy * (R * np.cos(t))
            circ = _int1(integrand, 0.0, 2.0 * math.pi, n=160)
            results.append(curl_small and abs(circ) > 0.1)
        return results

    return Q(
        stem=(rf"Consider the claim: if $\nabla\times\mathbf F=\mathbf 0$ at every point where "
              rf"$\mathbf F$ is defined, then the circulation of $\mathbf F$ around the circle "
              rf"$x^2+y^2={R ** 2}$ in the plane $z=0$, counterclockwise viewed from above, is $0$. "
              rf"Which field is a counterexample to this claim?"),
        answer=options[0],
        distractors=[(options[1], "concept",
                      "This field is a gradient with zero curl, and its circulation really is zero."),
                     (options[2], "misread",
                      "This rotation field has nonzero curl, so it does not satisfy the hypothesis of the claim."),
                     (options[3], "concept",
                      "A constant field has zero curl and zero circulation around any closed curve."),
                     (options[4], "concept",
                      "This radial field has zero curl where defined, but it is perpendicular to the circle, so the circulation is zero.")],
        solution=[rf"The first field has $\nabla\times\mathbf F=\mathbf 0$ wherever $(x,y)\ne(0,0)$, but it is singular on the $z$-axis, which the disk bounded by the circle would cross.",
                  rf"Parametrizing the circle gives $\mathbf F\cdot d\mathbf r={tex(k)}\,dt$, so the circulation is {_val(2 * sp.pi * k)}, not $0$.",
                  options[0]],
        idea="Curl zero implies zero circulation only when the field is smooth on a surface spanning the loop. A singularity threading the loop breaks the argument.",
        hints=["A counterexample must satisfy the hypothesis and break the conclusion; check both for each field.",
               "Look for a field that is not defined somewhere inside the circle."],
        check=check)
