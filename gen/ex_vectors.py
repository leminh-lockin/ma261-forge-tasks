"""Reference module: copy this style."""
import sympy as sp
from gen.core import Q, family, nz, tex, vec


@family("vec.triangle_area", ["cross-product"], 2, "compute", 90, "Area of a triangle in space")
def triangle_area(rng):
    while True:
        P, A, B = (sp.Matrix([rng.randint(-3, 3) for _ in range(3)]) for _ in range(3))
        u, v = A - P, B - P
        n = u.cross(v)
        dot = u.dot(v)
        area = sp.sqrt(n.dot(n)) / 2
        wrong = [2 * area, sp.Abs(dot) / sp.Integer(2), sum(map(abs, n)) / sp.Integer(2), n.dot(n) / 2]
        if n.dot(n) and dot and len({sp.nsimplify(w) for w in [area, *wrong]}) == 5:
            break
    a2, b2, c2 = u.dot(u), v.dot(v), (u - v).dot(u - v)  # Heron, independent of the cross product
    heron = sp.sqrt(sp.Rational(4 * a2 * b2 - (a2 + b2 - c2) ** 2, 16))
    return Q(
        stem=f"Find the area of the triangle with vertices $P({P[0]},{P[1]},{P[2]})$, $A({A[0]},{A[1]},{A[2]})$ and $B({B[0]},{B[1]},{B[2]})$.",
        answer=area,
        distractors=[(wrong[0], "formula", "This is the parallelogram; the triangle is half of it."),
                     (wrong[1], "concept", "This uses the dot product, which measures alignment, not area."),
                     (wrong[2], "formula", "This adds the components of the normal instead of taking its length."),
                     (wrong[3], "calculation", "The square root in the magnitude was forgotten.")],
        solution=[f"Edge vectors from $P$: $\\vec{{PA}}={vec(u)}$ and $\\vec{{PB}}={vec(v)}$.",
                  f"$\\vec{{PA}}\\times\\vec{{PB}}={vec(n)}$.",
                  f"Area $=\\tfrac12\\lVert\\vec{{PA}}\\times\\vec{{PB}}\\rVert={tex(area)}$."],
        idea="The length of a cross product is the area of the parallelogram spanned by the two vectors. A triangle is half of that.",
        hints=["Build two edge vectors that start at the same vertex.", "Which product of two vectors has a length equal to an area?"],
        check=heron)


@family("vec.zero_products", ["cross-product", "dot-product"], 5, "concept", 75, "What two vanishing conditions force")
def zero_products(rng):
    a, b = rng.choice([("u", "v"), ("a", "b"), ("p", "q")])
    A, B = f"\\mathbf{{{a}}}", f"\\mathbf{{{b}}}"
    options = [f"At least one of ${A}$, ${B}$ is the zero vector.", f"${A}$ and ${B}$ are parallel and both nonzero.",
               f"${A}$ and ${B}$ are perpendicular and both nonzero.", f"${A}={B}$, and they may be nonzero.",
               "No such vectors exist."]

    def check():
        import itertools
        pairs = [(sp.Matrix(p), sp.Matrix(q)) for p in itertools.product((-1, 0, 1), repeat=3) for q in itertools.product((-1, 0, 1), repeat=3)]
        ok = [(p, q) for p, q in pairs if p.dot(q) == 0 and p.cross(q).is_zero_matrix]
        nonzero = [(p, q) for p, q in ok if any(p) and any(q)]
        return [not nonzero and bool(ok), any(p.cross(q).is_zero_matrix for p, q in nonzero), bool(nonzero),
                any(p == q for p, q in nonzero), not ok]
    return Q(
        stem=f"Vectors ${A}$ and ${B}$ in space satisfy both ${A}\\cdot{B}=0$ and ${A}\\times{B}=\\mathbf 0$. Which statement must be true?",
        answer=options[0],
        distractors=[(options[1], "concept", "Parallel nonzero vectors have a nonzero dot product."),
                     (options[2], "concept", "Perpendicular nonzero vectors have a nonzero cross product."),
                     (options[3], "concept", "If they were equal and nonzero, the dot product would be a positive squared length."),
                     (options[4], "misread", "The zero vector satisfies both conditions.")],
        solution=[f"$\\lVert{A}\\rVert\\lVert{B}\\rVert\\cos\\theta=0$ and $\\lVert{A}\\rVert\\lVert{B}\\rVert\\sin\\theta=0$.",
                  "Sine and cosine are never both zero, so the product of the lengths is zero.", options[0]],
        idea="Dot zero means perpendicular and cross zero means parallel. Nonzero vectors cannot be both.",
        hints=["Write both products using the angle between the vectors.", r"Can $\sin\theta$ and $\cos\theta$ vanish together?"],
        check=check)
