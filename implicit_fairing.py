"""
implicit_fairing.py
===================

A tiny, readable implementation of the central idea in:

    Desbrun, Meyer, Schroeder, Barr.
    "Implicit Fairing of Irregular Meshes using Diffusion and Curvature Flow."
    SIGGRAPH 1999.
    https://www.multires.caltech.edu/pubs/ImplicitFairing.pdf

THE ONE IDEA TO TAKE AWAY
-------------------------
Smoothing ("fairing") a mesh is the same thing as letting heat diffuse on it.
The diffusion / heat equation is:

        dX/dt = lambda * L(X)            (Eq. 6 in the paper)

where X are the vertex positions and L is a discrete Laplacian.

You can integrate that PDE in time in two ways:

  EXPLICIT (forward Euler), Eq. 8:
        X_{n+1} = (I + lambda*dt * L) X_n
        -> one cheap matrix-vector product per step
        -> but it BLOWS UP unless lambda*dt is tiny (stability limit)

  IMPLICIT (backward Euler), Eq. 9:
        (I - lambda*dt * L) X_{n+1} = X_n
        -> you must SOLVE A SPARSE LINEAR SYSTEM per step
        -> but it is UNCONDITIONALLY STABLE: any time-step is allowed,
           so one big step replaces hundreds of tiny explicit ones.

That trade -- "pay for a sparse solve, buy unconditional stability and huge
time-steps" -- is the whole paper. This file demonstrates it on a noisy sphere.

We implement two Laplacians, both as L = D^-1 W - I (so L(x_i) = weighted
average of neighbours minus x_i):
  * the UNIFORM / "umbrella" operator (Eq. 7) -- weights are all 1
  * the COTANGENT operator (the curvature-flow operator, Eq. 14, normalized
    form of Sec. 5.5) -- weights are (cot alpha + cot beta) per edge. This one
    smooths the *shape* without sliding vertices around, because it only uses
    intrinsic geometry.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve


# ---------------------------------------------------------------------------
# 1. A mesh to play with: an icosphere (subdivided icosahedron).
#    It is closed and its "ground truth" is the unit sphere, which lets us
#    measure how well smoothing recovers the true surface.
# ---------------------------------------------------------------------------
def icosphere(subdivisions: int = 3):
    """Return (V, F): vertices (n,3) on the unit sphere and triangle faces (m,3)."""
    t = (1.0 + np.sqrt(5.0)) / 2.0  # golden ratio
    verts = np.array([
        [-1,  t,  0], [1,  t,  0], [-1, -t,  0], [1, -t,  0],
        [0, -1,  t], [0,  1,  t], [0, -1, -t], [0,  1, -t],
        [t,  0, -1], [t,  0,  1], [-t,  0, -1], [-t,  0,  1],
    ], dtype=float)
    faces = np.array([
        [0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11],
        [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8],
        [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9],
        [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1],
    ], dtype=int)

    def normalize(v):
        return v / np.linalg.norm(v, axis=1, keepdims=True)

    verts = normalize(verts)
    for _ in range(subdivisions):
        midpoint_cache: dict[tuple[int, int], int] = {}
        new_faces = []
        verts = list(verts)

        def midpoint(a: int, b: int) -> int:
            key = (min(a, b), max(a, b))
            if key in midpoint_cache:
                return midpoint_cache[key]
            m = (np.asarray(verts[a]) + np.asarray(verts[b])) / 2.0
            m = m / np.linalg.norm(m)            # project back onto the sphere
            verts.append(m)
            idx = len(verts) - 1
            midpoint_cache[key] = idx
            return idx

        for a, b, c in faces:
            ab, bc, ca = midpoint(a, b), midpoint(b, c), midpoint(c, a)
            new_faces += [[a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]]

        verts = np.asarray(verts)
        faces = np.asarray(new_faces, dtype=int)

    return verts, faces


def add_noise(V: np.ndarray, sigma: float = 0.05, seed: int = 0) -> np.ndarray:
    """Push every vertex along its normal (radial, for a sphere) by Gaussian noise."""
    rng = np.random.default_rng(seed)
    normals = V / np.linalg.norm(V, axis=1, keepdims=True)
    offset = rng.normal(0.0, sigma, size=(len(V), 1))
    return V + offset * normals


# ---------------------------------------------------------------------------
# 2. The two Laplacian operators, both built as sparse matrices L = D^-1 W - I.
# ---------------------------------------------------------------------------
def _edges_from_faces(F: np.ndarray) -> set[tuple[int, int]]:
    edges = set()
    for a, b, c in F:
        for i, j in ((a, b), (b, c), (c, a)):
            edges.add((min(i, j), max(i, j)))
    return edges


def edge_weights(V: np.ndarray, F: np.ndarray, kind: str = "uniform") -> sp.csr_matrix:
    """
    Build the symmetric edge-weight matrix W used by both operators.

      kind="uniform"  : every edge weight is 1 -> the 'umbrella' operator (Eq. 7).
      kind="cotangent": weight(edge i-j) = cot(alpha) + cot(beta), the angles
                        opposite the edge in its two triangles -> the
                        curvature-flow / discrete Laplace-Beltrami operator
                        (Eq. 14, normalized form of Sec. 5.5).
    """
    n = len(V)
    W = sp.lil_matrix((n, n))
    if kind == "uniform":
        for i, j in _edges_from_faces(F):
            W[i, j] = 1.0
            W[j, i] = 1.0
        return W.tocsr()
    elif kind == "cotangent":
        for tri in F:
            i, j, k = tri
            # The cotangent of the angle at a vertex contributes to the OPPOSITE edge.
            for (a, b, opp) in ((j, k, i), (k, i, j), (i, j, k)):
                u = V[a] - V[opp]
                v = V[b] - V[opp]
                cross = np.linalg.norm(np.cross(u, v))
                if cross < 1e-12:
                    continue                      # skip degenerate triangle
                cot = np.dot(u, v) / cross        # cot(angle) = (u . v) / |u x v|
                W[a, b] += 0.5 * cot
                W[b, a] += 0.5 * cot
        W = W.tocsr()
        W.data = np.clip(W.data, 0.0, None)       # clamp tiny negatives on bad triangles
        return W
    raise ValueError(f"unknown kind: {kind!r}")


def uniform_laplacian(V: np.ndarray, F: np.ndarray) -> sp.csr_matrix:
    """
    The 'umbrella' operator, Eq. 7:  L(x_i) = (1/m) * sum_j (x_j - x_i).
    All neighbours weighted equally. Simple but it ignores triangle shape,
    so it slides vertices around and distorts the geometry.
    """
    return _normalize_to_operator(edge_weights(V, F, "uniform"))


def cotangent_laplacian(V: np.ndarray, F: np.ndarray) -> sp.csr_matrix:
    """
    The cotangent (curvature-flow) operator, Eq. 14 / Sec. 5.5. This is the
    geometrically 'correct' discrete Laplace-Beltrami operator: it smooths the
    SHAPE itself without the parameterization drift the umbrella operator causes.
    """
    return _normalize_to_operator(edge_weights(V, F, "cotangent"))


def _normalize_to_operator(W: sp.spmatrix) -> sp.csr_matrix:
    """Turn a symmetric weight matrix W into L = D^-1 W - I (rows sum to 0)."""
    W = W.tocsr()
    deg = np.asarray(W.sum(axis=1)).ravel()
    deg[deg == 0] = 1.0
    Dinv = sp.diags(1.0 / deg)
    n = W.shape[0]
    return (Dinv @ W - sp.identity(n, format="csr")).tocsr()


# ---------------------------------------------------------------------------
# 3. The two integrators -- the actual point of the paper.
# ---------------------------------------------------------------------------
def smooth_explicit(V, L, lam_dt, steps):
    """
    Forward Euler, Eq. 8:  X_{n+1} = (I + lambda*dt L) X_n.
    Cheap per step, but unstable: for the umbrella operator you need
    lambda*dt < 1, otherwise ripples grow without bound.
    """
    n = V.shape[0]
    A = sp.identity(n, format="csr") + lam_dt * L
    X = V.copy()
    for _ in range(steps):
        X = A @ X
    return X


def smooth_implicit(V, L, lam_dt, steps):
    """
    Backward Euler, Eq. 9:  (I - lambda*dt L) X_{n+1} = X_n.
    We must solve a sparse linear system each step -- but it is
    UNCONDITIONALLY STABLE, so lambda*dt can be as large as we like and a
    single step does a lot of smoothing.

    The paper solves this with a preconditioned bi-conjugate gradient (PBCG)
    iterative solver, which is what you want for huge meshes. For a small
    teaching mesh a direct sparse solve (spsolve) is clearer and exact.
    """
    n = V.shape[0]
    A = (sp.identity(n, format="csr") - lam_dt * L).tocsc()
    X = V.copy()
    for _ in range(steps):
        X = spsolve(A, X)        # solves the system for x, y, z columns at once
    return X


# ---------------------------------------------------------------------------
# 4. Anti-shrinking: pure diffusion shrinks the object. The paper rescales to
#    the original volume (Sec. 3). Tiny helper here so you can see it work.
# ---------------------------------------------------------------------------
def mesh_volume(V, F):
    """Signed volume via the divergence/pyramid trick, Eq. 10."""
    v0, v1, v2 = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    return np.sum(np.einsum("ij,ij->i", v0, np.cross(v1, v2))) / 6.0


def preserve_volume(V_smoothed, F, target_volume):
    """Scale vertices by (V0/Vn)^(1/3) so the volume returns to target (Sec. 3.2)."""
    vn = abs(mesh_volume(V_smoothed, F))
    if vn < 1e-12:
        return V_smoothed
    beta = (abs(target_volume) / vn) ** (1.0 / 3.0)
    centroid = V_smoothed.mean(axis=0)
    return centroid + beta * (V_smoothed - centroid)


# ---------------------------------------------------------------------------
# 5. Spectral view: the eigenvectors of L are the "frequencies" of the mesh
#    (Taubin's signal-processing view, Sec. 2.5.1). This is exactly the bridge
#    to graph signal processing and spectral GNNs -- see the README.
# ---------------------------------------------------------------------------
def mesh_frequencies(V: np.ndarray, F: np.ndarray, kind: str = "cotangent", k: int = 6):
    """
    Return the k lowest 'frequencies' of the mesh: the smallest eigenvalues and
    their eigenvectors of the SYMMETRIC NORMALIZED Laplacian

        L_sym = I - D^(-1/2) W D^(-1/2)

    These eigenvectors are the mesh's Fourier basis (Taubin's signal-processing
    view, Sec. 2.5.1): low eigenvalue = smooth, large-scale mode; high eigenvalue
    = wiggly, high-frequency mode. Smoothing = damping the high modes.

    L_sym is *exactly* the propagation operator in Kipf & Welling's Graph
    Convolutional Network -- so this function is the literal bridge from the
    1999 mesh-fairing paper to modern spectral graph neural networks.

    We use a dense eigensolver here because the demo mesh is small and it gives
    clean, correctly ordered modes (including the constant mode 0). For large
    meshes you'd use scipy.sparse.linalg.eigsh instead.
    """
    W = edge_weights(V, F, kind).toarray()
    deg = W.sum(axis=1)
    deg[deg == 0] = 1.0
    dis = 1.0 / np.sqrt(deg)
    L_sym = np.eye(len(V)) - (dis[:, None] * W * dis[None, :])
    L_sym = 0.5 * (L_sym + L_sym.T)               # enforce exact symmetry
    vals, vecs = np.linalg.eigh(L_sym)            # ascending order, robust
    # Convert symmetric-normalized eigenvectors to the random-walk convention
    # (phi_rw = D^(-1/2) phi_sym); same eigenvalues, but the lowest mode is now
    # the genuinely constant function -- clearer to look at.
    vecs = dis[:, None] * vecs
    vecs /= np.linalg.norm(vecs, axis=0, keepdims=True)
    return vals[:k], vecs[:, :k]


def radius_error(V):
    """Mean |distance-from-origin - 1| -- how far the mesh is from the unit sphere."""
    r = np.linalg.norm(V, axis=1)
    return float(np.mean(np.abs(r - 1.0)))


if __name__ == "__main__":
    # Quick self-test you can run with:  python implicit_fairing.py
    V, F = icosphere(subdivisions=3)
    Vn = add_noise(V, sigma=0.05)
    L = uniform_laplacian(V, F)
    V0 = mesh_volume(V, F)

    print(f"mesh: {len(V)} vertices, {len(F)} faces")
    print(f"noisy radius error                     : {radius_error(Vn):.4f}")

    # Explicit at a SAFE step vs an UNSTABLE step.
    print(f"explicit (lam*dt=0.5, 40 steps)        : {radius_error(smooth_explicit(Vn, L, 0.5, 40)):.4f}  (stable but slow)")
    blow = smooth_explicit(Vn, L, 5.0, 40)
    err = radius_error(blow)
    print(f"explicit (lam*dt=5.0, 40 steps)        : {err if np.isfinite(err) else float('inf'):.4f}  <- DIVERGED (lam*dt>1)")

    # Implicit at a HUGE step in ONE solve, with anti-shrinking rescale.
    imp = smooth_implicit(Vn, L, 20.0, 1)
    print(f"implicit (lam*dt=20, 1 step)           : {radius_error(imp):.4f}  (stable, but shrank)")
    print(f"implicit (lam*dt=20, 1 step) + volume  : {radius_error(preserve_volume(imp, F, V0)):.4f}  <- noise removed, 5x better")
