"""
demo.py
=======
Generates the figures used in the README, all on one noisy sphere:

  1. fairing_comparison.png : noisy -> explicit (stable) -> explicit (BLOWS UP)
                              -> implicit (one big stable step). The headline.
  2. volume_preservation.png: smoothing shrinks the object; rescaling fixes it.
  3. mesh_frequencies.png   : the eigenvectors of the Laplacian are the mesh's
                              "frequencies" -- the bridge to graph signal
                              processing and spectral GNNs.

Run:  python demo.py
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")  # headless
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from implicit_fairing import (
    icosphere, add_noise,
    uniform_laplacian, cotangent_laplacian,
    smooth_explicit, smooth_implicit,
    mesh_volume, preserve_volume,
    mesh_frequencies, radius_error,
)

OUT = os.path.join(os.path.dirname(__file__), "images")
os.makedirs(OUT, exist_ok=True)


def render(ax, V, F, title, scalar=None, light=(0.4, 0.3, 0.85)):
    """Flat-shaded mesh on a 3D axis. Optionally color faces by a scalar field."""
    tris = V[F]                                   # (m, 3, 3)
    # face normals for simple lambertian shading (paper uses flat shading)
    n = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    n /= (np.linalg.norm(n, axis=1, keepdims=True) + 1e-12)
    light = np.asarray(light) / np.linalg.norm(light)
    shade = np.clip(np.abs(n @ light), 0.15, 1.0)

    if scalar is None:
        base = np.array([0.30, 0.55, 0.95])       # blue
        colors = np.clip(base[None, :] * shade[:, None], 0, 1)
        colors = np.concatenate([colors, np.ones((len(colors), 1))], axis=1)
    else:
        face_val = scalar[F].mean(axis=1)
        face_val = (face_val - face_val.min()) / (np.ptp(face_val) + 1e-12)
        cmap = plt.get_cmap("RdBu_r")
        colors = cmap(face_val)
        colors[:, :3] *= shade[:, None]

    coll = Poly3DCollection(tris, facecolors=colors, edgecolors=(0, 0, 0, 0.12),
                            linewidths=0.2)
    ax.add_collection3d(coll)

    lim = np.max(np.abs(V)) * 0.7
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_zlim(-lim, lim)
    ax.set_box_aspect((1, 1, 1))
    ax.set_axis_off()
    ax.set_title(title, fontsize=11, pad=-2)
    ax.view_init(elev=18, azim=35)


def fig_comparison(V, F):
    Vn = add_noise(V, sigma=0.05)
    L = uniform_laplacian(V, F)
    V0 = mesh_volume(V, F)

    explicit_ok   = smooth_explicit(Vn, L, lam_dt=0.5, steps=40)
    explicit_blow = smooth_explicit(Vn, L, lam_dt=1.8, steps=10)      # unstable!
    implicit_big  = preserve_volume(smooth_implicit(Vn, L, lam_dt=20.0, steps=1), F, V0)

    panels = [
        (Vn,            f"noisy input\nerr={radius_error(Vn):.3f}"),
        (explicit_ok,   f"explicit, lam*dt=0.5, 40 steps\n(stable but slow & shrinks)"),
        (explicit_blow, f"explicit, lam*dt=1.8, 10 steps\nDIVERGES (lam*dt>1)"),
        (implicit_big,  f"implicit, lam*dt=20, 1 step\nerr={radius_error(implicit_big):.3f} (stable!)"),
    ]
    fig = plt.figure(figsize=(13, 3.6))
    for i, (Vp, title) in enumerate(panels, 1):
        ax = fig.add_subplot(1, 4, i, projection="3d")
        render(ax, Vp, F, title)
    fig.suptitle("Implicit fairing: one large implicit step beats many small explicit ones — "
                 "and never blows up", fontsize=12, y=1.02)
    fig.tight_layout()
    path = os.path.join(OUT, "fairing_comparison.png")
    fig.savefig(path, dpi=130, bbox_inches="tight"); plt.close(fig)
    print("wrote", path)


def fig_volume(V, F):
    Vn = add_noise(V, sigma=0.05)
    L = uniform_laplacian(V, F)
    V0 = mesh_volume(V, F)

    shrunk = smooth_implicit(Vn, L, lam_dt=30.0, steps=1)
    fixed  = preserve_volume(shrunk, F, V0)

    panels = [
        (Vn,     f"noisy\nvol={abs(mesh_volume(Vn,F)):.2f}"),
        (shrunk, f"smoothed (no rescale)\nvol={abs(mesh_volume(shrunk,F)):.2f}  <- shrank!"),
        (fixed,  f"smoothed + volume preserved\nvol={abs(mesh_volume(fixed,F)):.2f}"),
    ]
    fig = plt.figure(figsize=(10, 3.6))
    for i, (Vp, title) in enumerate(panels, 1):
        ax = fig.add_subplot(1, 3, i, projection="3d")
        render(ax, Vp, F, title)
    fig.suptitle("Diffusion shrinks the shape (Sec. 3). Rescaling by (V0/Vn)^(1/3) puts it back.",
                 fontsize=12, y=1.02)
    fig.tight_layout()
    path = os.path.join(OUT, "volume_preservation.png")
    fig.savefig(path, dpi=130, bbox_inches="tight"); plt.close(fig)
    print("wrote", path)


def fig_frequencies(V, F):
    """Color the mesh by its low-frequency Laplacian eigenvectors = mesh Fourier modes."""
    vals, vecs = mesh_frequencies(V, F, kind="cotangent", k=6)
    fig = plt.figure(figsize=(13, 3.6))
    for i in range(4):
        ax = fig.add_subplot(1, 4, i + 1, projection="3d")
        title = "mode 0 (constant)" if i == 0 else f"mode {i}  (freq={vals[i]:.3f})"
        render(ax, V, F, title, scalar=vecs[:, i])
    fig.suptitle("Eigenvectors of the mesh Laplacian = the mesh's 'frequencies' "
                 "(Sec. 2.5.1). Same operator spectral GNNs are built on.",
                 fontsize=12, y=1.02)
    fig.tight_layout()
    path = os.path.join(OUT, "mesh_frequencies.png")
    fig.savefig(path, dpi=130, bbox_inches="tight"); plt.close(fig)
    print("wrote", path)


if __name__ == "__main__":
    V, F = icosphere(subdivisions=3)
    print(f"mesh: {len(V)} vertices, {len(F)} faces")
    fig_comparison(V, F)
    fig_volume(V, F)
    fig_frequencies(V, F)
    print("done -> see the images/ folder")
