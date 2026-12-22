"""Portable evaluation of the selected torsional models in a solvent-DFT ZIP.

The input q has shape (n, 3 arms, torsions per arm) in degrees. The release
contains numeric data only as inputs to this module; no code from the ZIP is
imported. Use modest batches (e.g. 128 rows) for large prediction jobs.
"""
from itertools import product
import hashlib
import json

import numpy as np
from scipy.spatial.distance import cdist
from scipy.spatial.transform import Rotation
from scipy.special import expit, logit


def _unit(a):
    return a / np.linalg.norm(a, axis=-1, keepdims=True)


def _cartesian(grid, xyz, coords):
    """Rotate the O-C-O normals from the terminal bond back to the core.

    Averaging over the three equivalent arm assignments and reflection
    makes the plane map even and independent of atom numbering by arm.
    """
    central = xyz[np.asarray(coords["central_plane_1based"]) - 1]
    central -= central.mean(0)
    normal = _unit(np.cross(central, np.roll(central, -1, axis=0)).sum(0))
    planes = xyz[np.asarray(coords["OCO_planes_1based"]) - 1]
    normals = _unit(np.cross(planes[:, 1] - planes[:, 0], planes[:, 2] - planes[:, 0]))
    a, b, c, d = np.moveaxis(xyz[np.asarray(coords["axes_1based"]) - 1], -2, 0)
    axis = _unit(c - b)
    v, w = a - b, d - c
    v -= axis * (v * axis).sum(-1, keepdims=True)
    w -= axis * (w * axis).sum(-1, keepdims=True)
    ref = np.arctan2((np.cross(axis, v) * w).sum(-1), (v * w).sum(-1))
    out = np.zeros(len(grid))
    for arm in range(3):
        for sign in (-1, 1):
            vec = np.broadcast_to(normals[arm], (len(grid), 3)).copy()
            delta = np.deg2rad(sign * grid) - ref[arm]
            for k in reversed(range(grid.shape[1])):
                vec = Rotation.from_rotvec(delta[:, k, None] * axis[arm, k]).apply(vec)
            out += (vec @ normal) ** 2 / 6
    return out


def _basis(q):
    # Rotation matrices are linear in sin and cos of each angle. Squaring
    # the dot product needs harmonics through order two on each bond.
    rad = np.deg2rad(q)
    terms = np.stack((np.ones_like(rad), np.cos(rad), np.sin(rad),
                      np.cos(2 * rad), np.sin(2 * rad)), axis=-1)
    basis = terms[..., 0, :]
    for k in range(1, q.shape[-1]):
        basis = (basis[..., None] * terms[..., k, None, :]).reshape(*q.shape[:-1], -1)
    return basis


def _embed(x):
    rad = np.deg2rad(x)
    return np.concatenate((np.cos(rad), np.sin(rad)), axis=-1)


def _rbf(a, b, denominator):
    # Squared chord length per coordinate is 4 sin²(pi * delta / 360).
    k = cdist(a, b, "sqeuclidean")
    k /= -denominator
    return np.exp(k, out=k)


class Surface:
    """Energy and terminal tilt for a selected neutral linker.

    family and angle_mode='cos2' allow replay of integration diagnostics.
    Defaults always evaluate the final selected energy and tilt pair.
    """

    def __init__(self, linker, z, family=None, angle_mode=None):
        self.linker = linker
        if angle_mode is not None and (angle_mode != "cos2" or linker != "NTB"):
            raise ValueError("angle_mode='cos2' is an NTB-only diagnostic")
        self.angle_mode = angle_mode
        e = json.loads(z.read(f"models/{linker}/energy_models.json"))
        a = json.loads(z.read(f"models/{linker}/angle_models.json"))
        self.em = e["selected_model"] if family is None else e["models"][family]
        if linker == "NTB" and angle_mode is None:
            self.am = json.loads(z.read("models/NTB/angle_orientation_model.json"))
        elif linker == "BBC":
            self.am = a["bounded_residual"]
        else:
            self.am = a["residual"]
        self.family, self.scale, period = self.em["form"]
        if period != 360 or self.am["period_deg"] != 360:
            raise ValueError("Expected 360 degree kernels")
        self.dim = self.am["torsion_dim"]
        raw = z.read("observations/coordinates.json")
        coord = json.loads(raw)[linker]
        # The first release used the wrong adjacent atom in three definitions.
        # Only accept those known aliases; v2 already uses the correct atom IDs.
        fixes = {"NTB": (1, 20), "BTB": (0, 33), "BBC": (0, 51)}
        v1_hash = "9b88adf750ac4fdc1af890c3a51e893a652879c3b58ca750bb5b1787725e31f7"
        if linker in fixes and hashlib.sha256(raw).hexdigest() == v1_hash:
            arm, new = fixes[linker]
            coord["axes_1based"][arm][0][0] = new
        grid = np.array(list(product(range(0, 360, 72), repeat=self.dim)))
        baseline = _cartesian(grid, np.asarray(a["physical"]["reference_xyz"]), coord)
        self.coeff = np.linalg.solve(_basis(grid), baseline)
        self._angle_x = _embed(np.asarray(self.am["train_X"]))
        self._angle_a = np.asarray(self.am["alpha"])
        self._anchor = np.asarray(self.em["anchor_q"])[None]
        # Include the anchor explicitly (last row) before applying the
        # contrast on the query side, so K(q,X) - K(q,r) is one dot product.
        x = np.concatenate((self.em["X"], self._anchor))
        alpha = np.asarray(self.em["alpha"])
        weights = np.append(alpha, -alpha.sum())
        reflected = np.concatenate((x, -x))
        arms = reflected.reshape(-1, self.dim)
        self._arm_x = _embed(arms)
        self._arm_w = np.tile(np.repeat(weights, 3), 2) / 6
        self._single_x = [_embed(arms[:, k:k+1]) for k in range(self.dim)]
        if self.family == "coupled":
            rolled = np.concatenate([np.roll(reflected, i, axis=1) for i in range(3)])
            self._joint_x = _embed(rolled.reshape(len(rolled), -1))
            self._joint_w = np.tile(weights, 6) / 6
        self._origin = self._potential(self._anchor)[0]

    def _query(self, q):
        q = np.asarray(q, dtype=float)
        if q.ndim != 3 or q.shape[1:] != (3, self.dim) or not np.isfinite(q).all():
            raise ValueError(f"Expected finite (n, 3, {self.dim}) torsions in degrees")
        return q

    def representation(self, q):
        q = self._query(q)
        if self.linker == "NTB":
            q = np.stack((2 * q[..., 0], q[..., 0] + q[..., 1]), axis=-1)
        return (q + 180) % 360 - 180

    def _potential(self, x):
        # Averaging cyclic shifts pairs every query arm with every training
        # arm once. For the joint term, preserve the entire cyclic ordering.
        scale = 2 * self.scale**2
        arms = x.reshape(-1, self.dim)
        result = sum(_rbf(_embed(arms[:, i:i+1]), tx, scale) @ self._arm_w
                     for i, tx in enumerate(self._single_x)) / self.dim
        if self.family in ("within", "coupled"):
            result += 0.45 * (_rbf(_embed(arms), self._arm_x, scale) @ self._arm_w)
        result = result.reshape(-1, 3).mean(1)
        if self.family == "coupled":
            result += 0.35 * (_rbf(_embed(x.reshape(len(x), -1)), self._joint_x, scale) @ self._joint_w)
        return result

    def energy(self, q):
        # The two diagnostic NTB energy families preceded the half-turn
        # representation. Only the selected NTB model uses it.
        x = self.representation(q) if self.em.get("input_representation") == "ntb_ring_half_turn_v1" else self._query(q)
        return self._potential(x) - self._origin

    def physical(self, q):
        return _basis(self._query(q)) @ self.coeff

    def angle_residual(self, q):
        x = self.representation(q)
        blocks = np.concatenate([np.roll(x, -i, axis=1).reshape(len(x), -1) for i in range(3)])
        scale = 4 * self.am["scale"]**2
        corr = sum(_rbf(_embed(sign * blocks), self._angle_x, scale) @ self._angle_a
                   for sign in (1, -1)) / 2
        return corr.reshape(3, -1).T

    def raw_cos2(self, q):
        b, r = self.physical(q), self.angle_residual(q)
        if self.linker == "NTB" and self.angle_mode is None:
            return np.cos(np.arccos(np.sqrt(b)) + np.deg2rad(r)) ** 2
        if self.linker == "BBC":
            eps = self.am["epsilon"]
            return expit(logit(np.clip(b, eps, 1 - eps)) + r)
        if self.linker == "BTC":
            u = np.where(r >= 0, 1 - b, b)
            return b + np.sqrt(4 * b * (1 - b)) * u * np.tanh(r / np.maximum(u, 1e-12))
        # Deliberately retain unresolved out-of-range values.
        return b + r
