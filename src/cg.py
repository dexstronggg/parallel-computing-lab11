from math import isqrt

import numpy as np
from mpi4py import MPI


from .ring import Channel


class Links:
    def __init__(self, data, mode):
        self.channels = {}
        for axis in (0, 1):
            source, dest = data.cart.Shift(axis, 1)
            for size in {1, data.h, data.w}:
                self.channels[axis, size] = Channel(
                    data.cart, source, dest, axis, np.empty(size), mode)

    def close(self):
        for link in self.channels.values():
            link.close()


def create_cart(comm):
    k = isqrt(comm.size)
    if k * k != comm.size:
        if comm.rank == 0:
            print("Process count must be a perfect square (1, 4, 9, 16, ...)")
        raise SystemExit(2)
    return comm.Create_cart(dims=(k, k), periods=(True, True), reorder=True)


def circulate(cart, value, axis, links):
    k = cart.dims[axis]
    index = cart.coords[axis]
    link = links.channels[axis, value.size]
    link.tx[:] = value
    parts = np.empty((k, value.size))
    parts[index] = value
    for step in range(1, k):
        link.shift()
        parts[(index - step) % k] = link.tx
    return parts


class Blocks:
    def __init__(self, comm, cart, a, b):
        self.cart = cart
        self.root = comm.bcast(cart.Get_rank() if comm.rank == 0 else None)
        self.m, self.n = cart.bcast(a.shape if cart.rank == self.root else None,
                                    root=self.root)
        k = cart.dims[0]
        self.h = (self.m + k - 1) // k
        self.w = (self.n + k - 1) // k
        i, j = cart.coords
        self.rows = slice(i*self.h, (i+1)*self.h)
        self.cols = slice(j*self.w, (j+1)*self.w)
        self.a = np.empty((self.h, self.w))
        self.b = np.empty(self.h)
        matrix = rhs = None
        if cart.rank == self.root:
            padded = np.zeros((k*self.h, k*self.w))
            padded[:self.m, :self.n] = a
            matrix = np.ascontiguousarray(
                padded.reshape(k, self.h, k, self.w).transpose(0, 2, 1, 3))
            rhs = np.repeat(np.pad(b, (0, k*self.h-self.m)).reshape(k, self.h),
                            k, axis=0)
        cart.Scatter(matrix, self.a, root=self.root)
        cart.Scatter(rhs, self.b, root=self.root)


def multiply(cart, block, vector, axis, links):
    partial = block @ vector
    piece = circulate(cart, partial, axis, links).sum(axis=0)
    return circulate(cart, piece, 1-axis, links).ravel()


def dot(cart, x, y, links):
    return circulate(cart, np.array([x @ y]), 1, links).sum()


def solve(data, links, epsilon):
    comm_cart = data.cart
    a = data.a
    x = np.zeros(data.w)
    steps = 0
    comm_cart.Barrier()
    start = MPI.Wtime()
    ax = multiply(comm_cart, a, x, 1, links)
    residual = data.b - ax[data.rows]
    r = multiply(comm_cart, a.T, residual, 0, links)[data.cols].copy()
    p = r.copy()
    rho = dot(comm_cart, r, r, links)
    while steps < data.n:
        if not np.isfinite(rho):
            raise ArithmeticError("Nonfinite residual")
        if np.sqrt(rho) <= epsilon:
            break
        ap = multiply(comm_cart, a, p, 1, links)
        q = multiply(comm_cart, a.T, ap[data.rows], 0, links)[data.cols]
        curvature = dot(comm_cart, p, q, links)
        if curvature <= 0 or not np.isfinite(curvature):
            raise ArithmeticError("Invalid CG curvature")
        step = rho / curvature
        x += step * p
        r -= step * q
        new = dot(comm_cart, r, r, links)
        steps += 1
        if not np.isfinite(new):
            raise ArithmeticError("Nonfinite residual")
        if np.sqrt(new) <= epsilon or steps == data.n:
            break
        p = r + (new / rho) * p
        rho = new
    answer = circulate(data.cart, x, 1, links).ravel()[:data.n]
    elapsed = MPI.Wtime() - start
    return answer, comm_cart.allreduce(elapsed, op=MPI.MAX), steps
