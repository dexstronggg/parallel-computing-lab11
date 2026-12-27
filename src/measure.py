import csv
from pathlib import Path

import numpy as np
from mpi4py import MPI

from .cg import Blocks, Links, create_cart, solve
from .ring import packet, ring


CASES = {"A": (20000, 200, 4101), "B": (8000, 500, 4102),
         "C": (2000, 1000, 4103)}
TRIALS = 9


def sequence(modes):
    for i in range(TRIALS + 1):
        offset = i % len(modes)
        for mode in modes[offset:] + modes[:offset]:
            yield i, mode


def bench_ring(comm, section, shape, loops, writer):
    direction = 1 if section == "cycle" else -1
    modes = ["replace", "async", "persistent"] if section == "cycle" else [
        "blocking", "immediate", "async"]
    if section == "work":
        modes += ["only_compute", "only_comm"]
    channels = {m: ring(comm, shape, "async" if m == "only_comm" else m, direction)
                for m in modes if m != "only_compute"}
    x = np.linspace(0, 1, 32768)
    y = np.empty_like(x)

    def work():
        np.multiply(x, x, out=y)

    initial = packet(comm.rank, shape)
    result = packet((comm.rank - direction*loops) % comm.size, shape)
    for trial, mode in sequence(modes):
        link = channels.get(mode)
        if link:
            link.tx[:] = initial
        y.fill(-1)
        task = work if section == "work" and mode != "only_comm" else None
        comm.Barrier()
        start = MPI.Wtime()
        if link:
            for _ in range(loops):
                link.shift(task)
        else:
            for _ in range(loops):
                work()
        duration = comm.allreduce(MPI.Wtime() - start, op=MPI.MAX)
        if link:
            np.testing.assert_array_equal(link.tx, result)
        if task:
            np.testing.assert_array_equal(y, x*x)
        if trial and writer:
            writer.writerow([section, "x".join(map(str, shape)), comm.size,
                             mode, trial, duration, loops, 0])
    for link in channels.values():
        link.close()


def bench_cg(comm, cart, case, writer):
    m, n, seed = CASES[case]
    a = b = eps = None
    truth = np.random.default_rng(seed + 100).normal(size=n)
    if comm.rank == 0:
        rng = np.random.default_rng(seed)
        a = rng.integers(-5, 6, (m, n), dtype=np.int8).astype(float)
        b = a @ truth
        eps = 1e-8 * np.linalg.norm(a.T @ b)
    eps = comm.bcast(eps)
    data = Blocks(comm, cart, a, b)
    modes = ["replace", "async", "persistent"]
    links = {mode: Links(data, mode) for mode in modes}
    reference = None
    for trial, mode in sequence(modes):
        answer, duration, steps = solve(data, links[mode], eps)
        error = np.linalg.norm(answer - truth) / np.linalg.norm(truth)
        if reference is None:
            reference = answer.copy(), steps
        np.testing.assert_allclose(answer, reference[0], atol=1e-12, rtol=1e-12)
        assert steps == reference[1] and 0 < steps <= n and error < 1e-6
        if trial and writer:
            writer.writerow(["cg", case, comm.size, mode, trial,
                             duration, steps, error])
    for group in links.values():
        group.close()
    if writer:
        print(case, steps, error, flush=True)


def run(comm, writer):
    for shape in [(1,), (10,)]:
        bench_ring(comm, "basic", shape, 501, writer)
    for shape, loops in [((1,), 200), ((2, 3), 200), ((128, 128), 100),
                         ((512, 512), 20)]:
        bench_ring(comm, "cycle", shape, loops, writer)
    for shape, loops in [((10,), 101), ((16384,), 101), ((262144,), 31)]:
        bench_ring(comm, "work", shape, loops, writer)
    cart = create_cart(comm)
    for case in CASES:
        bench_cg(comm, cart, case, writer)
    cart.Free()


if __name__ == "__main__":
    world = MPI.COMM_WORLD
    if world.rank == 0:
        Path("report").mkdir(exist_ok=True)
        with open(f"report/p{world.size}.csv", "w", newline="") as out:
            table = csv.writer(out)
            table.writerow("test case p mode trial seconds steps error".split())
            run(world, table)
    else:
        run(world, None)
