import numpy as np
from mpi4py import MPI


class Channel:
    def __init__(self, comm, source, dest, tag, sample, mode):
        self.comm = comm
        self.source = source
        self.dest = dest
        self.tag = tag
        self.mode = mode
        self.tx = np.empty_like(sample)
        self.rx = np.empty_like(sample)
        self.requests = []
        if mode == "persistent":
            self.requests = [
                comm.Recv_init(self.rx, source, tag),
                comm.Send_init(self.tx, dest, tag)
            ]
        elif mode not in ("replace", "blocking", "async", "immediate"):
            raise ValueError(mode)

    def shift(self, work=None):
        comm, tag = self.comm, self.tag
        if self.mode == "replace":
            comm.Sendrecv_replace(self.tx, self.dest, tag, self.source, tag)
            if work:
                work()
            return
        if self.mode == "blocking":
            comm.Sendrecv(self.tx, self.dest, tag, self.rx, self.source, tag)
        else:
            if self.requests:
                requests = self.requests
                MPI.Prequest.Startall(requests)
            else:
                requests = [
                    comm.Irecv(self.rx, self.source, tag),
                    comm.Isend(self.tx, self.dest, tag)
                ]
            if work and self.mode != "immediate":
                work()
            MPI.Request.Waitall(requests)
        if work and self.mode in ("blocking", "immediate"):
            work()
        np.copyto(self.tx, self.rx)

    def close(self):
        for req in self.requests:
            req.Free()


def ring(comm, shape, mode, direction):
    return Channel(comm, (comm.rank - direction) % comm.size,
                   (comm.rank + direction) % comm.size, 10,
                   np.empty(shape, dtype=np.int32), mode)


def packet(rank, shape):
    return np.arange(np.prod(shape), dtype=np.int32).reshape(shape) + rank * 1000000


def demonstrate(comm):
    for mode, direction, steps, shape in [
        ("async", -1, 1, (1,)), ("async", -1, 1, (10,)),
        ("persistent", 1, 10, (1,)), ("persistent", 1, 10, (2, 3)),
        ("replace", 1, 10, (2, 3))
    ]:
        link = ring(comm, shape, mode, direction)
        scalar = shape == (1,)
        link.tx[:] = comm.rank if scalar else packet(comm.rank, shape)
        x = np.arange(1, 101, dtype=float) + comm.rank
        results = []
        for i in range(1, steps + 1):
            link.shift(lambda: results.append(x @ x))
            owner = (comm.rank - i * direction) % comm.size
            expected = [owner] if scalar else packet(owner, shape)
            np.testing.assert_array_equal(link.tx, expected)
        assert results == [sum(j*j for j in range(comm.rank+1, comm.rank+101))]*steps
        values = comm.gather(link.tx.tolist(), root=0)
        if comm.rank == 0:
            print(mode, shape, steps, values)
        link.close()


if __name__ == "__main__":
    demonstrate(MPI.COMM_WORLD)
