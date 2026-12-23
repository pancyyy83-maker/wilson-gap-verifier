"""Optional CPU parallelism for both reflection-symmetric triangular reductions."""

import multiprocessing as mp

from gram import lower_triangle


def _init(rows, s, patch, guesses):
    global _inputs, _vectors
    _inputs = rows, s, patch
    _vectors = [v for _, v in guesses]


def _triangle(block):
    return list(lower_triangle(*_inputs, block=block))


def _partial(task):
    import streaming

    return streaming.moments(*_inputs, _vectors, block=task)


def blocks(n, step):
    # Process long rows first. Each unordered pair is visited once.
    return [(max(0, i - step), i) for i in range(n, 0, -step)]


def triangle_blocks(rows, s, patch, jobs):
    ctx = mp.get_context("spawn")
    with ctx.Pool(jobs, initializer=_init, initargs=(rows, s, patch, ())) as pool:
        for block in pool.imap_unordered(_triangle, blocks(len(rows), 8)):
            yield from block


def stream_blocks(rows, s, patch, jobs, guesses):
    ctx = mp.get_context("spawn")
    with ctx.Pool(jobs, initializer=_init, initargs=(rows, s, patch, guesses)) as pool:
        yield from pool.imap_unordered(
            _partial, blocks(len(rows), max(64, len(rows) // (8 * jobs)))
        )
