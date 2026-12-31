"""Compare what the ranks of one engine did with every stored tensor. Input: PqxConfig.rank_ledger() of each rank."""

from .mxl1 import plane_bytes
from .spec_ext import MXL1_RATES, require


def reconcile(ranks):
    """ranks: [((pipeline stage, tensor rank, expert rank), ledger)]. Each tensor must be complete exactly once, or whole on
    every tensor rank of one pipeline stage. Returns the elements that each rank keeps, for a comparison with its live census."""
    keys = {frozenset(ledger) for _, ledger in ranks}
    require(len(keys) == 1 and len({place for place, _ in ranks}) == len(ranks), "the ranks do not describe one checkpoint")
    for key in next(iter(keys)):
        cells = {place: ledger[key] for place, ledger in ranks}
        size, = {cell[2] for cell in cells.values()}
        how = {place: cell[0] for place, cell in cells.items()}
        require("missing" not in how.values(), f"{key} is missing on {sorted(p for p, h in how.items() if h == 'missing')}")
        if set(how.values()) == {"excluded"}:
            continue
        users = [p for p, h in how.items() if h in ("held", "external")]
        require(len({p[0] for p in users}) == 1, f"{key} is used by {len({p[0] for p in users})} pipeline stages, not by one")
        stage = [p for p in cells if p[0] == users[0][0]]
        parts = [cells[p][1] for p in users]
        whole = len(users) == 1 or users == stage and len(set(how[p] for p in users)) == 1
        if key.endswith(".mxl1_plane"):
            # A TP split preserves the trellis element count. The local planes have new headers and exception sets.
            peer = key.removesuffix("plane") + "trellis"
            require(all(peer in ledger and ledger[peer][0] == how[p] for p, ledger in ranks),
                    f"{key} and {peer} must have the same owners")
            shards = {p: ledger[peer][1:] for p, ledger in ranks if how[p] == "held"}
            if any(kept != total for kept, total in shards.values()):
                error = f"{key} invalid MXL1 split"
                require(users == stage and len(parts) == len(shards) and all(len(cells[p]) == 12 for p in shards), error)
                sources = {tuple(cells[p][7:]) for p in shards}
                require(len(sources) == 1, error)
                (q, full_k, full_n, full_span, rare), = sources
                ks, ns = zip(*(cells[p][3:5] for p in shards))
                # One validated source gives the rate and the stored length. The slices share one axis and fill the other.
                require(type(q) is type(size) is int and q / 4 in MXL1_RATES
                        and 2 * size == plane_bytes(full_k, full_n, full_span, rare)
                        and (set(ks) == {full_k} and sum(ns) == full_n or set(ns) == {full_n} and sum(ks) == full_k), error)
                for p, (kept, _) in shards.items():
                    words, k, n, span, exceptions = cells[p][1], *cells[p][3:7]
                    # A slice holds a subset of the source exponents. A source without exceptions has one or two of them.
                    require((span <= full_span if rare else span in (1, full_span) and exceptions == 0)
                            and type(words) is int and 2 * words == plane_bytes(k, n, span, exceptions) and kept * 64 == k * n * q, error)
                continue
        require(all(len(cell) == 3 for cell in cells.values()), f"{key} unexpected inventory")
        marker = key.endswith(".urtq1") and size == 1 and set(parts) == {0}
        ok = (set(how[p] for p in users) == {"external"} and users == stage or how[users[0]] == "held" and whole
              and (set(parts) == {size} or marker or users == stage and sum(parts) == size))
        require(ok, f"{key}: {parts} of {size} elements on {users} is not one complete tensor for stage {users[0][0]}")
    return {place: sum(cell[1] for cell in ledger.values()) for place, ledger in ranks}
