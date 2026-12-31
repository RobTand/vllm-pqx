"""Compare what the ranks of one engine did with every stored tensor. Input: PqxConfig.rank_ledger() of each rank."""

from .spec_ext import require


def reconcile(ranks):
    """ranks: [((pipeline stage, tensor rank, expert rank), ledger)]. Each tensor must be complete exactly once, or whole on
    every tensor rank of one pipeline stage. Returns the elements that each rank keeps, for a comparison with its live census."""
    keys = {frozenset(ledger) for _, ledger in ranks}
    require(len(keys) == 1 and len({place for place, _ in ranks}) == len(ranks), "the ranks do not describe one checkpoint")
    for key in next(iter(keys)):
        cells = {place: ledger[key] for place, ledger in ranks}
        size, = {stored for _, _, stored in cells.values()}
        how = {place: h for place, (h, _, _) in cells.items()}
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
            shards = [ledger[peer][1:] for p, ledger in ranks if how[p] == "held"]
            if any(kept != total for kept, total in shards):
                require(users == stage and len(parts) == len(shards) and all(0 < kept < total for kept, total in shards)
                        and all(n >= 46 and n % 2 == 0 for n in (*parts, size)), f"{key} invalid MXL1 split")
                continue
        marker = key.endswith(".urtq1") and size == 1 and set(parts) == {0}
        ok = (set(how[p] for p in users) == {"external"} and users == stage or how[users[0]] == "held" and whole
              and (set(parts) == {size} or marker or users == stage and sum(parts) == size))
        require(ok, f"{key}: {parts} of {size} elements on {users} is not one complete tensor for stage {users[0][0]}")
    return {place: sum(held for _, held, _ in ledger.values()) for place, ledger in ranks}
