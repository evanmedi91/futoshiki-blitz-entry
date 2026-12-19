# Futoshiki solver: bitmask domains, constraint propagation, MRV search.
#
# Each cell's candidates are a bitmask (bit v set means value v is still
# possible).  Propagation repeats three deductions to a fixed point:
# a settled cell removes its value from its row and column, an
# inequality a < b trims a to values below b's largest candidate and b
# to values above a's smallest, and a value with only one home left in
# a row or column is placed there (hidden single).  Longest inequality
# chains also bound every cell before the search starts.  What
# propagation cannot settle, branching on the cell with the fewest
# candidates (MRV) finishes; every puzzle has exactly one solution.
import os
import sys

sys.setrecursionlimit(10000)


def solve_one(n, givens, inequalities):
    cells = n * n
    full = (1 << (n + 1)) - 2  # bits 1..n

    # Peers (same row or column) and units (each row, each column).
    peers = []
    for r in range(n):
        for c in range(n):
            peers.append(
                [r * n + k for k in range(n) if k != c]
                + [k * n + c for k in range(n) if k != r]
            )
    units = [[r * n + c for c in range(n)] for r in range(n)] + [
        [r * n + c for r in range(n)] for c in range(n)
    ]

    # Longest chain of inequalities through each cell bounds its value:
    # a cell with a chain of L cells below it holds at least L + 1, and
    # with U cells above it at most n - U.
    below = [[] for _ in range(cells)]  # cells that must be smaller
    above = [[] for _ in range(cells)]  # cells that must be larger
    for a, b in inequalities:
        below[b].append(a)
        above[a].append(b)

    def chain(graph, i, memo):
        if memo[i] < 0:
            memo[i] = 0
            best = 0
            for j in graph[i]:
                best = max(best, chain(graph, j, memo) + 1)
            memo[i] = best
        return memo[i]

    memo_below = [-1] * cells
    memo_above = [-1] * cells
    dom = []
    for i in range(cells):
        lo = chain(below, i, memo_below) + 1
        hi = n - chain(above, i, memo_above)
        mask = full & ((1 << (hi + 1)) - 1) & ~((1 << lo) - 1)
        if givens[i]:
            mask &= 1 << givens[i]
        dom.append(mask)

    def propagate(dom):
        """Apply every deduction to a fixed point; False on contradiction."""
        changed = True
        while changed:
            changed = False
            # Settled cells clear their value from row and column.
            for i in range(cells):
                d = dom[i]
                if d == 0:
                    return False
                if d & (d - 1) == 0:
                    for p in peers[i]:
                        if dom[p] & d:
                            dom[p] &= ~d
                            if dom[p] == 0:
                                return False
                            changed = True
            # Inequalities trim both ends.
            for a, b in inequalities:
                da, db = dom[a], dom[b]
                if da == 0 or db == 0:
                    return False
                max_b = db.bit_length() - 1
                min_a = (da & -da).bit_length() - 1
                new_a = da & ((1 << max_b) - 1)
                new_b = db & ~((1 << (min_a + 1)) - 1)
                if new_a != da:
                    if new_a == 0:
                        return False
                    dom[a] = new_a
                    changed = True
                if new_b != db:
                    if new_b == 0:
                        return False
                    dom[b] = new_b
                    changed = True
            # Hidden singles: a value with one home in a unit goes there.
            for unit in units:
                for v in range(1, n + 1):
                    bit = 1 << v
                    home = -1
                    for i in unit:
                        if dom[i] & bit:
                            if home >= 0:
                                home = -2
                                break
                            home = i
                    if home == -1:
                        return False
                    if home >= 0 and dom[home] != bit:
                        dom[home] = bit
                        changed = True
        return True

    def search(dom):
        if not propagate(dom):
            return None
        # Branch on the unsettled cell with the fewest candidates.
        pick, pick_count = -1, n + 1
        for i in range(cells):
            count = dom[i].bit_count()
            if 1 < count < pick_count:
                pick, pick_count = i, count
                if count == 2:
                    break
        if pick < 0:
            return dom
        rest = dom[pick]
        while rest:
            bit = rest & -rest
            rest ^= bit
            trial = dom[:]
            trial[pick] = bit
            solved = search(trial)
            if solved is not None:
                return solved
        return None

    solved = search(dom)
    return [solved[i].bit_length() - 1 for i in range(cells)]


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    name = next(n for n in os.listdir(in_dir) if n.endswith(".in"))
    with open(os.path.join(in_dir, name), "rb") as f:
        numbers = list(map(int, f.read().split()))
    pos = 0
    total = numbers[pos]
    pos += 1
    lines = []
    for _ in range(total):
        n, k = numbers[pos], numbers[pos + 1]
        pos += 2
        givens = numbers[pos : pos + n * n]
        pos += n * n
        inequalities = []
        for _ in range(k):
            r1, c1, r2, c2 = numbers[pos : pos + 4]
            pos += 4
            inequalities.append((r1 * n + c1, r2 * n + c2))
        grid = solve_one(n, givens, inequalities)
        for r in range(n):
            lines.append(" ".join(map(str, grid[r * n : (r + 1) * n])))
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, name[:-3] + ".out"), "w") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
