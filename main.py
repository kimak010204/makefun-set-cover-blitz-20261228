"""Exact minimum set cover: essential sets, packing bound, branch and bound."""
import os
import sys
sys.setrecursionlimit(10000)


def solve_one(universe_size, raw_masks):
    full = (1 << universe_size) - 1
    union = 0
    for mask in raw_masks:
        union |= mask
    if union != full:
        return -1
    # Dedupe, drop empties, drop dominated (subset of another) sets.
    # Uniform-size sets cannot properly dominate each other: skip the O(M^2).
    masks = list({m for m in raw_masks if m})
    sizes = [m.bit_count() for m in masks]
    if sizes and min(sizes) != max(sizes):
        masks.sort(key=lambda m: -m.bit_count())
        kept = []
        for mask in masks:
            dominated = False
            for other in kept:
                if mask & ~other == 0:
                    dominated = True
                    break
            if not dominated:
                kept.append(mask)
        masks = kept
    taken = 0
    uncovered = full
    # Essential sets: an element covered by exactly one set forces that set.
    while True:
        cover_count = [0] * universe_size
        sole = [-1] * universe_size
        for idx, mask in enumerate(masks):
            rest = mask & uncovered
            while rest:
                bit = rest & -rest
                elem = bit.bit_length() - 1
                cover_count[elem] += 1
                sole[elem] = idx
                rest ^= bit
        forced = -1
        rest = uncovered
        while rest:
            bit = rest & -rest
            elem = bit.bit_length() - 1
            if cover_count[elem] == 1:
                forced = sole[elem]
                break
            rest ^= bit
        if forced < 0:
            break
        taken += 1
        uncovered &= ~masks[forced]
        if not uncovered:
            return taken
    if not uncovered:
        return taken
    if taken:
        masks = [m & uncovered for m in masks]
        masks = list({m for m in masks if m})
        sizes = [m.bit_count() for m in masks]
        if sizes and min(sizes) != max(sizes):
            masks.sort(key=lambda m: -m.bit_count())
            kept = []
            for mask in masks:
                if not any(mask & ~other == 0 for other in kept):
                    kept.append(mask)
            masks = kept
    degree = [0] * universe_size
    conflict = [0] * universe_size
    covering = [[] for _ in range(universe_size)]
    for idx, mask in enumerate(masks):
        rest = mask
        while rest:
            bit = rest & -rest
            elem = bit.bit_length() - 1
            degree[elem] += 1
            conflict[elem] |= mask
            covering[elem].append(idx)
            rest ^= bit
    order = sorted(
        (e for e in range(universe_size) if (uncovered >> e) & 1),
        key=lambda e: degree[e],
    )
    max_gain = max(m.bit_count() for m in masks)

    def packing_lb(rest):
        count = 0
        candidates = rest
        for elem in order:
            if (candidates >> elem) & 1:
                count += 1
                candidates &= ~conflict[elem]
                if not candidates:
                    break
        return count

    def greedy(weight):
        rest = uncovered
        chosen = []
        while rest:
            best_idx = -1
            best_score = -1.0
            for idx, mask in enumerate(masks):
                gain_mask = mask & rest
                if not gain_mask:
                    continue
                if weight is None:
                    score = gain_mask.bit_count()
                else:
                    score = 0.0
                    bits = gain_mask
                    while bits:
                        bit = bits & -bits
                        score += weight[bit.bit_length() - 1]
                        bits ^= bit
                if score > best_score:
                    best_score = score
                    best_idx = idx
            chosen.append(best_idx)
            rest &= ~masks[best_idx]
        # Remove redundant sets, last chosen first.
        counts = [0] * universe_size
        for idx in chosen:
            bits = masks[idx]
            while bits:
                bit = bits & -bits
                counts[bit.bit_length() - 1] += 1
                bits ^= bit
        result = len(chosen)
        for idx in reversed(chosen):
            bits = masks[idx]
            redundant = True
            while bits:
                bit = bits & -bits
                if counts[bit.bit_length() - 1] < 2:
                    redundant = False
                    break
                bits ^= bit
            if redundant:
                result -= 1
                bits = masks[idx]
                while bits:
                    bit = bits & -bits
                    counts[bit.bit_length() - 1] -= 1
                    bits ^= bit
        return result

    lower = max(packing_lb(uncovered), -(-uncovered.bit_count() // max_gain))
    upper = greedy(None)
    if lower >= upper:
        return taken + upper
    weights = [1.0 / degree[e] if degree[e] else 0.0 for e in range(universe_size)]
    upper = min(upper, greedy(weights))
    if lower >= upper:
        return taken + upper
    best = [upper]
    seen = {}

    def dfs(rest, depth):
        if not rest:
            if depth < best[0]:
                best[0] = depth
            return
        if depth + 1 >= best[0]:
            return
        prev = seen.get(rest)
        if prev is not None and prev <= depth:
            return
        seen[rest] = depth
        if depth + (-(-rest.bit_count() // max_gain)) >= best[0]:
            return
        if depth + packing_lb(rest) >= best[0]:
            return
        chosen_elem = -1
        chosen_deg = 10 ** 9
        bits = rest
        while bits:
            bit = bits & -bits
            elem = bit.bit_length() - 1
            if degree[elem] < chosen_deg:
                chosen_deg = degree[elem]
                chosen_elem = elem
                if chosen_deg <= 2:
                    break
            bits ^= bit
        branches = []
        for idx in covering[chosen_elem]:
            gain = masks[idx] & rest
            branches.append((gain.bit_count(), gain))
        branches.sort(key=lambda item: -item[0])
        tried = []
        for _, gain in branches:
            if any(gain & ~other == 0 for other in tried):
                continue
            tried.append(gain)
            dfs(rest & ~gain, depth + 1)

    dfs(uncovered, 0)
    return taken + best[0]


def solve_text(text):
    data = list(map(int, text.split()))
    if not data:
        return ""
    pos = 1
    answers = []
    for _ in range(data[0]):
        if pos + 1 >= len(data):
            break
        universe_size, count = data[pos], data[pos + 1]
        pos += 2
        masks = []
        for _ in range(count):
            size = data[pos]
            pos += 1
            mask = 0
            for elem in data[pos:pos + size]:
                if 0 <= elem < universe_size:
                    mask |= 1 << elem
            pos += size
            masks.append(mask)
        answers.append(str(solve_one(universe_size, masks)))
    return "\n".join(answers) + ("\n" if answers else "")


def main():
    input_dir = "/input"
    names = []
    if os.path.isdir(input_dir):
        names = sorted(name for name in os.listdir(input_dir) if name.endswith(".in"))
    if names:
        os.makedirs("/output", exist_ok=True)
        for name in names:
            with open(os.path.join(input_dir, name), encoding="utf-8") as fh:
                result = solve_text(fh.read())
            out_name = name[:-3] + ".out"
            with open(os.path.join("/output", out_name), "w", encoding="utf-8") as fh:
                fh.write(result)
    else:
        sys.stdout.write(solve_text(sys.stdin.read()))


if __name__ == "__main__":
    main()
