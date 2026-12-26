import base64
import os
import zlib

_PARTITIONS = (
    ((1, 2, 5, 6, 9), (3, 4, 7, 8, 12), (10, 11, 13, 14, 15)),
    ((1, 2, 3, 5, 6), (4, 7, 8, 11, 12), (9, 10, 13, 14, 15)),
    ((1, 2, 3, 4, 5), (6, 7, 8, 9, 10), (11, 12, 13, 14, 15)),
    ((1, 5, 9, 13, 14), (2, 6, 10, 11, 15), (3, 4, 7, 8, 12)),
)


def _load_tables():
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "table.txt"), "rb") as fh:
        raw = zlib.decompress(base64.b64decode(fh.read()))
    resid = [raw[i << 20:(i + 1) << 20] for i in range(12)]
    base = 12 << 20
    lc = [raw[base + (i << 16):base + ((i + 1) << 16)] for i in range(8)]
    return resid, lc


_RESID, _LC = _load_tables()
_LC_ROW = _LC[:4]
_LC_COL = _LC[4:]

# Manhattan distance of each tile from each cell.
_MD = [[0] * 16 for _ in range(16)]
for _t in range(1, 16):
    _hr, _hc = divmod(_t - 1, 4)
    for _c in range(16):
        _r, _col = divmod(_c, 4)
        _MD[_t][_c] = abs(_r - _hr) + abs(_col - _hc)

# For each partition and tile: (group, index inside group).
_TILE_INFO = []
for _part in _PARTITIONS:
    _info = [None] * 16
    for _g, _group in enumerate(_part):
        for _i, _t in enumerate(_group):
            _info[_t] = (_g, _i)
    _TILE_INFO.append(_info)


def _build_transitions():
    trans = []
    for blank in range(16):
        row, col = divmod(blank, 4)
        neighbours = []
        if row > 0:
            neighbours.append(blank - 4)
        if row < 3:
            neighbours.append(blank + 4)
        if col > 0:
            neighbours.append(blank - 1)
        if col < 3:
            neighbours.append(blank + 1)
        entries = []
        tblank = col * 4 + row
        for nb in neighbours:
            nrow, ncol = divmod(nb, 4)
            tnb = ncol * 4 + nrow
            delta = blank - nb
            coeff_board = (1 << (4 * blank)) - (1 << (4 * nb))
            coeff_tboard = (1 << (4 * tblank)) - (1 << (4 * tnb))
            vertical = col == ncol
            if vertical:
                shift1, shift2 = 16 * row, 16 * nrow
                lc_tab1, lc_tab2 = _LC_ROW[row], _LC_ROW[nrow]
            else:
                shift1, shift2 = 16 * col, 16 * ncol
                lc_tab1, lc_tab2 = _LC_COL[col], _LC_COL[ncol]
            by_tile = [None] * 16
            for t in range(1, 16):
                # Partition 0 comes first on its own: its packed position is
                # the closed-set key, so a pruned child never needs the rest.
                g, i = _TILE_INFO[0][t]
                head = (delta << (g * 20 + 16 - 4 * i),
                        delta << (16 - 4 * i), g * 20, _RESID[g])
                rest = [_MD[t][blank] - _MD[t][nb]]
                for p in range(1, 4):
                    g, i = _TILE_INFO[p][t]
                    rest.append(delta << (g * 20 + 16 - 4 * i))
                    rest.append(delta << (16 - 4 * i))
                    rest.append(g * 20)
                    rest.append(_RESID[p * 3 + g])
                by_tile[t] = (head, tuple(rest))
            entries.append((
                nb, 4 * nb, coeff_board, coeff_tboard, vertical,
                shift1, shift2, lc_tab1, lc_tab2, tuple(by_tile),
            ))
        trans.append(tuple(entries))
    return tuple(trans)


_TRANS = _build_transitions()


def _initial_state(board):
    bits = 0
    tbits = 0
    blank = -1
    mdtot = 0
    pos = [0, 0, 0, 0]
    for cell, tile in enumerate(board):
        if tile:
            bits |= tile << (4 * cell)
            tbits |= tile << (4 * ((cell % 4) * 4 + cell // 4))
            mdtot += _MD[tile][cell]
            for p in range(4):
                g, i = _TILE_INFO[p][tile]
                pos[p] |= cell << (g * 20 + 16 - 4 * i)
        else:
            blank = cell
    rs = []
    for p in range(4):
        total = 0
        for g in range(3):
            chunk = (pos[p] >> (g * 20)) & 0xFFFFF
            total += _RESID[p * 3 + g][chunk]
        rs.append(total)
    lc = 0
    for r in range(4):
        lc += _LC_ROW[r][(bits >> (16 * r)) & 0xFFFF]
        lc += _LC_COL[r][(tbits >> (16 * r)) & 0xFFFF]
    return bits, tbits, blank, mdtot, lc, rs, pos


def solve(board):
    bits, tbits, blank, mdtot, lc, rs, pos = _initial_state(board)
    rs0, rs1, rs2, rs3 = rs
    pos0, pos1, pos2, pos3 = pos
    h0 = mdtot + 2 * max(rs0, rs1, rs2, rs3, lc)
    if h0 == 0:
        return 0
    root = (bits, tbits, blank, -1, mdtot, lc,
            rs0, rs1, rs2, rs3, pos0, pos1, pos2, pos3)
    # Lazy buckets: buckets[f] is None until that f is first used, then a
    # two-slot list [stacks_by_g, highest_g_still_open].  Each stack is the
    # LIFO list for one (f, g) pair, created only when a child lands there.
    buckets = [None] * (h0 + 64)
    root_stacks = [None] * 96
    root_stacks[0] = [root]
    buckets[h0] = [root_stacks, 0]
    closed = {pos0: 0}
    closed_get = closed.get
    cur_f = h0
    trans = _TRANS
    while True:
        bucket = buckets[cur_f] if cur_f < len(buckets) else None
        if bucket is None or bucket[1] < 0:
            cur_f += 1
            continue
        stacks = bucket[0]
        top = bucket[1]
        stack = stacks[top]
        if not stack:
            bucket[1] = top - 1
            continue
        entry = stack.pop()
        g = top
        (bits, tbits, blank, prev, mdtot, lc,
         rs0, rs1, rs2, rs3, pos0, pos1, pos2, pos3) = entry
        if g > closed_get(pos0, g):
            continue
        if mdtot == 0:
            return g
        f_parent = cur_f
        g_child = g + 1
        for (nb, shift_nb, coeff_board, coeff_tboard, vertical,
             shift1, shift2, lc_tab1, lc_tab2, by_tile) in trans[blank]:
            if nb == prev:
                continue
            tile = (bits >> shift_nb) & 15
            head, rest = by_tile[tile]
            pd0, cd0, go0, tab0 = head
            new_pos0 = pos0 + pd0
            if g_child >= closed_get(new_pos0, 999):
                continue
            (md_delta,
             pd1, cd1, go1, tab1,
             pd2, cd2, go2, tab2,
             pd3, cd3, go3, tab3) = rest
            chunk0 = (pos0 >> go0) & 0xFFFFF
            new_rs0 = rs0 - tab0[chunk0] + tab0[chunk0 + cd0]
            chunk1 = (pos1 >> go1) & 0xFFFFF
            new_rs1 = rs1 - tab1[chunk1] + tab1[chunk1 + cd1]
            new_pos1 = pos1 + pd1
            chunk2 = (pos2 >> go2) & 0xFFFFF
            new_rs2 = rs2 - tab2[chunk2] + tab2[chunk2 + cd2]
            new_pos2 = pos2 + pd2
            chunk3 = (pos3 >> go3) & 0xFFFFF
            new_rs3 = rs3 - tab3[chunk3] + tab3[chunk3 + cd3]
            new_pos3 = pos3 + pd3
            new_bits = bits + tile * coeff_board
            new_tbits = tbits + tile * coeff_tboard
            if vertical:
                src, new_src = bits, new_bits
            else:
                src, new_src = tbits, new_tbits
            new_lc = (lc
                      - lc_tab1[(src >> shift1) & 0xFFFF]
                      - lc_tab2[(src >> shift2) & 0xFFFF]
                      + lc_tab1[(new_src >> shift1) & 0xFFFF]
                      + lc_tab2[(new_src >> shift2) & 0xFFFF])
            new_md = mdtot + md_delta
            h = new_md + 2 * max(new_rs0, new_rs1, new_rs2, new_rs3, new_lc)
            f_child = g_child + h
            if h == 0 and f_child == f_parent:
                return g_child
            closed[new_pos0] = g_child
            child = (new_bits, new_tbits, nb, blank, new_md, new_lc,
                     new_rs0, new_rs1, new_rs2, new_rs3,
                     new_pos0, new_pos1, new_pos2, new_pos3)
            if f_child >= len(buckets):
                buckets.extend([None] * (f_child - len(buckets) + 16))
            bucket = buckets[f_child]
            if bucket is None:
                stacks = [None] * 96
                if g_child >= 96:
                    stacks.extend([None] * (g_child - 95))
                stacks[g_child] = [child]
                buckets[f_child] = [stacks, g_child]
            else:
                stacks = bucket[0]
                if g_child >= len(stacks):
                    stacks.extend([None] * (g_child - len(stacks) + 16))
                stack_child = stacks[g_child]
                if stack_child is None:
                    stacks[g_child] = [child]
                else:
                    stack_child.append(child)
                if g_child > bucket[1]:
                    bucket[1] = g_child
            if f_child < cur_f:
                cur_f = f_child


def main():
    names = os.listdir("/input")
    name = names[0]
    stem = name[:-3] if name.endswith(".in") else name
    with open(os.path.join("/input", name), "r") as fh:
        values = [int(x) for x in fh.read().split()]
    answers = []
    for start in range(0, len(values), 16):
        answers.append(str(solve(values[start:start + 16])))
    os.makedirs("/output", exist_ok=True)
    with open(os.path.join("/output", stem + ".out"), "w") as fh:
        fh.write("\n".join(answers) + "\n")


if __name__ == "__main__":
    main()
