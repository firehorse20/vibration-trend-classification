"""Vibration trend classification and onset estimation (make.fun entry).

Reads MAKEFUN_INPUT_DIR/*.in (UTF-8 JSON lines, `timestamps` + `values`),
writes MAKEFUN_OUTPUT_DIR/*.out (`label`, `onset_time`). Python 3.13
standard library only. Deterministic: same input bytes, same output bytes.

Method, all in log-amplitude space: separate low "floor" readings of
inactive periods; apply insufficient-data rules A/B (and C for a compact
2-5 reading tail at the end); fit block medians with step / rise /
constant / linear models via prefix sums; label spike (peak + recovery,
confirmed by a reading-level run whose peak is not its first reading, so
a restart transient is not mistaken for a spike), rise (post-change
slope or end-minus-start level), or persistent step; onset by a local
trigger scan from two blocks before the coarse split, with a continued-
rise test for rises so pre-onset drift is not mistaken for the onset.
"""
import glob
import json
import math
import os

LOG = math.log


def med(xs):
    s = sorted(xs)
    n = len(s)
    if not n:
        return 0.0
    m = n // 2
    return s[m] if n % 2 else 0.5 * (s[m - 1] + s[m])


def mad_sigma(xs):
    if not xs:
        return 0.0
    c = med(xs)
    return 1.4826 * med([abs(x - c) for x in xs])


def floor_active(t, v):
    """Return (active indices, log values). Low floor readings (inactive
    periods) are excluded; everything else is active."""
    n = len(t)
    lv = [LOG(x) for x in v]
    slv = sorted(lv)
    omed = med(slv)
    gaps = [(slv[i] - slv[i - 1], i) for i in range(1, n)
            if slv[i] - slv[i - 1] > 0.35]
    gaps.sort(key=lambda g: -g[0])
    for _g, i in gaps:
        lmed = med(slv[:i])
        hmed = med(slv[i:])
        # low cluster far below the high cluster; a real high population
        # must exist (one or two glitches are not one)
        if math.exp(lmed) >= 0.35 * math.exp(hmed) or n - i < 3:
            continue
        # a lone high glitch makes a big gap whose low side is the bulk:
        # reject unless the separation is very strong or the low level is
        # absolutely floor-like
        if not (lmed < omed - 0.9 or math.exp(lmed) < 0.12 * math.exp(hmed)
                or math.exp(lmed) < 0.15):
            continue
        thr = 0.5 * (slv[i - 1] + slv[i])
        low_idx = [j for j in range(n) if lv[j] < thr]
        m = len(low_idx)
        ratio = math.exp(lmed) / math.exp(hmed)
        if low_idx == list(range(m)):
            # a low prefix may be a genuine pre-step baseline, so demand
            # a much stronger separation (or an absolutely floor-like level)
            if ratio < 0.12 or math.exp(lmed) < 0.15:
                return [j for j in range(n) if lv[j] >= thr], lv
            continue
        # suffix, or interleaved / middle block: it is a floor
        return [j for j in range(n) if lv[j] >= thr], lv
    return list(range(n)), lv


def glitch_flags(ay):
    """A reading > 0.7 log above the median of its +-3 active neighbours,
    and isolated: fewer than 2 neighbours are similarly high. A narrow
    spike's peak has elevated company, so it is not a glitch."""
    n = len(ay)
    out = [False] * n
    for i in range(n):
        nb = [ay[j] for j in range(max(0, i - 3), min(n, i + 4)) if j != i]
        if nb and ay[i] - med(nb) > 0.7:
            if sum(1 for y in nb if y > ay[i] - 0.35) < 2:
                out[i] = True
    return out


class Fits:
    """Prefix sums for O(1) constant / linear SSE over any segment."""

    def __init__(self, xs, ys):
        n = len(xs)
        self.px = [0.0] * (n + 1)
        self.py = [0.0] * (n + 1)
        self.pxx = [0.0] * (n + 1)
        self.pyy = [0.0] * (n + 1)
        self.pxy = [0.0] * (n + 1)
        for i in range(n):
            self.px[i + 1] = self.px[i] + xs[i]
            self.py[i + 1] = self.py[i] + ys[i]
            self.pxx[i + 1] = self.pxx[i] + xs[i] * xs[i]
            self.pyy[i + 1] = self.pyy[i] + ys[i] * ys[i]
            self.pxy[i + 1] = self.pxy[i] + xs[i] * ys[i]

    def _s(self, a, b):
        m = b - a
        return (m, self.px[b] - self.px[a], self.py[b] - self.py[a],
                self.pxx[b] - self.pxx[a], self.pyy[b] - self.pyy[a],
                self.pxy[b] - self.pxy[a])

    def sse_const(self, a, b):
        m, _sx, sy, _sxx, syy, _sxy = self._s(a, b)
        return max(0.0, syy - sy * sy / m) if m > 0 else 0.0

    def sse_lin(self, a, b):
        m, sx, sy, sxx, syy, sxy = self._s(a, b)
        if m <= 1:
            return 0.0
        sxx_c = sxx - sx * sx / m
        sxy_c = sxy - sx * sy / m
        syy_c = syy - sy * sy / m
        if sxx_c <= 1e-12:
            return max(0.0, syy_c)
        return max(0.0, syy_c - sxy_c * sxy_c / sxx_c)

    def slope(self, a, b):
        m, sx, sy, sxx, _syy, sxy = self._s(a, b)
        if m <= 1:
            return 0.0
        sxx_c = sxx - sx * sx / m
        if sxx_c <= 1e-12:
            return 0.0
        return (sxy - sx * sy / m) / sxx_c

    def lin_value_at(self, a, b, xq):
        m, sx, sy, _sxx, _syy, _sxy = self._s(a, b)
        if m <= 0:
            return 0.0
        return sy / m + self.slope(a, b) * (xq - sx / m)


def rule_c(at, ay, glitch, bm, bc, b0, sig0):
    """Rule C: a clear upward departure only at the very end, 2-5
    elevated active readings (glitches excluded), compact in time, not
    a decaying transient and not a return to an earlier high regime."""
    na = len(at)
    if na < 15:
        return False
    tail = []
    i = na - 1
    while i >= 0:
        if glitch[i]:
            i -= 1
            continue
        if ay[i] > b0 + 0.08:
            tail.append(i)
            i -= 1
        else:
            break
    tail.reverse()
    if len(tail) < 2 or len(tail) > 5:
        return False
    tmed = med([ay[j] for j in tail])
    if tmed < b0 + max(0.15, 2.5 * sig0):
        return False
    pre_i = tail[0] - 1
    while pre_i >= 0 and glitch[pre_i]:
        pre_i -= 1
    if pre_i < 0 or abs(ay[pre_i] - b0) > 0.12:
        return False
    if ay[tail[0]] > ay[tail[-1]] + 0.15:
        return False
    t0 = at[tail[0]]
    for j in range(len(bm)):
        if bc[j] < t0 and bm[j] > b0 + 0.15 and abs(bm[j] - tmed) < 0.12:
            return False
    return at[-1] - 0.5 * (at[pre_i] + at[tail[0]]) < 7.0


def find_spike_run(at, ay, b0, glitch):
    """A run of >=3 readings > b0+0.25 spanning >=3 days, peak > b0+0.35,
    peak not at the run start (a transient only decays), followed by >=5
    readings whose median is within 0.25 of b0, with >=6 readings before
    it. Returns the run's start reading index, or None."""
    na = len(at)
    i = 0
    while i < na:
        if glitch[i] or ay[i] <= b0 + 0.25:
            i += 1
            continue
        j = i
        while j < na and not glitch[j] and ay[j] > b0 + 0.25:
            j += 1
        run = list(range(i, j))
        if len(run) >= 3 and at[run[-1]] - at[run[0]] >= 3.0:
            if max(ay[q] for q in run) > b0 + 0.35:
                pk = max(range(len(run)), key=lambda q: ay[run[q]])
                if pk != 0 and i >= 6 and j + 5 <= na:
                    after = [ay[q] for q in range(j, min(na, j + 8))]
                    if len(after) >= 5 and abs(med(after) - b0) < 0.25:
                        return i
        i = j if j > i else i + 1
    return None


def find_onset(at, ay, glitch, s, k, b0, sig_pre, is_rise, rise_slope):
    """Local trigger scan from two blocks before the coarse split.
    Returns (onset, pre_count, pre_span, post_count, post_span) or
    (None, 0, 0.0, 0, 0.0)."""
    na = len(at)
    if is_rise:
        thr_l = b0 + max(0.08, 1.2 * sig_pre)
    else:
        thr_l = b0 + max(0.10, 1.2 * sig_pre)
    start = max(0, (s - 2) * k)
    for i in range(start, na):
        if glitch[i] or ay[i] <= thr_l:
            continue
        if 0 < i < na - 1:
            if (ay[i - 1] < b0 + max(0.05, sig_pre)
                    and ay[i + 1] < b0 + max(0.05, sig_pre)):
                continue
        nxt = [ay[q] for q in range(i + 1, min(na, i + 5))]
        gap_before = at[i] - at[i - 1] if i > 0 else 0.0
        ok = sum(1 for y in nxt if y > thr_l) >= 3
        if not ok and gap_before > 3.0 and nxt and med(nxt) > thr_l:
            ok = True
        if not ok:
            continue
        if is_rise and i + 10 < na:
            w1 = [ay[q] for q in range(i, min(na, i + 5))]
            w2 = [ay[q] for q in range(i + 5, min(na, i + 15))]
            t1 = med([at[q] for q in range(i, min(na, i + 5))])
            t2 = med([at[q] for q in range(i + 5, min(na, i + 15))])
            if med(w2) - med(w1) <= max(0.12, 0.7 * rise_slope * (t2 - t1)):
                continue
        onset = at[0] if i == 0 else 0.5 * (at[i - 1] + at[i])
        pre = [x for x in at if x < onset]
        post = [x for x in at if x >= onset]
        return (onset, len(pre),
                pre[-1] - pre[0] if len(pre) > 1 else 0.0,
                len(post),
                post[-1] - post[0] if len(post) > 1 else 0.0)
    return None, 0, 0.0, 0, 0.0


def fallback_onset(at, ay, s, k, is_rise):
    """Reading-level SSE split in a window around the coarse split."""
    na = len(at)
    lo = max(1, (s - 2) * k)
    hi = min(na - 1, (s + 2) * k)
    if hi - lo < 3:
        lo, hi = 1, na - 1
    f = Fits(at, ay)
    best = None
    best_sse = None
    for m in range(lo, hi):
        sse = (f.sse_const(0, m) + f.sse_lin(m, na) if is_rise
               else f.sse_const(0, m) + f.sse_const(m, na))
        if best_sse is None or sse < best_sse:
            best_sse, best = sse, m
    if best is None:
        return None
    return 0.5 * (at[best - 1] + at[best])


def classify(t, v):
    active, lv = floor_active(t, v)
    at = [t[i] for i in active]
    ay = [lv[i] for i in active]
    na = len(at)
    if na < 15:
        return "insufficient_data", None
    if at[-1] - at[0] < 14.0:
        return "insufficient_data", None
    glitch = glitch_flags(ay)

    k = max(5, min(12, na // 12))
    w = (na + k - 1) // k
    if w >= 2 and na - (w - 1) * k < 3:
        w -= 1
    bm = []
    bc = []
    for j in range(w):
        bm.append(med(ay[j * k:(j + 1) * k]))
        bc.append(med(at[j * k:(j + 1) * k]))
    res = []
    for j in range(w):
        for y in ay[j * k:(j + 1) * k]:
            res.append(abs(y - bm[j]))
    sig0 = max(0.03, 1.4826 * med(res)) if res else 0.06

    f = Fits(bc, bm)
    sse0 = f.sse_const(0, w)
    slin = f.sse_lin(0, w)
    best_ss = None
    best_s = None
    for s in range(1, w):
        sse = f.sse_const(0, s) + f.sse_const(s, w)
        if best_ss is None or sse < best_ss:
            best_ss, best_s = sse, s
    best_sr = None
    best_rs = None
    for s in range(1, w - 1):
        sse = f.sse_const(0, s) + f.sse_lin(s, w)
        if best_sr is None or sse < best_sr:
            best_sr, best_rs = sse, s
    if best_sr is None:
        best_sr, best_rs = best_ss, best_s

    peak_all = max(bm)
    end_all = med(bm[-2:])
    b0_gate = med(bm[:best_s])
    step_shift = med(bm[best_s:]) - med(bm[:best_s])
    rise_shift = f.lin_value_at(best_rs, w, bc[-1]) - med(bm[:best_rs])
    gate = ((best_ss < 0.6 * sse0 and step_shift > 0.12) or
            (best_sr < 0.6 * sse0 and rise_shift > 0.12) or
            (min(best_ss, best_sr) < 0.6 * sse0 and peak_all - end_all > 0.25
             and peak_all - b0_gate > 0.25))
    gate = gate and slin > 1.5 * min(best_ss, best_sr)

    s = None
    label = None
    is_rise = False
    if gate:
        s = best_rs if best_sr < 0.8 * best_ss else best_s
        b0 = med(bm[:s])
        post_b = bm[s:]
        start_level = med(post_b[1:3]) if len(post_b) >= 2 else post_b[0]
        nend = 2 if len(post_b) >= 4 else 1
        end_level = med(post_b[-nend:])
        peak_level = max(post_b)
        slope_post = f.slope(s + 1, w) if len(post_b) >= 3 else 0.0
        n_elev = sum(1 for y in post_b if y > b0 + 0.25)
        if (peak_level - end_level > 0.25
                and end_level - b0 < 0.6 * (peak_level - b0)
                and (n_elev >= 2
                     or find_spike_run(at, ay, b0, glitch) is not None)):
            label = "spike_recovery"
        elif slope_post > 0.015 or end_level - start_level > 0.25:
            label = "sustained_rise"
            is_rise = True
        elif end_level - b0 > 0.12:
            label = "step_stable"
    if label is None:
        b0_all = med(bm)
        sp = find_spike_run(at, ay, b0_all, glitch)
        if sp is not None:
            s = sp // k
            label = "spike_recovery"
    if label is None:
        if rule_c(at, ay, glitch, bm, bc, med(bm), sig0):
            return "insufficient_data", None
        return "no_change", None

    b0 = med(bm[:s])
    pre_vals = [ay[i] for i in range(min(na, s * k))]
    sig_pre = max(mad_sigma(pre_vals) if len(pre_vals) >= 3 else sig0, 0.03)
    rise_slope = f.slope(best_rs, w) if is_rise else 0.0
    onset, pc, ps, qc, qs = find_onset(at, ay, glitch, s, k, b0, sig_pre,
                                       is_rise, rise_slope)
    if onset is None:
        onset = fallback_onset(at, ay, s, k, is_rise)
        if onset is None:
            return "no_change", None
        pre = [x for x in at if x < onset]
        post = [x for x in at if x >= onset]
        pc = len(pre)
        ps = pre[-1] - pre[0] if len(pre) > 1 else 0.0
        qc = len(post)
        qs = post[-1] - post[0] if len(post) > 1 else 0.0
    # confirmation (looser than the rules, to allow for onset error)
    if pc < 5 or ps < 7.0 or qc < 6 or qs < 10.0:
        if rule_c(at, ay, glitch, bm, bc, b0, sig0):
            return "insufficient_data", None
        return "no_change", None
    return label, onset


def main():
    idir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    odir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(odir, exist_ok=True)
    for path in sorted(glob.glob(os.path.join(idir, "*.in"))):
        stem = os.path.splitext(os.path.basename(path))[0]
        try:
            with open(path, "r", encoding="utf-8") as fh:
                data = json.loads(fh.read())
            label, onset = classify(data["timestamps"], data["values"])
            if onset is not None:
                onset = round(float(onset), 4)
        except Exception:
            label, onset = "no_change", None
        out = {"label": label, "onset_time": onset}
        with open(os.path.join(odir, stem + ".out"), "w",
                  encoding="utf-8") as fh:
            fh.write(json.dumps(out, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
