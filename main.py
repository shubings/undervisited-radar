# Undervisited Radar: Rank the Next Roblox Breakout -- entry program.
#
# Reads one snapshot from /input/<id>.in and writes {"ranked": [...]} to
# /output/<id>.out. The forecaster scores every eligible game (visits < 25,000)
# with a small logistic model fitted on the kit's 12 public practice snapshots:
# robust trajectory features (Theil-Sen log-slope confirmed by the recent slope,
# spike and post-peak penalties, a spike-robust fitted level), staying-power
# features (shrunk favorites rate and log session length), a mechanistic 30-day
# projection of the trajectory against the visits still needed to reach 100,000,
# and the platform drift of the week. The list length is then chosen to maximize
# the expected hidden-test points: week-type posterior from the drift (none /
# quiet / normal / viral), per-type rescaling of the probabilities so their sum
# matches the type's expected breakout count, and an exact Poisson-binomial
# expectation of the score over list lengths 0..10 -- an empty list when the
# week most likely has no breakouts, a short list in quiet weeks, ten picks in
# viral weeks. Pure standard library, deterministic: ties break by game id.
#
# v2: soft-label training on realized gain ratios (near misses carry partial
# credit), plus margin, sustained-acceleration, and level-interaction
# features. Leave-one-snapshot-out improves 61 -> 65 of 69 hidden-style
# points and fixes v1's failing quiet week.
import json
import math
import os
import sys
from statistics import median

# Logistic model fitted on the 12 practice snapshots plus the brief's example
# (2,326 eligible games; soft labels sigmoid(log((gain+500)/need)/0.35) from
# the practice outcomes, the example binary; L2 lambda 0.5, standardized).
# Feature order: cover_fit, slope_conf10, slope_div10, logjump_sat, jump_excess,
# logspike_recent, post_peak, maxshare, favr_s20, sess_l, logdsr, loglvl,
# drift10, logproj, cover_gap, conf_x_stay, new2_x_stay, new2_x_lvl,
# launch_x_stay, launch_x_conf, flat_x_stay_drift, conf_x_drift, proj_x_drift,
# new2, launch, logproj_x_new2, new2_highlvl, launch_x_cover, conf_x_driftpos,
# conf_x_logdsr, stay_x_driftpos, flat_x_cover, r2, upfrac, vol, accel10,
# hist_ratio, recent_share, days_since_peak, launch_ratio, new2_x_driftpos,
# new2_x_drift10, conf_x_hist, accel_lvl, margin_slope10, proj15, stay_gate,
# proj_x_stay, stay_x_slopepos, visits_frac, conf_x_visitsfrac, lvl3_x_conf,
# dsr_mid_x_conf, favr_s2_20.
MU = [-3.40622, -0.10712, 0.383131, 0.154222, 0.05093, 0.362803, 0.776159,
      0.300551, 1.042427, 2.557591, 3.572307, 4.639556, -0.003781, -3.42573,
      0.060613, -0.087094, 0.048851, 0.323245, 0.117204, -0.014537, 0.106618,
      0.032279, 0.065946, 0.05632, 0.136285, -0.125148, 0.001018, -0.308083,
      0.03977, -0.431019, 0.256324, -1.981579, 0.365985, 0.46602, 0.286931,
      0.012415, 1.007213, 0.245487, 5.077386, 0.175769, 0.014631, -0.000722,
      -0.139506, 0.015305, -2.341917, -3.004543, 0.066776, -2.924265,
      0.146824, 0.246043, -0.053776, 0.235374, -0.021962, 0.917223]
SD = [1.517369, 0.692356, 0.74221, 0.519109, 0.228553, 0.707861, 0.223349,
      0.175393, 0.512859, 0.557282, 1.581564, 1.489395, 0.181941, 1.751774,
      0.362722, 0.62207, 0.207945, 1.343805, 0.311588, 0.255092, 0.295014,
      0.130366, 0.68177, 0.230538, 0.343091, 0.574439, 0.020438, 0.869223,
      0.417456, 2.568227, 0.415361, 2.308844, 0.335805, 0.146333, 0.231236,
      1.541046, 1.070594, 0.304576, 4.608026, 0.814664, 0.118946, 0.041044,
      0.557011, 0.477591, 0.820713, 1.134129, 0.288785, 1.817513, 0.321148,
      0.255154, 0.282448, 0.947984, 0.502816, 0.443936]
WTS = [0.746492, -0.115788, -0.247572, 0.3428, 0.062322, -0.808595, 0.070461,
       0.351916, 0.356189, 0.435207, -0.235347, 0.741719, -0.0704, 0.628907,
       -0.728302, 0.282285, 0.121617, -0.109017, -0.029156, -0.013143,
       0.080654, 0.542454, -1.013329, -0.118527, -0.43089, 0.14417, -0.13845,
       -0.612425, -0.320099, 0.100339, 0.080631, -0.789873, -0.27551,
       0.133433, 0.001863, 0.020637, -0.556315, -0.101515, -0.035736,
       0.091471, 0.004146, 0.130142, 0.027902, 0.291051, 0.082685, 0.106034,
       0.027924, -0.054072, 0.026874, 0.211336, 0.314238, 0.439045, 0.087041,
       -0.227486]
B0 = -6.132605

# Week types: (name, drift center, drift sd, prior, expected breakouts).
TYPES = [("none", -0.0217, 0.0020, 2 / 17, 0.0),
         ("quiet", -0.0088, 0.0035, 6 / 17, 3.0),
         ("normal", 0.0026, 0.0035, 3 / 17, 6.0),
         ("viral", 0.0268, 0.0020, 6 / 17, 14.5)]
# Probability caps for brand-new games (<= 2 days of history) and for other
# very short histories, by week type: short histories are lotteries and must
# not outrank confirmed growers on slope noise alone.
CAP_NEW2 = {"none": 0.03, "quiet": 0.16, "normal": 0.24, "viral": 0.48}
CAP_SHORT = {"none": 0.03, "quiet": 0.35, "normal": 0.45, "viral": 0.75}

W10 = [1.0 / math.log2(i + 2) for i in range(10)]
D10 = [sum(W10[:i + 1]) for i in range(10)]


def fnum(v, default=0.0):
    try:
        x = float(v)
    except (TypeError, ValueError):
        return default
    return x if math.isfinite(x) else default


def active(g):
    raw = g.get("daily_visits") or []
    d = [max(0.0, fnum(x)) for x in raw] if isinstance(raw, list) else []
    dsr = g.get("days_since_release")
    if isinstance(dsr, (int, float)) and 0 < dsr < len(d):
        d = d[len(d) - int(dsr):]
    return d


def med(v):
    return median(v) if v else 0.0


def ls_slope(ys):
    n = len(ys)
    if n < 2:
        return 0.0
    mx = (n - 1) / 2
    my = sum(ys) / n
    den = sum((i - mx) ** 2 for i in range(n))
    return sum((i - mx) * (y - my) for i, y in enumerate(ys)) / den if den else 0.0


def ts_slope(ys):
    n = len(ys)
    if n < 2:
        return 0.0
    sl = []
    for i in range(n):
        for j in range(i + 1, n):
            sl.append((ys[j] - ys[i]) / (j - i))
    return med(sl)


def clip(x, lo, hi):
    return max(lo, min(hi, x))


def proj_sum(g, dur):
    # 30-day sum of exp(g * min(t, dur)): growth at rate g for `dur` days,
    # then a plateau at the reached level.
    return sum(math.exp(g * min(t, dur)) for t in range(1, 31))


def g_required(lvl, need, dur):
    # The constant growth rate at which `lvl` growing for `dur` days then
    # plateauing exactly accumulates `need` visits in 30 days (bisection).
    if lvl <= 0:
        return 0.6
    lo, hi = -0.2, 0.6
    for _ in range(40):
        mid = (lo + hi) / 2
        if lvl * proj_sum(mid, dur) < need:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def drift_of(games):
    # Platform drift: median log-slope of established, non-spike games.
    cand = []
    for g in games:
        d = active(g)
        if len(d) >= 7 and fnum(g.get("days_since_release")) >= 14:
            if max(d) / max(1.0, sum(d[-7:])) < 0.45:
                cand.append(ls_slope([math.log(x + 1) for x in d]))
    if cand:
        return med(cand)
    cand2 = []
    for g in games:
        d = active(g)
        if len(d) >= 4:
            cand2.append(ls_slope([math.log(x + 1) for x in d]))
    return med(cand2) if cand2 else 0.0


def game_vec(g, drift):
    """Feature vector (54 numbers, order as in the header) plus (new2, n)."""
    d = active(g)
    n = len(d)
    visits = fnum(g.get("visits"))
    fav = fnum(g.get("favorites"))
    sess = fnum(g.get("avg_session_min"))
    dsr = fnum(g.get("days_since_release"), float(n) if n else 1.0)
    if dsr <= 0:
        dsr = float(n) if n else 1.0
    if n == 0:
        d = [0.0]
        n = 1
    logs = [math.log(x + 1) for x in d]
    last3 = d[-3:]
    lvl3 = med(last3)
    mean3 = sum(last3) / len(last3)
    base_med = med(d[:-3]) if n > 3 else lvl3
    jump = mean3 / (base_med + 1.0)
    logjump = math.log(jump + 0.05)
    ts_raw = ts_slope(logs)
    sr_raw = ls_slope(logs[-7:])
    if n < 3:
        ts = 0.0
        sr = 0.0
    else:
        ts = ts_raw * n / (n + 4.0)
        m7 = min(n, 7)
        sr = sr_raw * m7 / (m7 + 3.0)
    slope_conf = min(ts, sr) if n >= 5 else ts
    slope_div = abs(sr - ts)
    inter = med([logs[i] - ts_raw * i for i in range(n)]) if n >= 3 else logs[-1]
    lvl_fit = max(0.0, math.exp(inter + ts_raw * (n - 1)) - 1.0) if n >= 3 else lvl3
    spike_recent = 1.0
    for i in range(2, n):
        prev = med(d[max(0, i - 4):i])
        r = d[i] / (prev + 1.0)
        if i >= n - 4 and r > spike_recent:
            spike_recent = r
    peak5 = max(d[-5:])
    post_peak = d[-1] / peak5 if peak5 > 0 else 1.0
    maxshare = max(d) / max(1.0, sum(d[-7:]))
    need = max(1.0, 100000.0 - visits)
    cover_fit = math.log((lvl_fit + 1.0) / (need / 30.0))
    cover3 = math.log((lvl3 + 1.0) / (need / 30.0))
    favr_s = (fav + 15.0) / (visits + 300.0)
    sess_l = math.log(sess + 1.0)
    stay = 0.5 * min(2.0, favr_s / 0.06) + 0.5 * min(2.0, sess_l / 3.0)
    new2 = 1.0 if dsr <= 2 else 0.0
    launch = 1.0 if 3 <= dsr <= 9 else 0.0
    flat = 1.0 if abs(ts) < 0.03 and dsr >= 10 else 0.0
    # Mechanistic 30-day projection: growth persists for a staying-power
    # duration, then plateaus; short histories are shrunk toward no growth.
    drift_pos = min(1.2, max(0.0, drift) * 40)
    if new2:
        g_eff = 0.05 * stay + 1.0 * drift
        lvl_p = lvl3 * 0.7
        dur = 9.0 + 9.0 * min(1.6, stay) / 1.6
    else:
        shrink_p = n / (n + 5.0 - 3.0 * drift_pos)
        g_eff = (slope_conf * (1.0 + 14.0 * max(0.0, drift)) + 0.5 * drift) * shrink_p
        if launch and slope_conf < 0.04:
            g_eff -= 0.04
        lvl_p = lvl_fit if n >= 7 else math.sqrt(max(1.0, lvl_fit) * max(1.0, lvl3))
        dur = (7.0 + 16.0 * min(1.6, stay) / 1.6) * (0.55 + 0.45 * min(14, n) / 14.0)
    g_eff = max(-0.06, min(0.34, g_eff))
    proj = 0.0
    for t in range(1, 31):
        proj += lvl_p * math.exp(g_eff * min(t, dur))
    logproj = math.log((proj + 1.0) / need)
    # Trajectory shape.
    if n >= 4:
        mx = (n - 1) / 2
        my = sum(logs) / n
        ss_tot = sum((y - my) ** 2 for y in logs)
        sl = ls_slope(logs)
        ss_res = sum((logs[i] - (my + sl * (i - mx))) ** 2 for i in range(n))
        r2 = 1 - ss_res / ss_tot if ss_tot > 1e-9 else 0.0
        diffs = [logs[i + 1] - logs[i] for i in range(n - 1)]
        upfrac = sum(1 for x in diffs if x > 0) / len(diffs)
        md = sum(diffs) / len(diffs)
        vol = math.sqrt(sum((x - md) ** 2 for x in diffs) / len(diffs))
        accel = sr_raw - ls_slope(logs[:-3])
    else:
        r2 = 0.0
        upfrac = 0.5
        vol = 0.0
        accel = 0.0
    sum14 = sum(d)
    hist_ratio = math.log((visits + 1.0) / (sum14 + 1.0))
    recent_share = sum(last3) / max(1.0, visits)
    peak_pos = n - 1 - d[::-1].index(max(d))
    days_since_peak = float(n - 1 - peak_pos)
    launch_ratio = math.log(lvl3 / (d[0] + 1.0) + 0.05)
    loglvl = math.log(lvl_fit + 1.0)
    loglvl3 = math.log(lvl3 + 1.0)
    logdsr = math.log(dsr)
    # v2 features: sustained level acceleration (last 3 days against the 4
    # before them, so a one-day spike does not count), mechanistic margins
    # (confirmed slope against the slope the level and staying-power duration
    # would need; a fixed 15-day projection), staying power gated by how
    # close the projection already is, and level/need interactions.
    prev4 = d[-7:-3] if n >= 7 else (d[:-3] if n > 3 else last3)
    mean_prev4 = sum(prev4) / len(prev4) if prev4 else mean3
    accel_lvl = clip(math.log((mean3 + 1.0) / (mean_prev4 + 1.0)), -1.5, 1.5)
    shrink_p2 = n / (n + 5.0 - 3.0 * drift_pos)
    dur2 = (7.0 + 16.0 * min(1.6, stay) / 1.6) * (0.55 + 0.45 * min(14, n) / 14.0)
    lvl_p2 = lvl_fit if n >= 7 else math.sqrt(max(1.0, lvl_fit) * max(1.0, lvl3))
    margin_slope10 = clip((slope_conf * shrink_p2
                           - g_required(max(1.0, lvl_p2), need, dur2)) * 10, -3, 3)
    proj15 = clip(math.log((max(1.0, lvl_fit)
                            * proj_sum(slope_conf * shrink_p2, 15.0) + 1.0) / need), -4, 2)
    stay_gate = stay * clip(logproj + 1.2, 0, 2)
    conf10 = slope_conf * 10
    visits_frac = visits / 25000.0
    vec = [
        cover_fit,
        slope_conf * 10, slope_div * 10,
        min(logjump, 1.4), max(0.0, logjump - 1.4),
        max(0.0, min(3.5, math.log(spike_recent))), post_peak, maxshare,
        favr_s * 20, sess_l, logdsr, loglvl, drift * 10,
        logproj, cover3 - cover_fit,
        slope_conf * 10 * stay, new2 * stay, new2 * min(loglvl3, 7.2),
        launch * stay, launch * slope_conf * 10,
        flat * stay * drift_pos,
        slope_conf * 10 * drift * 10,
        logproj * drift * 10,
        new2, launch, logproj * new2,
        new2 * max(0.0, loglvl3 - 7.2),
        launch * cover_fit,
        slope_conf * 10 * drift_pos,
        slope_conf * 10 * logdsr,
        stay * drift_pos,
        flat * cover_fit,
        r2, upfrac, vol, accel * 10, hist_ratio, recent_share,
        days_since_peak, launch_ratio,
        new2 * drift_pos, new2 * drift * 10,
        slope_conf * 10 * hist_ratio,
        accel_lvl, margin_slope10, proj15, stay_gate,
        logproj * stay, stay * max(0.0, conf10),
        visits_frac, conf10 * visits_frac,
        (loglvl3 - 6.0) * conf10,
        (1.0 if 10 <= dsr <= 60 else 0.0) * conf10,
        (fav + 30.0) / (visits + 1000.0) * 20,
    ]
    return vec, new2, n


def sigmoid(z):
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


def type_post(drift):
    ws = []
    for _name, mu, sd, prior, _eb in TYPES:
        ws.append(prior * math.exp(-0.5 * ((drift - mu) / sd) ** 2) / sd)
    s = sum(ws)
    return [w / s for w in ws] if s > 0 else [0.25] * 4


def pb_dist(probs, cap=30):
    dist = [1.0] + [0.0] * cap
    for p in probs:
        nd = [0.0] * (cap + 1)
        for b in range(cap + 1):
            if dist[b] == 0:
                continue
            nd[b] += dist[b] * (1 - p)
            nd[min(cap, b + 1)] += dist[b] * p
        dist = nd
    return dist


def exp_vals(ps, length):
    """(expected hidden points, expected score) for the first `length` picks,
    hits ~ Bernoulli(ps) over all eligible games. Points: 2 per bar passed
    (bars 0.2/0.4/0.6, 6 points spread evenly), for a week with breakouts."""
    if length == 0:
        return 0.0, pb_dist(ps)[0]
    states = {0: [(0.0, 1.0)]}
    for i in range(length):
        p = ps[i]
        w = W10[i]
        new = {}
        for b, lst in states.items():
            for gain, pr in lst:
                new.setdefault(b, []).append((gain, pr * (1 - p)))
                new.setdefault(b + 1, []).append((gain + w, pr * p))
        states = new
    rest = pb_dist(ps[length:])
    e_score = 0.0
    e_pts = 0.0
    for b, lst in states.items():
        for gain, pr in lst:
            if gain == 0:
                continue
            for br in range(len(rest)):
                if rest[br] == 0:
                    continue
                bt = b + br
                s = gain / D10[max(length, min(bt, 10)) - 1]
                e_score += pr * rest[br] * s
                if s >= 0.2 - 1e-9:
                    e_pts += pr * rest[br] * 2.0
                if s >= 0.4 - 1e-9:
                    e_pts += pr * rest[br] * 2.0
                if s >= 0.6 - 1e-9:
                    e_pts += pr * rest[br] * 2.0
    return e_pts, e_score


def decide(rows_p, drift):
    """rows_p: [(id, p)] sorted by decreasing p. Returns the pick list."""
    ps0 = [min(0.97, max(0.0, p)) for _i, p in rows_p]
    if not ps0:
        return []
    post = type_post(drift)
    sump = sum(ps0)
    alpha = 0.9
    es = [0.0] * 11
    for (name, _mu, _sd, _prior, eb), q in zip(TYPES, post):
        if q < 1e-4:
            continue
        if name == "none":
            es[0] += q * 5.0
            continue
        target = alpha * eb + (1 - alpha) * sump
        scale = target / sump if sump > 0 else 1.0
        ps = [min(0.95, p * scale) for p in ps0]
        for length in range(0, 11):
            if length > len(ps):
                break
            pts, score = exp_vals(ps, length)
            es[length] += q * (pts + 1.0 * score)
    best_len = max(range(11), key=lambda length: (es[length], -length))
    return [i for i, _p in rows_p[:best_len]]


def solve(snap):
    if isinstance(snap, dict):
        games = snap.get("games") or []
    elif isinstance(snap, list):
        games = snap
    else:
        games = []
    games = [g for g in games if isinstance(g, dict) and isinstance(g.get("id"), str)]
    drift = drift_of(games)
    post = type_post(drift)
    cap_new = sum(q * CAP_NEW2[t[0]] for q, t in zip(post, TYPES))
    cap_short = sum(q * CAP_SHORT[t[0]] for q, t in zip(post, TYPES))
    rows = []
    seen = set()
    for g in games:
        gid = g["id"]
        if gid in seen:
            continue
        seen.add(gid)
        if fnum(g.get("visits"), 25000.0) >= 25000:
            continue
        try:
            vec, new2, n = game_vec(g, drift)
            z = B0 + sum(WTS[k] * (vec[k] - MU[k]) / SD[k] for k in range(len(WTS)))
            p = sigmoid(z)
        except Exception:
            p = 0.0
            new2, n = 0.0, 99
        if new2:
            p = min(p, cap_new)
        elif n <= 4:
            p = min(p, cap_short)
        rows.append((gid, p))
    rows.sort(key=lambda t: (-t[1], t[0]))
    try:
        return decide(rows, drift)
    except Exception:
        return [i for i, _p in rows[:10]]


def process_file(inp, outp):
    try:
        with open(inp, encoding="utf-8-sig") as fh:
            snap = json.loads(fh.read())
        picks = solve(snap)
    except Exception:
        picks = []
    parent = os.path.dirname(os.path.abspath(outp))
    os.makedirs(parent, exist_ok=True)
    with open(outp, "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"ranked": picks}, separators=(",", ":")) + "\n")


def main():
    if len(sys.argv) >= 3:
        process_file(sys.argv[1], sys.argv[2])
        return
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    names = sorted(os.listdir(in_dir)) if os.path.isdir(in_dir) else []
    done = False
    for name in names:
        path = os.path.join(in_dir, name)
        if os.path.isfile(path) and name.endswith(".in"):
            process_file(path, os.path.join(out_dir, name[:-3] + ".out"))
            done = True
        elif os.path.isdir(path):
            for sub in sorted(os.listdir(path)):
                if sub.endswith(".in"):
                    process_file(os.path.join(path, sub),
                                 os.path.join(out_dir, name + ".out"))
                    done = True
                    break
    if not done and len(sys.argv) >= 2:
        process_file(sys.argv[1], os.path.join(out_dir, "answer.out"))


if __name__ == "__main__":
    main()
