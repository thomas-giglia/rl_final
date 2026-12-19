"""
Tile-track driving environment (proposal Section 3)
===================================================
32 tile types: a standard straight (S), a narrow straight (N), and 30 turns
(left/right x 30/60/90 degrees x five radii). A track is a sequence of tiles
joined end to end. The car sees the walls through distance rays only.

Everything is vectorized over many cars (one track each) with numpy, so a single
call to VecEnv.step advances every car by one time step.

Design choices that go beyond the proposal (all constants are at the top):
  * Top speed 60 m/s rather than 200 m/s. At 200 m/s the car would need about
    650 m to brake for a tight turn, far beyond what the rays can see.
  * The reward includes a progress term (Equation 4 alone has none):
        R = 0.02 * (metres of progress) - 0.005 - 0.5 * [wall contact]
  * Three extra "runout" tiles follow the finish line. The car never drives
    them, but the rays see them, so the finish does not look like open space.
  * Episodes also end if the car makes less than 2 m of progress in 10 s.

Run this file directly to check the environment:
  python trackenv.py      hand-coded driver on every tile type, speed test,
                          and a picture of a few random tracks
"""
import numpy as np

# --------------------------------------------------------------- constants --
DT = 0.1                       # s per step
V_MAX = 60.0                   # m/s
A_LAT = 25.0                   # m/s^2, grip limit for cornering
A_ENG = 12.0                   # m/s^2 at zero speed, falls linearly to 0 at V_MAX
A_BRK = 20.0                   # m/s^2 at full brake
K_MAX = 0.1                    # 1/m, tightest curvature the steering allows
HW, HW_NARROW = 6.0, 3.5       # half widths of the standard and narrow tiles
MARGIN = 1.0                   # the car touches a wall when within 1 m of it
STRAIGHT_LEN = 30.0
ANGLES = (30, 60, 90)
RADII = (15.0, 25.0, 40.0, 65.0, 100.0)
RAY_DEG = np.array([-90, -60, -40, -25, -12, -5, 0, 5, 12, 25, 40, 60, 90], float)
RAY_RANGE = 100.0
WINDOW = np.arange(-1, 9)      # tiles whose walls the rays can see, relative to the car's
SMAX = 30                      # wall segments per tile (arcs use one per 6 degrees)
RUNOUT = 3
R_PROGRESS, R_TIME, R_CONTACT = 0.02, 0.005, 0.5
CONTACT_SPEED = 0.5            # speed is multiplied by this on wall contact
STALL_STEPS, STALL_DIST = 100, 2.0
MIN_AVG_SPEED = 5.0            # time limit = track length / this
SEP, GAP = 15.0, 25.0          # generator: centrelines closer than SEP m that are more
                               # than GAP m apart along the track count as a crossing
OBS_DIM = len(RAY_DEG) + 4
N_TYPES = 32


# ------------------------------------------------------------- tile table --
def turn_id(angle, radius, direction):
    """direction 'L' or 'R'."""
    return 2 + (ANGLES.index(angle) * len(RADII) + RADII.index(radius)) * 2 + (direction == "R")


def _make_table():
    T = {k: [] for k in ("name", "kind", "length", "hw", "r", "d", "theta",
                         "segs", "pts", "pts_s", "exit", "a0")}
    nan = np.full((SMAX, 4), np.nan)

    def add(**kw):
        for k, v in kw.items():
            T[k].append(v)

    for name, h in (("S", HW), ("N", HW_NARROW)):
        L = STRAIGHT_LEN
        segs = nan.copy()
        walls = [(0, h, L, h), (0, -h, L, -h)]
        if h < HW:   # steps where the narrow tile meets standard tiles
            walls += [(0, h, 0, HW), (0, -h, 0, -HW), (L, h, L, HW), (L, -h, L, -HW)]
        segs[:len(walls)] = walls
        s = np.linspace(0, L, 9)
        add(name=name, kind=0, length=L, hw=h, r=0.0, d=0.0, theta=0.0, segs=segs,
            pts=np.c_[s, 0 * s], pts_s=s, exit=(L, 0.0, 0.0), a0=0.0)
    for a in ANGLES:
        for r in RADII:
            for d, dn in ((1, "L"), (-1, "R")):
                th = np.radians(a)
                a0 = -d * np.pi / 2
                cen = np.array([0.0, d * r])

                def point(phi, lat):
                    rho = r - d * lat
                    ang = a0 + d * phi
                    return cen + rho * np.c_[np.cos(ang), np.sin(ang)]

                nseg = int(np.ceil(a / 6))
                phi = np.linspace(0, th, nseg + 1)
                segs = nan.copy()
                for w, lat in enumerate((HW, -HW)):
                    p = point(phi, lat)
                    segs[w * nseg:(w + 1) * nseg] = np.c_[p[:-1], p[1:]]
                ns = max(3, int(np.ceil(r * th / 4)) + 1)
                ps = np.linspace(0, th, ns)
                ex = point(np.array([th]), 0)[0]
                add(name=f"{dn}{a}r{int(r)}", kind=1, length=r * th, hw=HW, r=r, d=float(d),
                    theta=th, segs=segs, pts=point(ps, 0), pts_s=r * ps,
                    exit=(ex[0], ex[1], d * th), a0=a0)
    out = {k: (np.array(v) if k not in ("pts", "pts_s", "name") else v) for k, v in T.items()}
    return out


TILE = _make_table()
TILE_NAMES = TILE["name"]
STRAIGHTS = [0, 1]
ALL_TILES = list(range(N_TYPES))


def difficulty(t):
    """Proposal Equation 1: angle (rad) / radius. Straights get 0."""
    return 0.0 if TILE["kind"][t] == 0 else TILE["theta"][t] / TILE["r"][t]


# --------------------------------------------------------- track generator --
def _rot(v, c, s):
    return np.c_[v[:, 0] * c - v[:, 1] * s, v[:, 0] * s + v[:, 1] * c]


def _one_sequence(rng, subset, n):
    while True:
        seq, pts, ss, stack = [], [], [], []
        p, psi, s0, fails = np.zeros(2), 0.0, 0.0, 0
        while len(seq) < n and fails < 400:
            t = int(rng.choice(subset))
            c, s = np.cos(psi), np.sin(psi)
            g = p + _rot(TILE["pts"][t], c, s)
            gs = s0 + TILE["pts_s"][t]
            ok = True
            if pts:
                P, S = np.concatenate(pts), np.concatenate(ss)
                d2 = ((g[:, None, :] - P[None]) ** 2).sum(-1)
                ok = not ((d2 < SEP ** 2) & (gs[:, None] - S[None] > GAP)).any()
            if ok:
                stack.append((p.copy(), psi, s0))
                seq.append(t)
                pts.append(g)
                ss.append(gs)
                ex = TILE["exit"][t]
                p = p + np.array([c * ex[0] - s * ex[1], s * ex[0] + c * ex[1]])
                psi += ex[2]
                s0 += TILE["length"][t]
            else:
                fails += 1
                if fails % 25 == 0 and seq:          # stuck: back up a few tiles
                    k = min(4, len(seq))
                    p, psi, s0 = stack[-k]
                    del seq[-k:], pts[-k:], ss[-k:], stack[-k:]
        if len(seq) == n:
            return seq


def generate_sequences(rng, subset, L, n_tracks):
    """Tile type sequences of L tiles plus RUNOUT tiles, with no crossings."""
    return np.array([_one_sequence(rng, subset, L + RUNOUT) for _ in range(n_tracks)])


LOOP_RUNOUT = 10   # copies of the first tiles placed after the finish of a looping track


def _crosses(seq):
    """True if the centre line of a tile sequence comes close to itself."""
    pts, ss, p, psi, s0 = [], [], np.zeros(2), 0.0, 0.0
    for t in seq:
        c, s = np.cos(psi), np.sin(psi)
        pts.append(p + _rot(TILE["pts"][t], c, s))
        ss.append(s0 + TILE["pts_s"][t])
        ex = TILE["exit"][t]
        p = p + np.array([c * ex[0] - s * ex[1], s * ex[0] + c * ex[1]])
        psi += ex[2]
        s0 += TILE["length"][t]
    P, S = np.concatenate(pts), np.concatenate(ss)
    d2 = ((P[:, None] - P[None]) ** 2).sum(-1)
    return bool(((d2 < SEP ** 2) & (np.abs(S[:, None] - S[None]) > GAP)).any())


def generate_loop_sequences(rng, subset, L, n_tracks):
    """
    Tracks for multi-lap tests. After the finish come copies of the first
    LOOP_RUNOUT tiles, so when the car crosses the finish line and is moved
    back to the start, everything its rays saw before the move is still there.
    """
    out = []
    while len(out) < n_tracks:
        seq = _one_sequence(rng, subset, L)
        full = seq + seq[:LOOP_RUNOUT]
        if not _crosses(full):
            out.append(full)
    return np.array(out)


def build_tracks(seqs, L):
    """Geometry for a batch of tracks (all the same length)."""
    seqs = np.asarray(seqs)
    T, n = seqs.shape
    P = {k: np.zeros((T, n)) for k in ("psi0", "length", "hw", "r", "d", "a0")}
    P["kind"] = TILE["kind"][seqs]
    P["type"] = seqs
    P["p0"], P["cen"] = np.zeros((T, n, 2)), np.zeros((T, n, 2))
    P["segs"] = np.zeros((T, n, SMAX, 4))
    p, psi = np.zeros((T, 2)), np.zeros(T)
    for j in range(n):
        t = seqs[:, j]
        c, s = np.cos(psi), np.sin(psi)
        P["p0"][:, j], P["psi0"][:, j] = p, psi
        for k in ("length", "hw", "r", "d"):
            P[k][:, j] = TILE[k][t]
        P["a0"][:, j] = psi + TILE["a0"][t]
        dr = TILE["d"][t] * TILE["r"][t]
        P["cen"][:, j] = p + np.c_[-s * dr, c * dr]
        sg = TILE["segs"][t]
        cc, sc = c[:, None], s[:, None]
        for q in (0, 2):
            x, y = sg[..., q], sg[..., q + 1]
            P["segs"][:, j, :, q] = p[:, :1] + cc * x - sc * y
            P["segs"][:, j, :, q + 1] = p[:, 1:] + sc * x + cc * y
        ex = TILE["exit"][t]
        p = p + np.c_[c * ex[:, 0] - s * ex[:, 1], s * ex[:, 0] + c * ex[:, 1]]
        psi = psi + ex[:, 2]
    P["cum"] = np.c_[np.zeros(T), np.cumsum(P["length"], 1)]
    P["finish"] = P["cum"][:, L]
    P["L"] = L
    P["n"] = n
    P["cap"] = np.ceil(P["finish"] / MIN_AVG_SPEED / DT).astype(int)
    return P


def make_pool(rng, subset, L, n_tracks):
    return build_tracks(generate_sequences(rng, subset, L, n_tracks), L)


# ------------------------------------------------------------- environment --
class VecEnv:
    """
    n cars, each on its own track from `pool`. After a car's episode ends it is
    put on the track given by `picker(k)` (k cars at a time) at a speed drawn
    from v0_range. All episode ends are time limits or the finish, never failure,
    so learners should bootstrap from the final observation (`final_obs`).
    """

    def __init__(self, n, seed, pool, picker, v0_range=(0.0, 0.0), stats=False, laps=1):
        self.n, self.rng = n, np.random.default_rng(seed)
        self.pool, self.picker, self.v0_range = pool, picker, v0_range
        z = lambda: np.zeros(n)
        self.x, self.y, self.psi, self.v, self.omega = z(), z(), z(), z(), z()
        self.s, self.prog, self.best = z(), z(), z()
        self.prev = np.zeros((n, 2))
        self.tr = np.zeros(n, int)
        self.i, self.t, self.best_t = (np.zeros(n, int) for _ in range(3))
        self.contacts, self.active = np.zeros(n, int), np.ones(n, bool)
        self.ray_dir = np.radians(RAY_DEG)
        self.stats, self.laps = stats, laps
        self.lap, self.lap_start = np.zeros(n, int), np.zeros(n, int)
        self.lap_times, self.lap_contacts = np.zeros((n, laps)), np.zeros((n, laps))
        if stats:
            self.tile_contacts, self.tile_entries = np.zeros(N_TYPES), np.zeros(N_TYPES)
            self.pair_contacts = np.zeros((N_TYPES, N_TYPES))
            self.pair_entries = np.zeros((N_TYPES, N_TYPES))
        self.reset(np.arange(n))

    # -- geometry helpers, vectorized over cars --
    def _g(self, key, tr, i):
        return self.pool[key][tr, i]

    def _local(self, tr, i, x, y):
        P = self.pool
        kind = P["kind"][tr, i]
        p0, psi0 = P["p0"][tr, i], P["psi0"][tr, i]
        c, s = np.cos(psi0), np.sin(psi0)
        dx, dy = x - p0[:, 0], y - p0[:, 1]
        s_st, lat_st = dx * c + dy * s, -dx * s + dy * c
        cen, a0 = P["cen"][tr, i], P["a0"][tr, i]
        r, d = P["r"][tr, i], P["d"][tr, i]
        ex, ey = x - cen[:, 0], y - cen[:, 1]
        phi = d * (np.mod(np.arctan2(ey, ex) - a0 + np.pi, 2 * np.pi) - np.pi)
        rho = np.hypot(ex, ey)
        arc = kind == 1
        s_ = np.where(arc, r * phi, s_st)
        lat = np.where(arc, d * (r - rho), lat_st)
        head = np.where(arc, psi0 + d * phi, psi0)
        return s_, lat, head

    def _global(self, tr, i, s, lat):
        P = self.pool
        arc = P["kind"][tr, i] == 1
        p0, psi0 = P["p0"][tr, i], P["psi0"][tr, i]
        c, sn = np.cos(psi0), np.sin(psi0)
        xs, ys = p0[:, 0] + s * c - lat * sn, p0[:, 1] + s * sn + lat * c
        r = np.where(arc, P["r"][tr, i], 1.0)
        d = P["d"][tr, i]
        ang = P["a0"][tr, i] + d * s / r
        rho = r - d * lat
        cen = P["cen"][tr, i]
        return (np.where(arc, cen[:, 0] + rho * np.cos(ang), xs),
                np.where(arc, cen[:, 1] + rho * np.sin(ang), ys))

    def rays(self):
        P = self.pool
        idx = np.clip(self.i[:, None] + WINDOW, 0, P["n"] - 1)
        S = P["segs"][self.tr[:, None], idx].reshape(self.n, -1, 4)
        ax, ay = S[..., 0] - self.x[:, None], S[..., 1] - self.y[:, None]
        ex, ey = S[..., 2] - S[..., 0], S[..., 3] - S[..., 1]
        ang = self.psi[:, None] + self.ray_dir
        dx, dy = np.cos(ang)[..., None], np.sin(ang)[..., None]
        ax, ay, ex, ey = ax[:, None], ay[:, None], ex[:, None], ey[:, None]
        with np.errstate(divide="ignore", invalid="ignore"):
            den = dx * ey - dy * ex
            t = (ax * ey - ay * ex) / den
            u = (ax * dy - ay * dx) / den
        ok = (t > 0) & (u >= 0) & (u <= 1)
        return np.minimum(np.where(ok, t, RAY_RANGE).min(-1), RAY_RANGE)

    def observe(self):
        return np.c_[self.rays() / RAY_RANGE, self.v / V_MAX, self.omega / 3.0, self.prev]

    # -- episode control --
    def reset(self, ids):
        if len(ids) == 0:
            return
        P = self.pool
        tr = np.asarray(self.picker(len(ids)))
        self.tr[ids] = tr
        self.i[ids] = 0
        self.x[ids], self.y[ids] = P["p0"][tr, 0, 0], P["p0"][tr, 0, 1]
        self.psi[ids] = P["psi0"][tr, 0]
        lo, hi = self.v0_range
        self.v[ids] = self.rng.uniform(lo, hi, len(ids)) if hi > lo else lo
        self.omega[ids] = 0
        self.prev[ids] = 0
        self.s[ids] = self.prog[ids] = self.best[ids] = 0
        self.t[ids] = self.best_t[ids] = self.contacts[ids] = 0
        self.lap[ids] = self.lap_start[ids] = 0
        self.lap_times[ids] = self.lap_contacts[ids] = 0
        if self.stats:
            np.add.at(self.tile_entries, P["type"][tr, 0], 1)

    def step(self, action):
        """Returns obs, reward, done, info. `info` has final_obs for the cars that
        finished (rows where done is True), and per-car episode results."""
        P = self.pool
        a = np.clip(action, -1, 1)
        steer, thr = a[:, 0], a[:, 1]
        v = self.v
        acc = np.where(thr >= 0, thr * A_ENG * (1 - v / V_MAX), thr * A_BRK)
        v_new = np.clip(v + acc * DT, 0, V_MAX)
        vm = 0.5 * (v + v_new)
        klim = A_LAT / np.maximum(vm * vm, 1e-6)
        kap = np.clip(steer * K_MAX, -klim, klim)
        dpsi = vm * kap * DT
        mid = self.psi + 0.5 * dpsi
        self.x += vm * np.cos(mid) * DT
        self.y += vm * np.sin(mid) * DT
        self.psi += dpsi
        self.v, self.omega, self.prev = v_new, vm * kap, a
        old_i = self.i.copy()

        tr = self.tr
        s, lat, head = self._local(tr, self.i, self.x, self.y)
        fwd = (s > P["length"][tr, self.i]) & (self.i < P["n"] - 1)
        back = (s < 0) & (self.i > 0)
        if fwd.any() or back.any():
            self.i += fwd.astype(int) - back.astype(int)
            s, lat, head = self._local(tr, self.i, self.x, self.y)
        start_wall = (s < 0) & (self.i == 0)
        s = np.maximum(s, 0)
        lim = P["hw"][tr, self.i] - MARGIN
        contact = np.abs(lat) > lim
        fix = contact | start_wall
        if fix.any():
            lat = np.clip(lat, -lim, lim)
            x, y = self._global(tr, self.i, s, lat)
            self.x, self.y = np.where(fix, x, self.x), np.where(fix, y, self.y)
            self.psi = np.where(contact, head, self.psi)
            self.v = np.where(contact, self.v * CONTACT_SPEED, self.v)
            self.v = np.where(start_wall, 0.0, self.v)
        self.s = s
        prog = P["cum"][tr, self.i] + s
        reward = R_PROGRESS * (prog - self.prog) - R_TIME - R_CONTACT * contact
        self.prog = prog
        self.t += 1
        self.contacts += contact & self.active
        self.lap_contacts[np.arange(self.n), self.lap] += contact & self.active
        if self.laps > 1:
            # lap finished but more to go: move the car back to the start, keeping
            # its speed and its position and heading relative to the track
            cross = (prog >= P["finish"][tr]) & (self.lap < self.laps - 1) & (self.i >= P["L"])
            if cross.any():
                ids = np.flatnonzero(cross)
                tri, io = tr[ids], self.i[ids]
                inew = io - P["L"]
                self.lap_times[ids, self.lap[ids]] = (self.t[ids] - self.lap_start[ids]) * DT
                x, y = self._global(tri, inew, s[ids], lat[ids])
                self.x[ids], self.y[ids] = x, y
                self.psi[ids] += P["psi0"][tri, inew] - P["psi0"][tri, io]
                self.i[ids] = inew
                prog[ids] -= P["finish"][tri]
                self.prog[ids] = prog[ids]
                self.best[ids] -= P["finish"][tri]
                self.lap[ids] += 1
                self.lap_start[ids] = self.t[ids]
        better = prog > self.best + STALL_DIST
        self.best = np.where(better, prog, self.best)
        self.best_t = np.where(better, self.t, self.best_t)

        if self.stats:
            act = self.active
            entered = act & (self.i > old_i) & (self.i < P["L"])
            ty = P["type"][tr, self.i]
            pty = P["type"][tr, np.maximum(self.i - 1, 0)]
            np.add.at(self.tile_entries, ty[entered], 1)
            np.add.at(self.pair_entries, (pty[entered], ty[entered]), 1)
            hit = act & contact & (self.i < P["L"])
            np.add.at(self.tile_contacts, ty[hit], 1)
            hp = hit & (self.i > 0)
            np.add.at(self.pair_contacts, (pty[hp], ty[hp]), 1)

        finished = (prog >= P["finish"][tr]) & (self.lap == self.laps - 1)
        if finished.any() and self.laps > 1:
            f = np.flatnonzero(finished)
            self.lap_times[f, self.laps - 1] = (self.t[f] - self.lap_start[f]) * DT
        done = finished | (self.t - self.best_t > STALL_STEPS) | (self.t >= P["cap"][tr] * self.laps)
        info = {}
        obs = self.observe()
        if done.any():
            ids = np.flatnonzero(done)
            info = dict(ids=ids, final_obs=obs[ids], finished=finished[ids], tracks=tr[ids].copy(),
                        steps=self.t[ids].copy(), contacts=self.contacts[ids].copy(),
                        progress=np.minimum(prog[ids] / P["finish"][tr[ids]], 1.0),
                        laps_done=self.lap[ids] + finished[ids],
                        lap_times=self.lap_times[ids].copy(), lap_contacts=self.lap_contacts[ids].copy())
            self.reset(ids)
            obs[ids] = self.observe()[ids]
        return obs, reward, done, info


def drive_tracks(act_fn, pool, tracks, n_envs=64, v0=0.0, stats=False, laps=1):
    """
    Drives each listed track once with the policy act_fn(obs, env) -> actions.
    Returns per-track arrays (in the order of `tracks`) and, with stats=True,
    contact and entry counts per tile type and per pair of consecutive types.
    """
    tracks = np.asarray(tracks)
    queue = list(range(len(tracks)))
    slot = np.full(n_envs, -1)

    def picker(k):
        out = []
        for _ in range(k):
            out.append(queue.pop(0) if queue else -1)
        out = np.array(out)
        picker.last = out
        return np.where(out >= 0, tracks[np.maximum(out, 0)], tracks[0])

    n_envs = min(n_envs, len(tracks))
    env = VecEnv(n_envs, 0, pool, picker, (v0, v0), stats, laps)
    slot = picker.last.copy()
    env.active = slot >= 0
    res = {k: np.zeros(len(tracks)) for k in ("finished", "steps", "contacts", "progress", "laps_done")}
    res["lap_times"], res["lap_contacts"] = np.zeros((len(tracks), laps)), np.zeros((len(tracks), laps))
    obs = env.observe()
    while (slot >= 0).any():
        obs, _, done, info = env.step(act_fn(obs, env))
        if info:
            for j, car in enumerate(info["ids"]):
                k = slot[car]
                if k >= 0:
                    for key in res:
                        res[key][k] = info[key][j]
            slot[info["ids"]] = picker.last
            env.active = slot >= 0
    res["time"] = res["steps"] * DT
    if stats:
        res.update(tile_contacts=env.tile_contacts, tile_entries=env.tile_entries,
                   pair_contacts=env.pair_contacts, pair_entries=env.pair_entries)
    return res


# ------------------------------------------------------- hand-coded driver --
def expert(obs, env):
    """Uses the track geometry (which the agents never see): pure pursuit on the
    centre line plus a braking plan for the coming turns."""
    P, tr = env.pool, env.tr
    v = env.v
    look = np.clip(0.6 * v, 6, 25)
    st = np.minimum(env.prog + look, P["cum"][tr, -1] - 1e-6)
    j = (P["cum"][tr, :-1] <= st[:, None]).sum(1) - 1
    tx, ty = env._global(tr, j, st - P["cum"][tr, j], np.zeros(env.n))
    dx, dy = tx - env.x, ty - env.y
    c, s = np.cos(env.psi), np.sin(env.psi)
    ly = -dx * s + dy * c
    kap = 2 * ly / np.maximum(dx * dx + dy * dy, 1.0)
    ahead = np.clip(env.i[:, None] + np.arange(8), 0, P["n"] - 1)
    r = P["r"][tr[:, None], ahead]
    vc = np.where(r > 0, np.sqrt(0.85 * A_LAT * np.maximum(r, 1e-9)), V_MAX)
    dist = np.maximum(P["cum"][tr[:, None], ahead] - env.prog[:, None], 0)
    vt = np.minimum(np.sqrt(vc ** 2 + 2 * 0.8 * A_BRK * dist).min(1), V_MAX)
    return np.c_[np.clip(kap / K_MAX, -1, 1), np.clip(0.5 * (vt - v), -1, 1)]


if __name__ == "__main__":
    import time
    rng = np.random.default_rng(0)
    print("Hand-coded driver on every tile type (straight, tile, straight, from rest):")
    seqs = np.array([[0, t, 0, 0, 0, 0] for t in ALL_TILES])
    res = drive_tracks(expert, build_tracks(seqs, 3), np.arange(N_TYPES), stats=True)
    bad = [TILE_NAMES[t] for t in ALL_TILES if res["tile_contacts"][t] or not res["finished"][t]]
    print("  tiles with a wall contact or no finish:", bad or "none")

    t0 = time.time()
    pool = make_pool(rng, ALL_TILES, 32, 200)
    print(f"\nGenerated 200 random 32-tile tracks in {time.time() - t0:.1f} s, "
          f"mean length {pool['finish'].mean():.0f} m")
    res = drive_tracks(expert, pool, np.arange(200), stats=True)
    print(f"Hand-coded driver: {100 * res['finished'].mean():.0f}% finished, "
          f"mean lap {res['time'].mean():.1f} s, {res['contacts'].mean():.2f} contacts per track")

    env = VecEnv(32, 0, pool, lambda k: rng.integers(200, size=k))
    t0, n = time.time(), 300
    for _ in range(n):
        env.step(rng.uniform(-1, 1, (32, 2)))
    print(f"Speed: {32 * n / (time.time() - t0):.0f} environment steps per second (32 cars, 1 core)")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    for ax, k in zip(axes.flat, range(6)):
        for j in range(pool["n"]):
            S = pool["segs"][k, j]
            col = "k" if j < 32 else "0.7"
            for x1, y1, x2, y2 in S[~np.isnan(S[:, 0])]:
                ax.plot([x1, x2], [y1, y2], color=col, lw=0.8)
        ax.plot(*pool["p0"][k, 0], "go")
        ax.set_aspect("equal")
        ax.set_title(f"Track {k}: {pool['finish'][k]:.0f} m (grey = runout)")
        ax.axis("off")
    fig.tight_layout()
    fig.savefig("example_tracks.png", dpi=110)
    print("Saved example_tracks.png")
