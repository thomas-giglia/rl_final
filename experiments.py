"""
One Tile at a Time: all experiments in one overnight run
=========================================================
Trains PPO agents on the tile-track environment under every training condition
of the proposal, then tests each on the same 1000 random 32-tile tracks.

  python experiments.py --quick              2-minute check that everything works
  python experiments.py --hours 10           the overnight run
  python experiments.py --hours 10 --workers 6

How the overnight run is organised
  * Runs go to separate CPU cores (default: all cores but one).
  * Most important first: 5 seeds of tier 1 (the main hypotheses), then 5 seeds
    of tier 2, then 5 extra seeds of tier 1 if there is time. Each block goes
    seed by seed, so if time runs out every condition still has some seeds.
  * "Clean finish" = finishing the track without touching a wall. Finishing
    alone is too easy to separate the conditions (a contact only slows the car).
  * Before starting a run, the script estimates whether it can finish before
    --hours is up. If not, it is skipped, so the run ends on time.
  * Every finished run is saved in project_results/runs. If the computer
    restarts or you press Ctrl+C, run the same command again and it continues.
    Runs that were in progress start over.
  * Two computers: run with --split 1/2 on one and --split 2/2 on the other,
    then copy every file from one project_results/runs folder into the other.
    Copy any runs that are already done to both computers first, so neither
    repeats them.
  * On Windows the script keeps the computer from going to sleep while it runs.
    Keep it plugged in.

Then make the figures with:  python analyze.py
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"           # one core per run, before numpy is imported

import argparse
import glob
import json
import sys
import time
import traceback
import zlib
from concurrent.futures import ProcessPoolExecutor, FIRST_COMPLETED, wait

import numpy as np

import trackenv as te
from ppo import PPO

OUT = "project_results"
N_LOOP, LAPS = 500, 3
TEST_SEED, N_TEST, N_VAL, N_CHECK = 2026, 1000, 64, 48


# ------------------------------------------------------------- conditions --
def pairs_by_difficulty():
    """The 15 (angle, radius) pairs from easiest to hardest (Equation 1, ties:
    the smaller radius is harder)."""
    pairs = [(a, r) for a in te.ANGLES for r in te.RADII]
    return sorted(pairs, key=lambda p: (np.radians(p[0]) / p[1], -p[1]))


def tiles_of(pairs):
    return te.STRAIGHTS + [te.turn_id(a, r, d) for a, r in pairs for d in "LR"]


def conditions():
    P = pairs_by_difficulty()
    r = te.RADII
    rng = np.random.default_rng(7)
    rand = [[P[k] for k in sorted(rng.choice(15, 3, replace=False))] for _ in range(3)]
    C = {
        # tier 1: hypotheses H1, H2, H4
        "full":       dict(tier=1, tiles=te.ALL_TILES),
        "easiest6":   dict(tier=1, tiles=tiles_of(P[:3])),
        "hardest6":   dict(tier=1, tiles=tiles_of(P[-3:])),
        "spread6":    dict(tier=1, tiles=tiles_of([(30, r[0]), (60, r[2]), (90, r[4])])),
        "curriculum": dict(tier=1, schedule="performance"),
        # tier 2: the rest of Tasks 3-5
        "middle6":    dict(tier=2, tiles=tiles_of(P[6:9])),
        "gradual6":   dict(tier=2, tiles=tiles_of([(a, r[-1]) for a in te.ANGLES])),
        "tight6":     dict(tier=2, tiles=tiles_of([(a, r[0]) for a in te.ANGLES])),
        "straights":  dict(tier=2, tiles=te.STRAIGHTS),
        "curriculum_fixed": dict(tier=2, schedule="fixed"),
        "length4":    dict(tier=2, tiles=te.ALL_TILES, L=4, v0=(0, 40)),
        "length8":    dict(tier=2, tiles=te.ALL_TILES, L=8, v0=(0, 40)),
        "length16":   dict(tier=2, tiles=te.ALL_TILES, L=16, v0=(0, 40)),
        "random6a":   dict(tier=2, tiles=tiles_of(rand[0])),
        "random6b":   dict(tier=2, tiles=tiles_of(rand[1])),
        "random6c":   dict(tier=2, tiles=tiles_of(rand[2])),
        # round 2 (future work of the first report)
        "curriculum_hardfirst": dict(tier=3, schedule="performance", order="hard_first"),
        "curriculum_length":    dict(tier=3, schedule="performance", order="length"),
    }
    for c in C.values():
        c.setdefault("L", 32)
        c.setdefault("v0", (0, 0))
    return C


LENGTH_STAGES = (4, 8, 16, 32)


def curriculum_stages(order="easy_first"):
    """
    Training tasks of a curriculum, as (tiles, track length, start speeds).
      easy_first  straights plus the largest radius, then add the next largest
      hard_first  straights plus the smallest radius, then add the next smallest
      length      full library on 4, 8, 16, then 32-tile tracks. The short
                  stages start at random speeds as in Experiment 2, the last
                  stage is the target task (from rest).
    """
    if order == "length":
        return [(te.ALL_TILES, L, (0, 40) if L < 32 else (0, 0)) for L in LENGTH_STAGES]
    radii = list(te.RADII) if order == "hard_first" else list(te.RADII)[::-1]
    return [(tiles_of([(a, r) for a in te.ANGLES for r in sorted(radii[:k + 1])]), 32, (0, 0))
            for k in range(len(radii))]


def loop_test_pool(n=N_LOOP):
    """Separate tracks for the multi-lap test, with the first tiles copied past the
    finish so the car can be moved back to the start."""
    seqs = te.generate_loop_sequences(np.random.default_rng(TEST_SEED + 2), te.ALL_TILES, 32, n)
    return seqs, te.build_tracks(seqs, 32)


def loop_test(act, n=N_LOOP, laps=LAPS):
    seqs, pool = loop_test_pool(n)
    r = te.drive_tracks(act, pool, np.arange(n), laps=laps)
    return {f"loop_{k}": v for k, v in r.items()}


def test_pool():
    seqs = te.generate_sequences(np.random.default_rng(TEST_SEED), te.ALL_TILES, 32, N_TEST)
    return seqs, te.build_tracks(seqs, 32)


def val_pool():
    """Separate full-library tracks for the learning curves (not the test set)."""
    return te.make_pool(np.random.default_rng(TEST_SEED + 1), te.ALL_TILES, 32, N_VAL)


# --------------------------------------------------------------- training --
def train_run(name, seed, cfg, steps, n_envs=32, horizon=256, eval_every=250_000,
              kappa=0.8, check_every=100_000, quick=False):
    t0 = time.time()
    rng = np.random.default_rng([seed, 11])
    curr = cfg.get("schedule")
    stages = (curriculum_stages(cfg.get("order", "easy_first")) if curr
              else [(cfg["tiles"], cfg["L"], cfg["v0"])])
    n_pool = 60 if quick else 800

    def pool_for(st):
        return te.make_pool(rng, st[0], st[1], n_pool)

    stage, pool = 0, pool_for(stages[0])
    picker = lambda k: rng.integers(n_pool, size=k)
    env = te.VecEnv(n_envs, [seed, 3], pool, picker, stages[0][2])
    agent = PPO(te.OBS_DIM, 2, [seed, 5])
    vpool = val_pool()
    curve = {k: [] for k in ("steps", "clean", "completion", "progress", "lap_time", "contacts", "wall_s")}
    stage_steps = [0]

    def evaluate():
        r = te.drive_tracks(lambda o, e: agent.deterministic(o), vpool, np.arange(N_VAL))
        fin = r["finished"] > 0
        curve["steps"].append(done_steps)
        curve["clean"].append((fin & (r["contacts"] == 0)).mean())
        curve["completion"].append(fin.mean())
        curve["progress"].append(r["progress"].mean())
        curve["lap_time"].append(r["time"][fin].mean() if fin.any() else np.nan)
        curve["contacts"].append(r["contacts"].mean())
        curve["wall_s"].append(time.time() - t0)

    def stage_done(st):
        """Clean completion rate (finished, no wall contact) on held-out tracks of
        the current training task, from rest."""
        hp = te.make_pool(np.random.default_rng([seed, 99, stage]), st[0], st[1], N_CHECK)
        r = te.drive_tracks(lambda o, e: agent.deterministic(o), hp, np.arange(N_CHECK))
        return ((r["finished"] > 0) & (r["contacts"] == 0)).mean()

    obs = env.observe()
    done_steps, next_eval, next_check = 0, eval_every, check_every
    evaluate()
    D = te.OBS_DIM
    while done_steps < steps:
        B_obs = np.zeros((horizon, n_envs, D))
        B_act = np.zeros((horizon, n_envs, 2))
        B_lp, B_rew, B_val, B_done = (np.zeros((horizon, n_envs)) for _ in range(4))
        for t in range(horizon):
            agent.norm.update(obs)
            on = agent.norm(obs)
            a, lp = agent.act(on)
            v = agent.value(on)
            obs, rew, done, info = env.step(a)
            if info:      # every episode end is a time limit or the finish: bootstrap
                rew[info["ids"]] += agent.gamma * agent.value(agent.norm(info["final_obs"]))
            B_obs[t], B_act[t], B_lp[t], B_rew[t], B_val[t], B_done[t] = on, a, lp, rew, v, done
        last = agent.value(agent.norm(obs))
        adv, ret = agent.gae(B_rew, B_val, B_done, last)
        f = lambda x: x.reshape(horizon * n_envs, *x.shape[2:])
        agent.update(f(B_obs), f(B_act), f(B_lp), f(adv), f(ret))
        done_steps += horizon * n_envs

        if curr and stage < len(stages) - 1:
            advance = False
            if curr == "fixed":
                advance = done_steps >= steps * (stage + 1) / len(stages)
            elif done_steps >= next_check:
                next_check += check_every
                advance = stage_done(stages[stage]) >= kappa
            if advance:
                stage += 1
                stage_steps.append(done_steps)
                env.pool = pool_for(stages[stage])
                env.v0_range = stages[stage][2]
                env.reset(np.arange(n_envs))
                obs = env.observe()
        if done_steps >= next_eval:
            next_eval += eval_every
            evaluate()

    seqs, tp = test_pool()
    n = 60 if quick else N_TEST
    res = te.drive_tracks(lambda o, e: agent.deterministic(o), tp, np.arange(n), stats=True)
    return dict(name=name, seed=seed, steps=done_steps, wall_s=time.time() - t0,
                train_tiles=np.array(stages[-1][0]),
                stage_steps=np.array(stage_steps),
                **{f"curve_{k}": np.array(v) for k, v in curve.items()},
                **{f"test_{k}": np.asarray(v) for k, v in res.items()},
                **{f"policy_{k}": v for k, v in agent.state().items()})


def policy_from(d):
    """Deterministic policy from a saved run (the policy_* arrays)."""
    W = [d[f"policy_a{k}"] for k in range(3)]
    b = [d[f"policy_a{k}"] for k in range(3, 6)]
    mean, var = d["policy_norm_mean"], d["policy_norm_var"]

    def act(obs, env=None):
        x = np.clip((obs - mean) / np.sqrt(var + 1e-8), -5, 5)
        for k in range(3):
            x = x @ W[k] + b[k]
            if k < 2:
                x = np.tanh(x)
        return x
    return act


def save_npz(path, data):
    np.savez_compressed(path + ".tmp.npz", **data)
    os.replace(path + ".tmp.npz", path)


def worker(job):
    kind, name, seed, cfg, steps, quick, path, loop_path = job
    t0 = time.time()
    n_loop = 40 if quick else N_LOOP
    try:
        if kind == "train":
            out = train_run(name, seed, cfg, steps, quick=quick,
                            eval_every=50_000 if quick else 250_000,
                            check_every=20_000 if quick else 100_000)
            save_npz(path, out)
            clean = float(((out["test_finished"] > 0) & (out["test_contacts"] == 0)).mean())
        else:
            out = dict(np.load(path))
            clean = float("nan")
        save_npz(loop_path, loop_test(policy_from(out), n_loop))
        return kind, name, seed, time.time() - t0, clean, None
    except Exception:
        return kind, name, seed, 0.0, 0.0, traceback.format_exc()


# ------------------------------------------------------------------- plans --
# Round 2: target number of seeds per condition. Seeds that already exist (from
# round 1) are kept, so only the missing ones are trained.
ROUND2 = {"curriculum_hardfirst": 20, "curriculum_length": 20, "full": 20, "curriculum": 20,
          "tight6": 20, "length4": 20, "hardest6": 20, "length8": 10, "length16": 10}


def plan(round_, C, seeds, extra_seeds, scale):
    """The complete ordered list of (condition, seed) for a round, the same on
    every computer, before removing runs that already exist."""
    if round_ == 1:
        order = [(t, s) for t in (1, 2) for s in range(seeds)]
        order += [(1, s) for s in range(seeds, seeds + extra_seeds)]
        return [(n, s) for t, s in order for n in C if C[n]["tier"] == t]
    target = {n: max(1, round(k * scale)) for n, k in ROUND2.items()}
    # seed by seed, so that every condition has about as many seeds whenever it stops
    return [(n, s) for s in range(max(target.values())) for n in ROUND2 if s < target[n]]


# -------------------------------------------------------------- scheduling --
def keep_awake():
    if sys.platform == "win32":
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)


def benchmark(steps=16_384):
    """Seconds per million training steps on one core, measured on this computer."""
    t0 = time.time()
    train_run("bench", 0, dict(tiles=te.ALL_TILES, L=32, v0=(0, 0)), steps,
              eval_every=10 ** 9, quick=True)
    return (time.time() - t0) / steps * 1e6


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hours", type=float, default=10.0, help="stop starting runs that "
                    "would not finish within this many hours")
    ap.add_argument("--steps", type=int, default=8_000_000, help="environment steps per run")
    ap.add_argument("--round", type=int, default=2, choices=(1, 2),
                    help="1 = the runs of the first report, 2 = the follow-up runs")
    ap.add_argument("--seeds", type=int, default=5, help="round 1 only")
    ap.add_argument("--extra-seeds", type=int, default=5, help="round 1 only: more seeds "
                    "for tier 1, run last if there is time left")
    ap.add_argument("--seed-scale", type=float, default=1.0, help="round 2: multiply the "
                    "target number of seeds (20 for most conditions) by this")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--split", default="1/1", help="share the runs between computers: "
                    "'1/2' on one and '2/2' on the other, then merge the runs folders")
    ap.add_argument("--only", nargs="+", help="run only these conditions")
    ap.add_argument("--no-loop-tests", action="store_true",
                    help="do not run the multi-lap test on runs that are already done")
    ap.add_argument("--quick", action="store_true", help="tiny check, results mean nothing")
    args = ap.parse_args()
    out = OUT + ("_quick" if args.quick else "")
    if args.quick:
        args.steps, args.seed_scale = 60_000, 0.05
        args.only = args.only or ["full", "curriculum_hardfirst", "curriculum_length"]
    for sub in ("runs", "loops"):
        os.makedirs(os.path.join(out, sub), exist_ok=True)
    keep_awake()

    C = conditions()
    k, n_parts = (int(v) for v in args.split.split("/"))
    every = [(n, s) for n, s in plan(args.round, C, args.seeds, args.extra_seeds, args.seed_scale)
             if not args.only or n in args.only]
    mine = every[k - 1::n_parts]          # split the full list, so it is the same on every computer
    paths = lambda n, s: (os.path.join(out, "runs", f"{n}_seed{s}.npz"),
                          os.path.join(out, "loops", f"{n}_seed{s}.npz"))
    jobs = [("train", n, s, C[n], args.steps, args.quick, *paths(n, s))
            for n, s in mine if not os.path.exists(paths(n, s)[0])]
    done_before = len(mine) - len(jobs)
    # multi-lap tests of runs that are already trained (quick, so they go first)
    loop_jobs = []
    if not args.no_loop_tests:
        for f in sorted(glob.glob(os.path.join(out, "runs", "*_seed*.npz"))):
            n, s = os.path.basename(f)[:-4].rsplit("_seed", 1)
            if zlib.crc32(f"{n}_{s}".encode()) % n_parts == k - 1 and not os.path.exists(paths(n, int(s))[1]):
                loop_jobs.append(("loop", n, int(s), None, 0, args.quick, *paths(n, int(s))))
    with open(os.path.join(out, "conditions.json"), "w") as f:
        json.dump({n: {k: (list(v) if isinstance(v, (list, tuple)) else v)
                       for k, v in c.items()} for n, c in C.items()}, f, indent=1)
    np.save(os.path.join(out, "test_sequences.npy"), test_pool()[0])

    print("Measuring speed on this computer...", flush=True)
    per_m = benchmark()
    # several processes share memory bandwidth, and evaluation adds time
    est = per_m * args.steps / 1e6 * 1.35 + (60 if args.quick else 240)
    est_loop = 0.15 * est
    total = (len(jobs) * est + len(loop_jobs) * est_loop) / args.workers / 3600
    print(f"{len(loop_jobs)} multi-lap tests of finished runs (a few minutes each), then\n"
          f"about {est / 60:.0f} min per run, {len(jobs)} runs to do ({done_before} already "
          f"done), {args.workers} at a time: about {total:.1f} h for all of them.\n"
          f"Budget {args.hours:g} h. Runs that would not finish in time are skipped.", flush=True)

    t_start, deadline = time.time(), time.time() + args.hours * 3600
    durations, skipped, failed, finished = [], [], [], 0
    queue = loop_jobs + jobs
    with ProcessPoolExecutor(args.workers) as pool:
        running = {}
        while queue or running:
            while queue and len(running) < args.workers:
                job = queue.pop(0)
                expect = est_loop if job[0] == "loop" else (
                    np.median(durations) if len(durations) >= 3 else est)
                if time.time() + expect > deadline:
                    skipped.append(f"{job[1]} seed {job[2]}")
                    continue
                running[pool.submit(worker, job)] = job
            if not running:
                break
            fin, _ = wait(running, return_when=FIRST_COMPLETED)
            for fu in fin:
                running.pop(fu)
                kind, name, seed, wall, comp, err = fu.result()
                if err:
                    failed.append(f"{name} seed {seed}")
                    print(f"FAILED {name} seed {seed}:\n{err}", flush=True)
                    continue
                h = (time.time() - t_start) / 3600
                if kind == "loop":
                    print(f"[{h:5.2f} h] multi-lap test: {name:20s} seed {seed}", flush=True)
                    continue
                durations.append(wall)
                finished += 1
                print(f"[{h:5.2f} h] done {finished:3d}/{len(jobs)}: {name:20s} seed {seed}  "
                      f"clean finishes {100 * comp:5.1f}%  ({wall / 60:.0f} min)", flush=True)
    print(f"\nFinished {finished} runs in {(time.time() - t_start) / 3600:.2f} h.")
    if skipped:
        print(f"Skipped for time ({len(skipped)}): " + ", ".join(skipped))
    if failed:
        print("Failed: " + ", ".join(failed))
    print("Next: python analyze.py and python analyze_round2.py" + (" (both with --quick)" if args.quick else ""))


if __name__ == "__main__":
    main()
