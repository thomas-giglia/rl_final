One Tile at a Time: curriculum learning on procedurally generated race tracks
Thomas Giglia and Ryan McClennen

Requirements: Python 3 with numpy and matplotlib (no PyTorch needed)
  python -m pip install numpy matplotlib

Files (keep them in one folder and run the commands from that folder)
  trackenv.py      tiles, track generator, car physics, rays, hand-coded driver
  ppo.py           PPO agent in plain numpy
  experiments.py   all training conditions, overnight scheduler
  analyze.py       figures and tables

Steps
  1. python trackenv.py               environment check (under a minute)
  2. python experiments.py --quick    full pipeline on a tiny budget (a few minutes)
     python analyze.py --quick
  3. python experiments.py --hours 10 the real run (Ctrl+C and rerun to resume)
  4. python analyze.py                figures and tables in project_results/figures

Conditions (5 seeds each, 8 million environment steps per run)
  Tier 1: full, easiest6, hardest6, spread6, curriculum (performance triggered)
  Tier 2: middle6, gradual6, tight6, random6a/b/c, straights,
          curriculum_fixed, length4, length8, length16
  Tier 3: 5 extra seeds of tier 1, if time is left
All are tested on the same 1000 random 32-tile tracks from the full library,
starting from rest.

Choices that differ from the proposal (mention them in the report)
  * Top speed 60 m/s (not 200), grip 25 m/s^2, radii 15, 25, 40, 65, 100 m,
    track width 12 m (narrow straight 7 m), 13 rays with 100 m range.
  * Reward = 0.02 per metre of progress - 0.005 per step - 0.5 per wall contact.
    Equation 4 has no progress term.
  * Wall contact halves the speed and turns the car parallel to the wall.
  * Main measure: clean finish rate, the share of tracks finished without any
    wall contact. Plain finishing is too easy (in tests every condition finished
    100% of tracks within 250,000 steps).
  * The performance-triggered curriculum moves on when the clean finish rate on
    48 held-out tracks of the current tile set reaches 0.8 (checked every
    100,000 steps). The fixed schedule adds a radius group every 1.6M steps.
  * Short-track conditions start each episode at a random speed of 0 to 40 m/s.
  * Three runout tiles follow every finish line so the rays never see open
    space. Reaching the finish ends the episode without a "terminal" state, so
    the agent is not rewarded for crossing it recklessly.
  * The policy's standard deviation is a learned parameter rather than a
    network output (the usual PPO setup).
  * Tracks are built tile by tile, backing up when a tile would cross the
    track, so tile choice is close to uniform but not exactly.
