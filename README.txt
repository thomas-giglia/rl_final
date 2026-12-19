One Tile at a Time: curriculum learning on procedurally generated race tracks
Thomas Giglia and Ryan McClennen

Requirements: Python 3 with numpy and matplotlib (no PyTorch needed)
  python -m pip install numpy matplotlib

Files (keep them in one folder and run the commands from that folder)
  trackenv.py      tiles, track generator, car physics, rays, hand-coded driver
  ppo.py           PPO agent in plain numpy
  experiments.py   all training conditions, overnight scheduler
  analyze.py       figures and tables (round 1)
  analyze_round2.py  round 2 figures, tables and significance tests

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


ROUND 2 (follow-up experiments)
===============================
python experiments.py now runs round 2 by default (round 1: --round 1).

New conditions
  curriculum_hardfirst  performance-triggered curriculum in the opposite order:
                        straights plus the 15 m turns first, then add 25, 40,
                        65 and 100 m (same 0.8 clean-finish trigger)
  curriculum_length     performance-triggered growth of the track length:
                        4, 8, 16, then 32 tiles, full library throughout.
                        Short stages start at 0 to 40 m/s, the last stage from rest.

More seeds (target per condition, existing round 1 seeds are kept and reused)
  20: curriculum_hardfirst, curriculum_length, full, curriculum, tight6,
      length4, hardest6
  10: length8, length16
  Seeds are run in order (seed 10 of every condition before seed 11), so if
  you stop early every condition still has about the same number of seeds.
  --seed-scale 0.5 halves every target.
  The code gives exactly the same results as round 1 for the old conditions,
  so old and new seeds can be pooled.

Multi-lap test (looping tracks)
  After training, every agent drives 500 separate test tracks for 3 laps. When
  the car crosses the finish line it is moved back to the start with the same
  speed, heading and position relative to the walls, and its rays see the start
  of the track past the finish line. Laps 2 and 3 are "flying laps" with no
  standing start. Round 1 agents get this test too, from their saved policies,
  without retraining (these tests run first and take about a minute each).
  Results go to project_results/loops.

Running it on two computers
  1. Put the round 1 project_results folder (with runs/) on BOTH computers,
     next to the new code. This is what keeps old runs from being repeated.
  2. One computer:  python experiments.py --hours 12 --split 1/2
     Other:         python experiments.py --hours 12 --split 2/2
     Ctrl+C and the same command again resumes.
  3. Copy the runs/ and loops/ folders from the second computer into the first.
  4. python analyze_round2.py   (and python analyze.py for the round 1 figures)

Hypotheses for round 2 (write them down before looking at the results)
  H5  Hardest-first is better than easiest-first and than the full library,
      in learning speed and in the final clean finish rate.
  H6  With flying laps and 20 seeds, lap time differences between conditions
      become statistically significant.
  H7  The length curriculum keeps the fast learning of short tracks and
      reaches the lap times of full-length training.
Significance: permutation test on per-seed means, Holm-corrected over the
comparisons listed in analyze_round2.py (COMPARISONS). Change that list before
the results are in, not after.
