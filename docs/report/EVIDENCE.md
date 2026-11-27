# Evidence and figure reproduction

This folder is a report package, not a new training run. Its measurements come from completed local artifacts selected in [report-config.json](report-config.json). All paper assets are stored here; the reusable renderer is [scripts/report_figures.py](../../scripts/report_figures.py).

## Package contents

| Path | Purpose |
| --- | --- |
| [README.md](README.md) | Main manuscript, equations, tables, limitations, and references |
| [evidence/snapshot.json](evidence/snapshot.json) | Frozen normalized data, original evaluation manifests, game rows, input paths and SHA-256 hashes |
| [evidence/summary.json](evidence/summary.json) | Recomputed counts, scores, intervals, and log-selection summary |
| [report-config.json](report-config.json) | Input paths, archived-snapshot pointer, and iteration cutoff for refreshing the evidence |
| [figures/](figures/) | Eleven numbered paper figures plus the Appendix A figures; measured plots and deterministic flowcharts have both PNG and SVG versions |
| [figure-prompts.md](figure-prompts.md) | Built-in imagegen prompt, correction prompt, style-reference role, and final image path |
| [evidence/iter4530-championship/](evidence/iter4530-championship/) | Checked-in small summary files (`manifest.json`, `tournament.json`, `championship_games.csv`) for the **new** iteration-4530 championship; not the raw run directory |
| [evidence/iter4530-s2000-utttai128/](evidence/iter4530-s2000-utttai128/) | Same three small summary files for the iteration-4530 vs. uttt.ai-128, 2,000-simulation spot check |
| [evidence/iter6000-championship/](evidence/iter6000-championship/) | Historical iteration-6000 seven-entrant championship: manifest, tournament, game rows, matrix, ratings, scoreboard |
| [evidence/scratch-r2-iter6000-championship/](evidence/scratch-r2-iter6000-championship/) | From-scratch iteration-6000 thirteen-entrant championship: same six files |
| [evidence/scratch-dataset-summary.json](evidence/scratch-dataset-summary.json), [evidence/scratch-iter1000-inline-benchmark.json](evidence/scratch-iter1000-inline-benchmark.json) | From-scratch bootstrap dataset summary (last line of `data/scratch-150k.log`) and the iteration-1000 inline benchmark record |
| [evidence/iter6000-d10-sweep/](evidence/iter6000-d10-sweep/), [evidence/scratch-r2-iter6000-d10-sweep/](evidence/scratch-r2-iter6000-d10-sweep/) | Depth-10 AlphaBeta sweeps of both 6000 checkpoints: `budget_sweep.json` (with per-game rows), `manifest.json`, one games CSV per budget |

The snapshot excludes checkpoint tensors, raw training replay, and the full training logs. Its manifests preserve historical absolute paths as provenance; those paths do not need to exist to regenerate the figures. The two archived completed tournaments contain 840 raw game rows; the two archived depth-10 match sets add 40, for 880 archived preserved evaluation games. The iteration-4530 championship adds 2,016 raw game rows and its 2,000-simulation spot check adds 20. The historical 6000 championship adds 420, the from-scratch championship 1,560, and the two three-budget sweeps 120, for 5,016 preserved evaluation games in total.

## Selection and interpretation

- The cutoff is iteration **4193**, not whichever checkpoint is latest when the report is opened.
- Training segments are `runs/unet-pipeline/metrics.jsonl` and `runs/unet-pipeline-resume-20260916/metrics.jsonl`.
- Only records containing `loss` are full training observations. Separate `evaluation_overhead_seconds` rows share some iteration numbers and are retained separately.
- The selected logs contain 4,007 full training observations, 13 overhead records, and no duplicate full training records. They cover iterations 187–4193 and 64,112 scheduled games.
- If a future input contains repeated full records, the renderer retains the last record per iteration within a segment and records the count. Overlapping iterations across segments are rejected.
- The pretraining curves come from `runs/unet-bootstrap-100k/pretrain_metrics.jsonl`. A directory name is not a verified dataset-size measurement or complete checkpoint-lineage certificate.
- All plotted numbers are derived from evidence. The imagegen figure is schematic and supplies no measured values.
- The from-scratch run's rows come from `runs/scratch-online/metrics.jsonl` (iterations 1–1090) and `runs/scratch-online-r2/metrics.jsonl` (1091–6000): 6,000 full training records, one evaluation-overhead record (iteration 1000, 22,517 s), no duplicates, 96,000 scheduled games. No cutoff applies to this run. Policy loss, state-value loss, and learning rate are parsed from the matching `train.log` lines; `metrics.jsonl` stores only the combined and Q losses.
- The from-scratch pretraining curves come from `runs/scratch-pretrain/pretrain_metrics.jsonl` (four epochs, game-level holdout).
- **The archived cutoff above is unchanged.** `report-config.json`'s `experiments` list (iterations 1806 and 4193) and the corresponding `snapshot.json` fields (`population`, `pretraining`, `training`, `experiments`) are byte-identical to the original collection; later updates only add top-level `championships`, `spot_checks`, `runs`, `sweeps`, and `progression` entries next to them. See [New evidence: iteration 4530](#new-evidence-iteration-4530-evaluation) below.

## Figure inventory

| Paper figure | Files (PNG and SVG unless noted) | Source and transformation |
| --- | --- | --- |
| 1 | `methodology.png` (raster only) | Image generation with a style reference; architecture and workflow checked against code; Table 2 is the exact tensor specification. Predates the reanalysis step |
| 2 | `population-composition-scratch.*` | From-scratch run: configured quotas versus sums of recorded requested/actual family counts, as game percentages |
| 3 | `inference-flow.*` | Deterministic explanatory diagram of `SelfPlayPool` and the model owner |
| 4 | `evaluation-flow.*` | Deterministic diagram of frozen inputs and paired seat swapping |
| 5 | `pretraining-losses-scratch.*` | Four from-scratch pretraining epochs; training and game-holdout losses |
| 6 | `training-dynamics-scratch.*` | All 6,000 from-scratch training rows; policy/value from `train.log`, Q loss and seconds from `metrics.jsonl`; raw values plus 100-iteration trailing mean; resume marked at 1091 |
| 7 | `championship-matrix-scratch-6000.*` | Thirteen-entrant championship score `(wins + draws/2) / games`, diagonal omitted; labels from `report-config.json` |
| 8 | `elo-progression.*` | Saved Bayesian Elo and 95% intervals of the from-scratch snapshots and three reference entrants, all from the thirteen-entrant championship |
| 9 | `d10-sweep-6000.*` | Both 6000 sweeps: saved score and interval per budget, each re-derived from per-game rows |
| 10 | `checkpoint-comparison.*` | Archived: iterations 1806 and 4193, two championships and two depth-10 match sets |
| 11 | `championship-matrix-iter6000.*` | Historical iteration-6000 seven-entrant championship score matrix |
| Appendix A | `pretraining-losses.*`, `training-dynamics.*`, `population-composition.*`, `matchup-outcomes.*`, `championship-matrix.*` | Archived historical figures, unchanged |
| Appendix A | `championship-matrix-iter4530.*`, `championship-ratings-iter4530.*`, `championship-ratings-iter6000.*`, `championship-ratings-scratch-6000.*` | Saved matrices and Bayesian-Elo ratings of the other championships |

The archived historical figures render byte-identically from the carried-forward snapshot; only the two iteration-4530 figures changed, because their titles dropped "(new)". Numbers in parentheses on opponent labels are simulation settings, not ratings. OpenSpiel's budget is per board/cell decision. Chart axes, legends, and intervals are produced with Matplotlib, not image generation. The PNGs are rendered at 220 dpi; SVG files retain editable text.

## Reproduce without original runs

From the repository root, in an environment containing NumPy and Matplotlib:

```bash
python scripts/report_figures.py \
  --snapshot docs/report/evidence/snapshot.json \
  --output docs/report
```

To produce a separate copy, change `--output` to a new directory. Snapshot mode only reads the supplied JSON: it does not inspect live runs, load neural networks, or require CUDA, OpenSpiel, ONNX Runtime, or the native extension. It also does not regenerate `methodology.png`.

## Refresh from selected source artifacts

Edit the paths and cutoff in a config file, then run:

```bash
python scripts/report_figures.py \
  --config docs/report/report-config.json \
  --output docs/report
```

Config paths are resolved against the repository root. When the config names an `archived_snapshot`, the archived fields `pretraining`, `training`, and `experiments` and their source hashes are copied from that snapshot instead of being re-read, and `archived_from` keeps pointing at the original September collection; everything else is collected fresh. Refreshing rewrites the evidence snapshot and generated charts, so the paper's prose and tables must be reviewed afterward. It does not automatically rewrite scientific conclusions. Original run artifacts are opened read-only. The evidence snapshot records the source bytes' hashes and the repository revision at collection time; future working-tree changes are not retroactively part of those experiments.

The archived `experiments` entries (iterations 1806 and 4193) point at `runs/...` directories that are gitignored working output; they are no longer present on every machine that holds this repository, including the one that added the iteration-4530 evidence below. A full `--config` collection therefore is not always reproducible end to end for the archived portion. This is why the iteration-4530 evidence copies its small summary files into `docs/report/evidence/` instead of pointing at a `runs/...` path: the `championships` and `spot_checks` config entries stay collectible from a plain checkout even after the original remote run directories are cleaned up.

## Integrity checks and uncertainty

The renderer verifies championship record counts, every pairwise W/D/L count, aggregate W/D/L totals in the saved ratings, and two games per opening pair. It recomputes depth-10 score means and percentile intervals for every sweep arm, archived and new, and compares them with the saved sweep artifacts. It rejects overlapping training segments within each run. It does not re-fit or certify the historical Elo/Glicko implementation.

During report preparation, both collection mode and independent snapshot rendering completed successfully. All local Markdown links resolved. A CPU model check confirmed 1,560,835 parameters and policy/value/Q output shapes of `(2, 81)`, `(2,)`, and `(2, 81)` for a two-position batch. Corresponding championship opening sequences and candidate seat assignments matched across checkpoints. All eleven final figures were visually inspected. No training or tournament was launched to produce the archived evidence.

Verification for the iteration-4530 addition: `validate()` in `scripts/report_figures.py` reran its per-championship matrix/ratings/pair-count checks over the merged snapshot (archived plus new), and the archived `experiments`, `training`, `population`, and `pretraining` fields were confirmed byte-identical before and after. `--snapshot` rendered all eleven figures from that merged snapshot; `--config` was separately exercised against the new `championships`/`spot_checks` entries (the archived entries cannot currently be collected end to end — see above).

Scores are 1/0.5/0 for win/draw/loss. Two games with the same opening are averaged before bootstrap resampling. Resampling individual games would discard this grouping. The bootstrap intervals describe uncertainty within this small observed corpus; all-win samples yield degenerate intervals, and repeated use of development openings can bias broader performance claims.

The championship uses a base seed plus matchup-specific offsets. A depth-10 sweep uses one shared corpus across its arms. The two archived sweeps contain only one arm each (512 simulations); the two iteration-6000 sweeps contain three arms each (512, 1,024, 2,000) on the same corpus, seed 4242. No equal-time or equal-hardware superiority is claimed.

## New evidence: iteration 4530 evaluation

This section documents provenance for the two runs added after the archived report: an 8-entrant championship and a small spot check, both against checkpoint iteration 4530. Numbers below are the exact figures inspected in the copied manifests and `tournament.json` files, not independently re-derived.

**Checkpoint.** SHA-256 `cb04e705a015be6fc1e3c244ffd4f0f23dc277fa99fb2798bfcc104a3f671c6d` (`sha8` `cb04e705`), iteration 4530, U-Net architecture, same as both entrants below (512 simulations in the championship, 2,000 in the spot check).

**Source paths on the remote host.** Both runs were produced on `entropy@100.68.226.55`, under `/home/entropy/Code/Super-Tic-Tac-Toe/runs/`:

| Run | Remote path | Local copy |
| --- | --- | --- |
| Championship | `runs/report-championship-2016-20260917/` | [evidence/iter4530-championship/](evidence/iter4530-championship/) |
| 2,000-sim spot check | `runs/iter4530-s2000-vs-utttai128-20/` | [evidence/iter4530-s2000-utttai128/](evidence/iter4530-s2000-utttai128/) |

Only `manifest.json`, `tournament.json`, and `championship_games.csv` were copied from each remote run directory into this repository — small summary files, not the raw run directory (no `games.partial.jsonl`, `progress.json`, `matrix.csv`, `ratings.csv`, or `scoreboard.txt`, and no checkpoint tensors). `championship_games.csv` preserves per-game openings, seats, and outcomes; **it does not preserve full move sequences**, so a game cannot be replayed move-by-move from this evidence alone.

**SHA-256 of the copied files** (also recorded in [evidence/snapshot.json](evidence/snapshot.json)'s `sources` list):

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| `iter4530-championship/tournament.json` | 8,708 | `dcf4b5562d995fc507239a2b98c81b400890293a00cb9aff1f9af74bd48a91d7` |
| `iter4530-championship/manifest.json` | 8,885 | `d5b854626d55d29a09082628217a308e049c32c4c3ba05708f618d6933a36e3f` |
| `iter4530-championship/championship_games.csv` | 106,417 | `703bf2c60114237f0e016023c6b4e105764a7496d4861e52c39723231c375bdf` |
| `iter4530-s2000-utttai128/tournament.json` | 1,274 | `5856085567bd057d4ed9c16e1a76bce0a0533dd637fb75ee27051f41ca687472` |
| `iter4530-s2000-utttai128/manifest.json` | 6,118 | `31ed8efba40e4edae95849a1169617ea8deb14c148af922ac48ba6e6d971425f` |
| `iter4530-s2000-utttai128/championship_games.csv` | 1,242 | `bba0e1270ca8d6c2e3d8d89461a0e3071f918fb5b927135808426f25ddefadf0` |

**Championship settings.** Round robin, 8 entrants (candidate plus `cpp-alphabeta-d10`/`d6`/`d4` at a 50,000,000-node cap, `tactical`, `threat-block`, `openspiel-mcts-100`, `utttai-128`), 72 games per pairing, 2,016 games total, two-ply random openings, mirrored seats, opening seed `17092026`, candidate at 512 simulations, CPU inference, C++ backend, leaf batch 16. Manifest-reported environment: Python 3.14.6, PyTorch 2.14.0+cu130, native build `20260916222904_f770ec7` (source revision `f770ec7`) — an **earlier** commit than the archived report's `feb5982` code-inspection point (see [Current versus historical evidence](#current-versus-historical-evidence)); the discrepancy is recorded, not resolved, consistent with how this package already treats the archived manifests.

**Spot-check settings.** Same candidate checkpoint at 2,000 simulations vs. `utttai-128`, 20 games (10 opening pairs, mirrored), opening seed `17098026`, otherwise identical harness settings to the championship.

**Results (from the copied `tournament.json`/`ratings.csv`, not re-derived):**

- Championship leaderboard: `utttai-128` 1st (91.3% score, Bayesian Elo 2303.0), candidate 2nd (85.8% score, Elo 2201.0), `cpp-alphabeta-d10` 3rd (71.2% score, Elo 1959.5). Candidate record vs. `utttai-128`: 9 wins, 41 draws, 22 losses (72 games; pair-score 41.0%, 95% pair-bootstrap CI 35.4–46.5%, seed 4243, computed by `scripts/report_figures.py`).
- Spot check: candidate 4 wins, 8 draws, 8 losses vs. `utttai-128` at 2,000 simulations (20 games; score 40.0%, 95% pair-bootstrap CI 25.0–55.0%).

**Caveats that apply to every number in this section:**

1. **Not equal-time or equal-compute.** Simulation counts (512 or 2,000 for the candidate; fixed depth/node caps for AlphaBeta; fixed simulation counts for OpenSpiel and uttt.ai) are not equalized wall-clock or FLOP budgets across entrants. No equal-time or equal-hardware superiority is claimed anywhere in this section.
2. **The championship ran concurrently with training.** It executed under `nice -n 10` alongside an active training job on the remote host, not on otherwise-idle hardware. Per-game and per-matchup timing in the manifest reflects that contention and should not be read as a clean latency benchmark.
3. **The 2,000-simulation spot check is too small to support a budget comparison.** Twenty games (ten opening pairs) is far too small a sample to conclude that 2,000 simulations perform no better than 512; its 40.0% score should not be compared against the championship's 41.0% candidate-vs-`utttai-128` pair-score as if the two experiments were matched in openings, sample size, or concurrent load — they were not the same run.
4. **A loss to uttt.ai here is not a claim about the field.** `utttai-128` outscoring the candidate in these matchups says only that this specific integration, at this budget, in this pool, scored higher; it is not evidence that uttt.ai is the strongest Ultimate Tic-Tac-Toe engine in existence, and no such claim is made.
5. **Saved game records omit move sequences.** As noted above, `championship_games.csv` records openings, seats, and outcomes, not full move-by-move trajectories, for either run in this section.

## New evidence: from-scratch run and iteration-6000 evaluations

This section documents the evidence behind Sections 7–8.5 of the paper. Unlike the archived evidence, these evaluations were run for this report version, after each training run had finished.

**Checkpoints.**

| Checkpoint | Path | SHA-256 |
| --- | --- | --- |
| From-scratch 6000 | `runs/scratch-online-r2/model-6000.pt` (not committed) | `fb4c810edc719a94a2103f19d53d43eb97fc647d8c8201d086afd74b308b04f3` |
| Historical 6000 | `runs/unet-pipeline-phase3c-reanalyse/model-6000.pt` (tracked) | `e943b3ba6b5e2bd843e0a2552b59decfc1bfc36a174a370d893b00781f2e97a7` |

The from-scratch 1000–5000 snapshots used as opponents are pinned in `runs/scratch-online/` and `runs/scratch-online-r2/`. Opponent checkpoints are not frozen by the harness; their identity rests on those pinned paths, which were not modified.

**Training provenance.** Dataset generation (`data/scratch-150k.log`) recorded 150,000 games, 5,963,024 positions, seed 7, ten workers, native build `20260918084249_63a72ea`. The bootstrap dataset itself (about 11 GB) was deleted after pretraining to free disk space; its summary line and the pretraining metrics remain. Online training used `configs/population/baseline.json` (trainer hash prefix `ba03c6c3a921`), CUDA FP16, and the same native build throughout.

**Evaluation settings.** Both championships: 20 games per matchup, two-ply openings, base seed 4242, candidate on CUDA with leaf batch 16, native backend, 512 simulations for every network. In the thirteen-entrant championship the six opponent checkpoints ran on CPU. Both sweeps: AlphaBeta depth 10 with a 50,000,000-node cap, budgets 512/1,024/2,000, ten opening pairs per budget, seed 4242, so the two checkpoints face identical openings. The manifests record Python 3.14.6, PyTorch 2.14.0+cu130, and native build `20260918084249_63a72ea` for the from-scratch evaluations.

**SHA-256 of the source files** (also in [evidence/snapshot.json](evidence/snapshot.json)'s `sources`):

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| `runs/scratch-pretrain/pretrain_metrics.jsonl` | 1,316 | `442906c8cb33a6fbf59024ed245d4b27b51145e4219977890f5c1110ae1d0761` |
| `runs/scratch-online/metrics.jsonl` | 12,319,486 | `989f5c78f729dd829a2a313647b671eddea6e38fa87b5af1a254342b382eaa81` |
| `runs/scratch-online-r2/metrics.jsonl` | 55,594,546 | `b4ee743e20b5f3e002d678a640f66acc52c53a159f2e75b1531e60c48476fd02` |
| `runs/scratch-online/train.log` | 13,629,402 | `502eb2e65e5db6a7e80e59d906785f937a9799cb7dfb6ad3524f110ef74e4304` |
| `runs/scratch-online-r2/train.log` | 61,577,998 | `d45b1714b7982aeca094441cc2e26a78555434a7ebbbcf3077f2ebeb10f982d2` |
| `iter6000-championship/tournament.json` | 6,901 | `2270b6e10aa8fcbbec3f598cadd23c709cfb9b5703b44848bf45fcde4c46e414` |
| `iter6000-championship/manifest.json` | 8,371 | `b92aef7f77e0aa6ed5863ff73b3bf6cc036dd1c57324c804b183d2b682afc6af` |
| `iter6000-championship/championship_games.csv` | 21,124 | `ce9d48a5d0c1f4b0903939535964e0bb36744255c25fbd2a7c19c13f582c5308` |
| `scratch-r2-iter6000-championship/tournament.json` | 19,830 | `2cb967a1b89db52ce60ab4a585ef859d382d4caf5d3933189f97f4a0a9666fba` |
| `scratch-r2-iter6000-championship/manifest.json` | 13,054 | `1854336182c3e0acf9bf706e4c7d975a87642791b38db1119d45d4baaad7c222` |
| `scratch-r2-iter6000-championship/championship_games.csv` | 76,673 | `343459215f0dadb6adbb30bf7c8d7887d2ec59808bad8f75efa6e3f7d0fa1857` |
| `iter6000-d10-sweep/budget_sweep.json` | 19,303 | `4822347abb79f2e4138cbb5a865108249eab31900bd0ee26189148e0c758471a` |
| `iter6000-d10-sweep/manifest.json` | 4,073 | `29606d166260a5b1f739cb4d9c9e3c6a1310049282be1c1a7315c0d30a40bb7e` |
| `scratch-r2-iter6000-d10-sweep/budget_sweep.json` | 19,296 | `2c8163a2dcdd0c0b26a040e0a5c12c2c5f9712ba2157ab9bcc09d9e73c247c91` |
| `scratch-r2-iter6000-d10-sweep/manifest.json` | 4,051 | `d729306bec882ffbbd72b88dea413a68982b9fc236f11a94e1b8a209960ebe34` |

The training sources live in gitignored `runs/` directories; like the archived runs, they may disappear from a given machine. Their normalized rows are preserved in the snapshot, so the figures stay reproducible with `--snapshot`.

**Snapshot contents for the run.** Each from-scratch training row also keeps its stage times (self-play, reanalysis, optimization), reanalysis rows added, suspected and proven mistakes, and the reanalysis share of sampled examples, so the totals and medians in Sections 5.5, 6.2, and 8.2 of the paper are recomputed into `summary.json`. The summary also records the paired per-pair difference between the two 6000 sweeps, which share every opening.

**Iteration-1000 benchmark.** It ran through the trainer's inline evaluator against the pure-Python AlphaBeta (`alphabeta-v1`) with Python search, seed 42, leaf batch 64, on a shared GPU, so it is not comparable with the native sweeps.

**Verification for this update.** `--config` collection completed with the archived `population`, `pretraining`, `training`, and `experiments` fields byte-identical to the September snapshot. `validate()` passed for all five championships, both spot-check and sweep sets, and both runs. A `--snapshot` render into a separate directory reproduced every measured figure byte for byte. All new figures were visually inspected.

**Caveats.** Twenty games per matchup support only large differences (Section 7.3 of the paper). The two lineages differ in several ways at once (Table 4 of the paper), so no number here isolates a cause. The candidate and opponent networks used different devices, which affects timing but not search budget. Game rows record openings, seats, and outcomes, not full move sequences.

## Evidence kept from the earlier SuperZero paper

When `frontend` was merged into `main`, both branches had rebuilt this package. The package above is the
`frontend` version, and its manuscript, snapshot and figures are consistent with each other. Four items that
existed only on `main` are kept beside it. The report does not cite them and `report-config.json` does not
collect them.

| Path | Content |
| --- | --- |
| [evidence/iter6000-championship-8entrant/](evidence/iter6000-championship-8entrant/) | Rerun of the historical iteration-6000 championship on another machine with AlphaBeta d10 as an eighth entrant (uttt.ai 57.5%). On `main` it lived at `evidence/iter6000-championship/`, which now holds the seven-entrant run that this report cites |
| [evidence/iter6000-s2000-championship/](evidence/iter6000-s2000-championship/) | The same eight-entrant pool with the historical checkpoint at 2,000 simulations |
| [evidence/iter6000-d10/](evidence/iter6000-d10/) | 72-game depth-10 match of the historical checkpoint with CPU inference. The paper under `paper/` uses it as a repeated evaluation |
| [evidence/alphabeta-depth-cost.json](evidence/alphabeta-depth-cost.json) | Measured AlphaBeta time per move by depth |

The figures `championship-*-iter6000-s2000.*` and `ratings-comparison-iter6000-budget.*` belong to these runs.

## Current versus historical evidence

The archived evidence was collected with code at `feb5982c4d40a0500f0e1496d365b2b2b920a011`; the from-scratch run was trained with native build `63a72ea` from a working tree just before `493a2ea` (its first segment started before that commit), and its evaluations ran at `493a2ea`. Saved manifests report their own runtime and native-build information. They refer to an older launcher filename that was later consolidated. This discrepancy is documented, not silently edited away. Original reports are historical observations; rendering their graphs today does not turn them into newly executed experiments.

The final methodology illustration is a simplified visual overview. In particular, both dashed skip paths belong to the concatenation-plus-convolution fusion stage; the exact implementation concatenates all three inputs **before** its 3×3 convolution. The value branch originates at the macro representation. Diagram glyphs are explanatory, not tensor samples or observed policy distributions.
