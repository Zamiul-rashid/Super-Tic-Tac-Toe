# 00_PAPER_NOTES: SuperZero @ arXiv preprint, IEEEtran conference format

Configuration record, profile, glossary, TBD register, deviations, decisions and logs for this paper.
Created 2026-11-27. Every file in this directory obeys the nekopaper rules. No venue is chosen, so no
author guide applies yet. The kit is the unmodified IEEEtran conference class.

## Profile

```
quotes=strict
contribution_tags=none
spelling=american
tbd_style=wrap
caption_provenance=supplement_only
visual_density=tables_first
commits=manual             # nothing is committed until the owner asks
hook=off
abstract_target_words=150  # hard ceiling 180, at most 3 numeric macros
sentence_cap=25w2c
llm_statement=always       # arXiv asks authors to report significant use of generative AI tools
caption_label_sep=kit_default   # IEEEtran prints "Fig. 1." and "TABLE I", see deviation 1
positional_markers=prose
draft_values=none          # every value is read from archived evidence, there is no dry run mode
label_case=capital
figure_preview=on          # see the open item on figure approval
```

Linter call for this profile, from the paper directory.

```bash
python3 <skill>/scripts/lint_prose.py sec main.tex --set caption_label_sep=kit_default --protect uttt.ai --stats
```

## Configuration Record

| Item | Value |
|---|---|
| Venue | None chosen. Preprint in IEEEtran conference format. Read the author guide of a venue on the day one is chosen |
| Deadline | None |
| Page limit `<N>` | None. Self set target of eight pages with references. The build of 2026-11-27 has eight |
| Format and kit | IEEEtran conference class, `IEEEtran.cls` and `IEEEtran.bst` in this directory |
| Style and bst | Both files byte identical to the TeX Live copies, checked by `build.sh` on 2026-11-27 |
| Review mode | Not used. The paper is not anonymous |
| Anonymity | None. Author name, affiliation and email are printed as in the earlier arXiv version |
| Supplementary | None |
| Fonts | pdfTeX, Times. No Type 3 font in the figures or in `main.pdf`, checked 2026-11-27 |
| LLM policy | Statement in `sec/8_statements.tex`, section Use of AI Tools |
| Analysis harness | `analysis/make_generated.py`, run from the repository root with the system `python3` and numpy. One mode only, it reads archived evidence |
| Protocol macros | Same script, written to `generated/config_macros.tex`. Constants without an evidence file are typed once in its `TYPED` table with their source |
| TBD fallbacks | Same script, written to `macro_fallbacks.tex` |
| Figures | `figs/make_plots_fig.py` and `figs/make_overview_fig.py` with `figs/paperfig.py`. Color and hue tables in `figs/README.md` |
| Bibliography | `refs.bib`, 20 entries, all verified on 2026-11-27, record in `lit/bib_mismatches.md` |
| Build | `<skill>/scripts/build.sh main` with `STY=IEEEtran.cls BST=IEEEtran.bst KIT_DIR=<TeX Live copies> SUPP_REFS= TARGETS=main`. pdflatex, bibtex, never latexmk |
| Sources of truth | `docs/report/evidence/` at commit `828d52b` on branch `frontend`, and `docs/report/evidence/iter6000-d10/` at commit `b2653ec` on `main`. Both are read through git and never edited |

## Owner Rules for This Paper

1. 2026-11-27 The owner called the earlier paper and PDF subpar and asked for a rewrite with the nekopaper skill.
2. 2026-11-27 The title keeps the AlphaZero wording and carries no workstation phrase.

## Canonical Glossary

| Referent | Use exactly | Never |
|---|---|---|
| the agent as a whole | SuperZero (`\sys`) | our approach, our method, our system |
| its network | MMNet (`\net`) | UNet, the model |
| the training run reported here | fresh run | scratch run, from-scratch run, new run, clean lineage |
| last checkpoint of that run | final checkpoint | candidate, scratch 6000 |
| earlier weights of that run | snapshot at iteration N | ckpt, pinned model |
| the earlier, repeatedly resumed training history | legacy lineage | historical lineage, old lineage, phase 3 |
| its last checkpoint | legacy checkpoint | historical 6000, old checkpoint |
| one of the nine small boards | local board | sub-board, mini-board, field |
| the three by three grid of local boards | macro board | global board, big board |
| the external project | uttt.ai agent (`\utttai agent`) | uttt.ai engine, uttt.ai model |
| classical search baseline | alpha--beta search at depth N | AlphaBeta, minimax bot |
| one traversal of the tree search | simulation | playout, visit budget |
| match outcome metric, Eq. 3 | score | win rate, accuracy |
| two games on one opening with seats exchanged | opening pair | mirrored pair, mirror |
| the second search of lost games | loss review | reanalysis step |
| the supervised stage before online training | pretraining | bootstrap stage, warm start |
| interval over opening pairs | bootstrap interval, interval | confidence band, error margin |
| rating fitted to a pool | Elo rating | rating points |
| verdict words | ahead / behind / undetermined | equally strong, level with, tied, on par |

Notation macros live in `preamble.tex`. Spelling system is American.

## TBD Register

After the last build on 2026-11-27, `main.pdf` shows 0 TBD strings.

| # | Location | Placeholder | Resolves when |
|---|---|---|---|
| 1 | `sec/8_statements.tex` | No repository link (not a TBD string) | the owner decides whether and where the code is public |

## Deviations from the Rules

1. 2026-11-27 **Captions keep the kit format.** IEEEtran prints `Fig. 1.` and small capital table captions, and the caption package is not loaded because it changes that format. The bold lead label with its colon is kept. Marks and abbreviations of a table are defined in a note under the table (`\tablenote`) and not in the small capital caption. Decided by Claude under the precedence rule that the kit wins on mechanical details. Revisit when a venue is chosen.
2. 2026-11-27 **Hyphens of the game name.** The title keeps Ultimate Tic-Tac-Toe as its proper name. The linter hit H02 on the title line is suppressed by a comment. No section heading uses the name.
3. 2026-11-27 **Typed numerals that are names or geometry.** Board geometry (81 cells, nine local boards, the plane sizes of the network), entrant names (depth 4, depth 6, iterations 1000 to 5000) and the conventions 50 % and 95 % are typed. Every measured or configured value is a macro.
4. 2026-11-27 **Counts are rounded, not truncated.** Counts of six digits and more print as 150K or 5.96M with rounding to the printed digits. The full literals stand in Table III.
5. 2026-11-27 **Two lineage rows are typed from the engineering report.** The legacy column of Table III and five legacy constants come from `docs/report/README.md` at `828d52b`, because the legacy training logs are not in the archived evidence. The generator marks each with its source.

## Decisions Log

### Decided

| Item | Decision | Date, source |
|---|---|---|
| Headline evidence | The fresh run and its thirteen entrant championship, with the legacy lineage as comparison | 2026-11-27, newest evidence on `frontend` |
| Evidence access | Read from git at pinned commits, so the dirty working tree on `main` is not touched | 2026-11-27, Claude |
| Verdict wording | ahead, behind, undetermined. A null result is never called equal | 2026-11-27, reference 15.1 |
| Depth 10 contrast | Reported as undetermined, because the paired interval against the repeated CPU match includes zero | 2026-11-27, generator assertion |
| Solved game claim | Removed. Bertholon et al. prove a first player win only for the variant with playable won boards | 2026-11-27, citation check |
| Engine microbenchmarks | Left out. The numbers of the earlier paper could not be traced to one source file | 2026-11-27, Claude |
| Overview figure | Redrawn by script. The earlier figure was a generated raster image | 2026-11-27, reference 05 |
| Title and run name | From Scratch removed from the title and the run is called the fresh run, because pretraining uses search games and a quarter of the training games are played against the released uttt.ai network | 2026-11-27, review pass |
| Title | SuperZero: An AlphaZero Style Agent for Ultimate Tic-Tac-Toe. The owner likes the AlphaZero wording and asked to trim the one workstation part. A first attempt, Neural Tree Search ... on One Workstation, was rejected the same day | 2026-11-27, owner |
| Cost statement | The measured 49 h are kept and the 24 h estimate at the pace of the idle second segment is added | 2026-11-27, review pass |

### Open

| Item | Needed by | Owner |
|---|---|---|
| Approve the three new figures (`preview/` holds the same PNGs as `figs/`). They were built in without a prior approval | before any submission | owner |
| Public code link for the Code and Data statement | before any submission | owner |
| The statement on AI tools speaks for the author, confirm its wording | before any submission | owner |
| The training host is described from `lscpu` and `nvidia-smi` read on 2026-11-27, confirm it is the machine of the run | before any submission | owner |
| Old tracked files `figures/*.png` are no longer referenced, delete or keep | none | owner |
| RUNS from the review: rerun the three undetermined contrasts (uttt.ai agent, legacy checkpoint at depth 10, iteration 5000) with at least 100 opening pairs on one device, twice. Add a match against the uttt.ai agent at equal simulations and an entrant with the pretrained weights only. Needs the checkpoints, which are not on this checkout | owner decision | owner |

## Outline and Evidence Map

| Claim | Section | Evidence | Macro | Status |
|---|---|---|---|---|
| The run needs about two days of online training on one GPU | Results, dynamics | `summary.json` segment hours | `\TrainHours` | verified |
| Ahead of every fixed baseline | Results, strength | Table IV, championship matchups | `\FixedMinScore`, `\VsABSixCILo` | verified |
| Match against the uttt.ai agent undetermined | Results, strength | Table IV | `\VsUtttaiScore`, `\VerdictUtttai` | verified |
| Elo lead comes mostly from games against own snapshots | Results, strength | Championship matrix | `\OwnFinalScore`, `\FixedFinalScore` | verified |
| Strength grows, pauses and grows again | Results, progress | Fig. 3, ratings | `\EloIterOne` to `\EloStepLast` | verified |
| Ahead of the legacy checkpoint in the direct match | Results, legacy | Table IV | `\VsLegacyScore`, `\VerdictLegacy` | verified |
| Depth 10 difference undetermined after the repeated evaluation | Results, legacy | Table V, repeated CPU match | `\ReplayDiff`, `\VerdictSweepReplay` | verified |
| A repeated evaluation changed two of ten pairs | Results, legacy | Two match sets on equal openings | `\ReplayPairsChanged`, `\ReplayShift` | verified |
| Budget effect undetermined for the final checkpoint | Results, budget | Table V | `\BudgetFinalGain` | verified |

## Figure Regeneration Map

| Figure | Script | Inputs |
|---|---|---|
| `figs/fig_overview` (Fig. 1, `fig:overview`, `figure*`) | `figs/make_overview_fig.py`, SVG then PDF and PNG, check_layout 0 problems | `generated/data.json` for the shapes, `sttt/env.py` for the example position |
| `figs/fig_training` (Fig. 2, `fig:training`, `figure`) | `figs/make_plots_fig.py`, 0 problems | `generated/data.json` |
| `figs/fig_elo` (Fig. 3, `fig:elo`, `figure`) | `figs/make_plots_fig.py`, 0 problems | `generated/data.json` |

Run order, from the repository root.

1. `python3 paper/analysis/make_generated.py`
2. `python3 paper/figs/make_plots_fig.py`
3. `python3 paper/figs/make_overview_fig.py`
4. the build command of the configuration record, from `paper/`

## Page Budget Log

No page limit applies. At the last check on 2026-11-27 the paper has eight pages and the references end on page 8.

| Date | Change | Lines saved or added | Reversible by |
|---|---|---|---|
| 2026-11-27 | Budget sweep table heads shortened to Final and Legacy to fit one column | none | none |
| 2026-11-27 | Three sentences added to Game and Notation (example, numbering of boards and cells, size of the action set) to fill a short column on page 2 | +4 | none |
| 2026-11-27 | Cross table of all pairings added as Table VI after the review | +1 page | owner |

## Workflow Checklist

- [x] Kit files confirmed byte identical to the TeX Live copies
- [x] Configuration record, profile, glossary and TBD register filled
- [x] Notation macros and fallbacks in place, generator runs with its assertions
- [x] Bibliography verified entry by entry (citation check)
- [ ] Novelty check on the contribution claims, not run
- [x] Every section drafted with value macros
- [x] Prose passes done per section (mechanical, vocabulary, structure, overrides)
- [x] Reviewer pass on the PDF text, TEXT and LOGS items applied (see the review log)
- [ ] Owner approval of the figures
- [ ] Final build after the owner items, checklist script all green

## Review Pass Log

### 2026-11-27 Citation check on the first draft

- **Mode and input:** One agent with web access, `refs.bib` of the earlier paper.
- **Decision:** 18 entries verified, 1 corrected author, 1 overstated claim in the text, 3 entries added.
- **Applied:** All, see `lit/bib_mismatches.md`.
- **Not done:** LNCS volume numbers rest on secondary pages and are not printed.

### 2026-11-27 Reviewer pass on the first full build

- **Mode and input:** One independent reviewer agent that saw only the text of `main.pdf`. The full ARS panel was not run.
- **Decision:** Major revision. Every recomputed number matched (all rows of Table IV, the game totals, the Elo gaps, the sweep differences). Twelve consistency items, eleven overstated claims, ten clarity items.
- **Applied (TEXT and LOGS):** Title and run name without From Scratch. Abstract and Introduction name pretraining and the uttt.ai training opponent. Uninterrupted and clean run removed. Baselines defined as the five entrants without a network. Idle GPU cost estimate added. Elo paragraph rewritten to match the rating intervals, with two generator assertions behind it. Elo anchor interval explained. Strict verdict rule. Device confound stated at the direct match. Interval width scoped to the championship. Snapshot cadence corrected to every 50 iterations. Schedule, planes, exploration scaling, opponents and the alpha--beta evaluation described. Cross table, first player statistics and championship duration added. Conclusion reduced to an observation with its scope.
- **Skipped:** Positions added per iteration and wall clock per move, which the archived evidence does not hold. A one sided bound for matches of twenty wins.
- **Not done (RUNS):** Larger matches, a match at equal simulations and a pretrained only entrant. See the open items.
- **Build and checks:** 8 pages, 0 overfull boxes, 0 undefined references, 0 TBD, linter 0 errors and 0 warnings.

## Sentence Statistics

| Date | Files | Sentences | Mean words | Max words | Above 25 words | Exceptions listed |
|---|---|---|---|---|---|---|
| 2026-11-27 | `sec/*.tex`, `main.tex`, after the review pass | 338 | 14.9 | 26 | 1 | `sec/8_statements.tex` line 10, a list of named items |
| 2026-11-27 | `sec/*.tex`, `main.tex`, first draft | 298 | 14.6 | 26 | 1 | same sentence |

## Sync and Build Log

| Date | Runs analyzed | Pages | TBD | Note |
|---|---|---|---|---|
| 2026-11-27 | Fresh run, 13 entrant championship, two depth 10 sweeps, one repeated match | 7 | 0 | Claude, first full build |
| 2026-11-27 | Same evidence, six tables | 8 | 0 | Claude, build after the review pass, packaged for arXiv |
