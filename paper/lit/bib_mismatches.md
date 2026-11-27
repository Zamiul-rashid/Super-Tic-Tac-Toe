# Bibliography Check Record

Every entry of `../refs.bib` was checked on 2026-11-27 against Crossref, the arXiv record, the PMLR and
NeurIPS proceedings pages or the GitHub project page. The keys that passed are in `refs_ok.txt`. Only
keys in that file may be cited.

## Corrections Made

| Key | What was wrong | Fix | Source |
|---|---|---|---|
| `nowaczynski2021utttai` (was `waczynski2021utttai`) | Author given as Arno Waczyński. The GitHub login `arnowaczynski` had been split at the wrong letter | Author is Arkadiusz Nowaczyński, key renamed | Profile name and `setup.py` of github.com/arnowaczynski/utttai |
| `bertholon2020uttt` | Entry was correct, but the earlier paper text said the closed variant is a proven first player win | Text now says the proof covers a variant in which a won local board stays playable | Section 1 and Section 2.1 of arXiv:2006.02353v2 |
| `silver2016alphago`, `silver2017alphagozero`, `silver2017alphazero`, `lanctot2019openspiel` | Author lists cut with `and others` | Full author lists, shortened in print by the IEEEtran control entry | Crossref and arXiv |
| `lanctot2019openspiel`, `bertholon2020uttt` | arXiv sources typed as `@article` | `@misc` with `note = {arXiv:ID}` | arXiv |
| `schrittwieser2021reanalyse` | Volume and pages missing | Volume 34, pages 27580 to 27591 | proceedings.neurips.cc |

## Entries Added

| Key | Cited for | Source |
|---|---|---|
| `chaslot2008parallel` | Virtual loss in a batched tree search | Crossref, DOI 10.1007/978-3-540-87608-3_6 |
| `winands2008mctssolver` | Exact values of proven lines inside the tree search | Crossref, DOI 10.1007/978-3-540-87608-3_3 |
| `hunter2004mm` | Bradley and Terry models with draws behind the Elo fit | Crossref, DOI 10.1214/aos/1079120141 |

## Limits of the Check

- Springer landing pages, DBLP, OpenReview and Project Euclid refused automated requests. Pages and
  years of the Springer entries rest on Crossref, and no LNCS volume number is printed.
- `loshchilov2019adamw` rests on the arXiv record, which states the ICLR 2019 publication.
- Venue names follow one scheme, the IEEE abbreviations.
