# KFNanoValidation

Validation of the HGCAL Kalman-filter tracks (`HGCTrack`) on NanoAOD, with the goal of
MIP intercalibration. Produces track/seed efficiencies and fake rates, hit efficiencies,
Landau⊗Gauss MIP fits, and position residuals/pulls.

Originally adapted from https://github.com/waredjeb/TICLNanoValidation (master) and
rewritten from scratch for the KF tracks.

## Predecessor: the thesis framework

This framework replaces the one used for the thesis results: `git@github.com:mnmat/Validation`
(private, branch `main`). Reproducing its plots is the reference for "correct".

| Thesis (`Validation`) | Here |
|---|---|
| `Langaus/` (`plot_langaus.py`, `filters.py`, `scan_filters.py`) | `Langaus` module |
| `Residuals/` | `Residuals` module |
| `ConfidenceEllipses/confidence_ellipse.py` | `Uncertainty`: `ellipseMajor`, `ellipseMinor`, `ellipseArea` |
| `Metrics/` | `Efficiency`, `HitEfficiency` |

Differences that change results:
- Input: flat ntuples from a dumper, single-particle guns at fixed (eta, energy, PU) points, read from the sample names. Here: NanoAOD, eta and pt per track.
- Langaus: MPV multiplied by cos(theta) of the gun eta (path-length correction); at least 100 hits per fit. Here: no angle correction yet; `MIN_ENTRIES_LANGAUS = 50`.
- Filters (`Langaus/filters.py`) were applied only at 200 PU, per (eta, energy, layer) slice:
  - `FilterByDistance`: distance between cell centre and TSOS below a value looked up per (eta, energy, layer, PU) from `optimal_distance.csv` (column `OptFakeStep`, on EOS, not in the repo).
  - `FilterByNeighbor`: fewer than 6 neighbouring hits (`neighbor_mode="byNeighbor"`).
  - `FilterByTruth`, `FilterBySingleNeighborCell`: available, not used for the final plots.
  - Applied to Langaus only; residuals, ellipses and metrics were unfiltered (`Metrics/plot_metrics.py` has `CUTS = []`). Here the filter applies to every module except `Residuals`: compare efficiencies with the thesis without cuts.
  - Not reproducible yet: per-(eta, energy, layer) cut values (`HIT_CUTS` is one fixed expression), neighbour counts and full-precision positions (for the distance cut) are fixed in the producer, not yet verified on the new samples.
- Confidence ellipses: the thesis took `np.linalg.eig` (unsorted, so "major" and "minor" were mixed before averaging) and averaged the orientation (meaningless: eigenvector sign and phi). Here: sorted eigenvalues, median per layer, no orientation; 95% (chi2 5.991) as in the thesis. Summary plots show the same ellipse for a uniformly hit hexagonal cell (`CELL_AREA`, `ellipse_reference` in `Helpers/helpers.py`).
- Don't port: `filter_by_distance` in `plot_langaus.py`/`scan_filters.py` compares `OptFakeStep` to the layer (unused there, `filters.py` is correct); `pdb.set_trace()` in `except` blocks.

## Run / test


## Layout


- test: compares the summary table with the golden standard

## Architecture

### Axes and Selections
- Axes define bins for the data in one dimension (eta, pt, dtype). They hold the implementation of the bin selection for the cpp-loop. Selections describe a single bin in a multi-axis run (1.7 < abs(eta) < 1.9, 10 < pt < 20, dtype == Si 120).
- The selections are passed on to the modules to later on produce summary tables. The modules define the name of the columns of the selection and store them together with a reference, referred to as the identifier: one tuple of (name, value) pairs per axis (example in Conventions).

### Summary Tables

- One row per identifier and layer; the identifier pairs become columns, the values `hist_` columns. `table_view`/`create2DMaps` group by every axis except the x axis.

### Associations and Links (`DataReader/datareader.py`)
Built from the NanoAOD link tables (index, score, sharedEnergy per link). Two directions: sim2reco (efficiency), reco2sim (fake rate).

| Dataclass | Connects | Used by |
|---|---|---|
| `Association` | reco ↔ sim collection | `ScoreStrategy`, `Efficiency` |
| `Link` | parent ↔ its hits (`count`, `offset`) | hit associations, hit modules |
| `HitAssociation` | reco link ↔ sim link, via the track-level `Association` | `RecHitMatching`, `PCaloHitMatching`, `HitEfficiency`, `Residuals` |
| `SeedLink` | object ↔ seed (`mapping`, e.g. `HGCTrack_seedIdx`) | `Filter`, `SeedAssociation` |
| `SeedAssociation` | object ↔ sim, via its seed's `Association` | `SeedMatching`, `Efficiency` |

### Matching
| Matching | Input | Columns | How |
|---|---|---|---|
| `ScoreStrategy` | `Association` | `{assoc.match.head}_{idx,quality,flag}_{tag}` | best score that passes the threshold |
| `SeedMatching` | `SeedAssociation` | `{sa.head}_{idx,quality,flag}_{tag}` | reco2sim: copy the seed's match; sim2reco: first good track of the matched seed |
| `RecHitMatching` | `HitAssociation` | `{link.head}_matched_flag_{tag}` (+ `_no_double_counting_` in sim2reco) | detids compared only between matched objects |
| `PCaloHitMatching` | `HitAssociation` | `{hits}2{pcalo}_matched_flag_{tag}` | reco2sim only; first muon PCaloHit on the detid = entry point (assumed) |

`tag`: suffix on every column, so two configurations can run in one RDataFrame (redefining a column crashes).

### Modules

- Modules fall into a 2x2 matrix. The level (track or hit) decides how `define` selects entries; the kind (efficiency or distribution) decides what `book` returns and how it is plotted.

| | Efficiency (`pass`/`total`) | Distribution (`hist_<var>`) |
|---|---|---|
| **Track** | `Efficiency`: vs energy, pt or eta | none yet, could be track parameters |
| **Hit** | `HitEfficiency`: vs layer | `Langaus`, `Residuals`, `Uncertainty`: vs layer |

### Module Interface
- Modules have a `define` and a `book` method. `define` takes the object that connects what the module needs (an association, a hit association or a link), adds columns and returns the new rdf: `rdf = module.define(rdf, ...)`
- `define` stores the new column names together with an identifier; `book(rdf, <same object>)` uses them to book the histograms

|| Constructor | define(rdf, ...) | book |
|---|---|---|---|
|Efficiency| (tag, selections, filter_suffix) | association, key, flag_col | book(rdf, association, key) → {"eff_Truth2HGCTrack_match_eta_base": {"pass", "total"}}, a string key |
|HitEfficiency| (tag, selections={dir: [...]}, filter_suffix)  | hit_association | {identifier: {"pass", "total"[,"total_no_double_counting"]}} |
|Langaus,Uncertainty| (track_sel, hit_sel, tag, filter_suffix) | recHitLinks | {identifier: {"hist_<var>":TH2(layer,var)}} |
|Residuals| (track_sel, hit_sel, tag, ..., filter_suffix) | hit_assoc | same but {} for sim2reco |

### Filter (`Filters/filters.py`)

Simulates a selection on the reconstructed objects: a rejected seed, track or hit counts as never reconstructed, in every metric.

- One `Filter` per run, built in `run.py` from `OBJECT_CUTS` and `HIT_CUTS`, keyed by collection:
  `OBJECT_CUTS = {"GeneralTrack": {"pt": "{obj}_pt < 2"}, "HGCTrack": {"nhits": "{obj}_nRecHits > 40"}}`,
  `HIT_CUTS = {"HGCTrackRecHits": {"distance": "..."}}`. Placeholders: `{obj}`, `{hits}`. Empty = keep everything.
- Output: one 0/1 column per collection, `{name}_good` (suffix fixed, `Filter.suffix`), one entry per object or hit.
  Always defined, also without cuts (all 1), so downstream code never checks whether it exists.
- Chain: a child is good only if its parent is: `Take(parent_good, index, 0) && own cuts`.
  - seed → KF track: `cut_objects(rdf, obj, seed_link=...)`, index `seed_link.mapping` (`HGCTrack_seedIdx`)
  - KF track → hit: `cut_hits(rdf, link)`, index `{hits}_TrackIdx`
  - Order: seeds → seeded objects → hits. Calling a child before its parent raises.
- Runs **before** the matching. Who reads `_good` (argument `filter_suffix`, `None` = unfiltered):

| | Reads | Effect |
|---|---|---|
| `ScoreStrategy` (track and seed matching) | `{reco}_good` | sim2reco: rejected candidates are skipped, another one can win |
| `SeedMatching` | `{obj}_good` | sim2reco: first *good* track of a seed wins |
| `RecHitMatching` | `{hits}_good` | sim2reco: a truth hit is found only in a good KF hit |
| `Efficiency` | `{reco}_good` | reco2sim: rejected tracks leave the fake-rate denominator |
| `HitEfficiency` | `{hits}_good` | reco2sim: rejected hits leave the hit fake-rate denominator |
| `Langaus`, `Uncertainty` | `{hits}_good` | ANDed into the hit mask |
| `Residuals` | — | not filtered: debugging view of the raw KF |
| `PCaloHitMatching` | — | reco2sim only, no competition; its user (`Residuals`) is unfiltered |

- Rule: the matching answers "who belongs to whom"; it reads `_good` only in sim2reco, where a rejected candidate changes who is chosen. reco2sim matchings are never filtered; the modules remove rejected objects from their denominators.
- No cuts in the matching or the modules: they only read `_good`. A new module with reco objects takes `filter_suffix` and ANDs `{name}_{filter_suffix}` into its mask.
- With hit cuts, the hit efficiency is reconstruction efficiency × filter acceptance ("usable hits"): it drops by construction.


## Conventions
- Sensor types (`dtype`): 0 Si120, 1 Si200, 2 Si300, 3 scintillator. Layers 1–47.
- Summary tables are filled with axes (eta, pt, energy, etc.) and histogram parameters (mean, sigma, etc). The histogram parameters should be named using the "hist_" prefix to distinguish xaxes and yaxes for the 2d summary table plots
- Selection/Axis naming convention: {axis}_bin, {axis}_lo, {axis}_hi for RangeAxis, and {axis}, {axis}_label  for ValueAxis. As an example for the coords (eta_bin, 1), (eta_lo, 1.7), (eta_hi, 1.9), (dtype, 1), (dtype_label, Si 120)
- Matching column names: see the Matching table.



## Gotchas
- Averaging the confidence ellipses over all phi will remove the correlation and produce circles

## Planned (not implemented yet — don't implement without being asked)
- Argument parser
- Uniform folder structure
- Filter: cut values looked up per bin (e.g. distance per layer and eta, as `optimal_distance.csv` in the thesis); per-collection defaults with overrides once there is more than one KF collection (`KFByME0` with 35 instead of 40 hits)
- Make the column names for the different matching strategies uniform
- Store the column names for the different matching strategies with the association
