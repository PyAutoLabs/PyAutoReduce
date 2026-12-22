# Maturity record

PyAutoReduce can reduce data from many instruments, but only some of those reductions have been proven good
enough for science. This folder explains how that is recorded.

The record itself is one file: [`autoreduce/maturity.yaml`](../../autoreduce/maturity.yaml). Read it from Python with:

```python
import autoreduce

autoreduce.maturity(instrument="hst_wfc3_ir")
```

## The rules

- **One record.** `autoreduce/maturity.yaml` is the only place maturity is written down. The status column in the
  autoreduce_workspace README, the banner in each instrument folder and `llms.txt` are all generated from it. Never
  edit them by hand; workspace CI fails if they drift.
- **Verdicts are the human's.** A bar is ruled only when a person has looked at the evidence and decided. Until then
  its status is a proposal, shown as "(proposed)".
- **Nothing is deleted.** An instrument nobody has checked keeps its code and scripts. It just says it is
  unresearched.
- **Passed means reproducible from a release.** A bar counts as passed only when released PyAutoReduce code, which
  users can install, reproduces the result through the autoreduce_workspace script. Code that is only on `main` has to
  wait for the next release. A result from a science project's own scripts is evidence for
  "in research", not a pass. The record says how the pass was reproduced in a `reproduction:` block, and the tests
  reject a `passed` bar without one. The tests check that the evidence is written down; a person still decides
  whether it is good enough.

## Rows and bars

Each row is one instrument, filter and product:

- **instrument**: the autoreduce_workspace `scripts/` folder name (`hst_acs`, `hst_wfc3_ir`, `hst_wfc3_uvis`,
  `jwst_nircam`, `keck_nirc2`, `alma`, `surveys`).
- **filter**: a filter such as `F814W`, or `any`.
- **product**: `mosaic` (the drizzled image) or `exposures` (the individual frames).

Each row has two bars:

1. **Stars** (`bar1_stars`): the reduction leaves small residuals when fitting stars or other objects.
2. **Lensing** (`bar2_lensing`): the reduction is used successfully in PyAutoLens and passes lensing metrics.

The file starts with `schema_version: 2`. Each bar has a `status`, `ruled` (true or false), `date`, `evidence` (a
link or path) and a one-line `note`. A `passed` bar also has a `reproduction:` block.

| Status | Meaning |
|---|---|
| `unresearched` | Nobody has checked it yet. |
| `in_research` | A science project is checking it now. |
| `passed` | It meets the bar. Needs `ruled: true` and a `reproduction:` block. |
| `failed` | It does not meet the bar. May stand as a proposal. |

A ruled bar needs a date and evidence. Once a row has a ruled bar that is not `unresearched`, it also needs a
decision page in this folder. The unit tests check all of this.

### The reproduction block

A `passed` bar records how the result was reproduced from a PyAutoReduce release. All three fields are needed and
none may be empty. The unit tests check their format, not the repositories:

```yaml
    bar1_stars:
      status: passed
      ruled: true
      date: 2026-12-20
      evidence: https://github.com/PyAutoLabs/PyAutoCortex/blob/main/projects/reduce_hst_f814w.md
      note: Drizzled stars fit to 0.7% of the peak with library code.
      reproduction:
        script: scripts/hst_acs/mosaic.py
        pyautoreduce_revision: 0123456789abcdef0123456789abcdef01234567
        result: <link to the reproduced numbers>
```

- `script`: the autoreduce_workspace script that reproduces the result, as a relative path with forward slashes
  that starts `scripts/` and ends `.py`, with no `..` in it.
- `pyautoreduce_revision`: the PyAutoReduce commit it ran on, as the full 40-character lowercase SHA (not a
  short SHA or a branch name). It must be in a release: `git tag --contains <SHA>` lists the releases that have it.
- `result`: where the reproduced numbers are (an issue comment, a Cortex ledger entry or a results page). Any
  non-empty text.

The checks are on the format only. They do not confirm that the script exists in autoreduce_workspace or that
the commit is in a release: the person ruling the bar checks that.

## Decision pages

When a person rules a bar that is not `unresearched`, add a page here named `<instrument>_<filter>_<product>.md`, for example
`hst_acs_F814W_mosaic.md`. Use this template:

```markdown
# hst_acs F814W mosaic — stars bar

- **Row:** hst_acs / F814W / mosaic
- **Bar:** bar1_stars
- **Verdict:** passed
- **Date:** 2026-12-20
- **Ruled by:** <name>

Bar 1 verdict: passed

Bar 2 verdict: unresearched

## Evidence

- Numbers: core residual 0.7% of peak on 12 stars.
- Figures: <link>
- Cortex ledger: <link>
- Downstream script: <autoreduce_workspace or autolens_workspace_test script that reproduces it>
```

One page covers both bars of a row; add a section per bar when both are ruled.

Every page carries one line per bar that the tests read: `Bar 1 verdict: <status>` and `Bar 2 verdict: <status>`,
each alone on its line, with the status written exactly as in the YAML (`unresearched`, `in_research`, `passed` or
`failed`). Separate the two lines with a blank line so they render as two paragraphs. The tests fail when a page
leaves one out, states it twice or disagrees with the YAML, so changing a status means changing the page too.

## Changing a row

1. Edit the row in `autoreduce/maturity.yaml`. Set `ruled: true` only for a human verdict, and add the decision page.
2. Run the tests: `python -m pytest test_autoreduce/test_maturity.py`.
3. Regenerate the workspace surfaces from an autoreduce_workspace checkout, with this PyAutoReduce installed:

   ```bash
   python tools/maturity_surfaces.py --write
   python tools/maturity_surfaces.py --check
   ```

4. Commit both repositories, PyAutoReduce first.
