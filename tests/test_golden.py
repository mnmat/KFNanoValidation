"""Golden-output test: the summary tables on the local sample must not change.

Run:            pytest tests/                      (about 1 min: one run of run.main for all tables)
Re-record:      UPDATE_GOLDEN=1 pytest tests/      after an *intended* change; check the diff in git first.

One test per summary table (the keys of the dict run.main returns), golden files tests/golden/<name>.csv.
It only checks that the output did not change, not that it is correct.
Skipped when Samples/step3_nano_1.root is missing (it is not in git).
"""
import os
import sys

import pandas as pd
import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SAMPLES = os.path.join(REPO, "Samples")
GOLDEN_DIR = os.path.join(REPO, "tests", "golden")
TABLES = ["Residuals", "Langaus", "Uncertainty", "HitEfficiency"]   # keys of the dict run.main returns

pytestmark = pytest.mark.skipif(not os.path.exists(os.path.join(SAMPLES, "step3_nano_1.root")),
                                reason="local sample Samples/step3_nano_1.root not available")


def normalise(df):
    """Fixed row order, so the comparison does not depend on dict/groupby order."""
    if df.empty:
        return df
    keys = [c for c in df.columns if not c.startswith("hist_")] + ["hist_var"]
    return df.sort_values(keys).reset_index(drop=True)


def read_csv(path):
    """An empty table is written as an empty file, which pd.read_csv cannot parse."""
    try:
        return pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


@pytest.fixture(scope="module")
def tables(tmp_path_factory):
    """Run the full validation once for all tests."""
    sys.path.insert(0, REPO)
    import run
    return run.main(path=SAMPLES, outdir=str(tmp_path_factory.mktemp("plots")))


def test_all_tables_covered(tables):
    """A new summary table must get a golden file too: add it to TABLES."""
    assert sorted(tables) == sorted(TABLES)


@pytest.mark.parametrize("name", TABLES)
def test_summary_table_matches_golden(tables, name, tmp_path):
    golden = os.path.join(GOLDEN_DIR, f"{name}.csv")

    # compare through CSV on both sides, so dtypes are parsed the same way
    new_csv = tmp_path / f"{name}.csv"
    normalise(tables[name]).to_csv(new_csv, index=False)

    if os.environ.get("UPDATE_GOLDEN"):
        normalise(tables[name]).to_csv(golden, index=False)
        pytest.skip(f"golden output re-recorded: {golden}")

    assert os.path.exists(golden), f"no golden output for {name} yet: run once with UPDATE_GOLDEN=1"
    new, old = read_csv(new_csv), read_csv(golden)
    if old.empty or new.empty:
        assert old.empty and new.empty, f"{name}: one of new/golden table is empty, the other not"
        return
    pd.testing.assert_frame_equal(new, old, rtol=1e-6)
