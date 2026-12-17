"""Golden-output test: the residual summary table on the local sample must not change.

Run:            pytest tests/                      (about 1 min)
Re-record:      UPDATE_GOLDEN=1 pytest tests/      after an *intended* change; check the diff in git first.

It only checks that the output did not change, not that it is correct.
Skipped when Samples/step3_nano_1.root is missing (it is not in git).
"""
import os
import sys

import pandas as pd
import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SAMPLES = os.path.join(REPO, "Samples")
GOLDEN = os.path.join(REPO, "tests", "golden", "summary.csv")

pytestmark = pytest.mark.skipif(not os.path.exists(os.path.join(SAMPLES, "step3_nano_1.root")),
                                reason="local sample Samples/step3_nano_1.root not available")


def normalise(df):
    """Fixed row order, so the comparison does not depend on dict/groupby order."""
    keys = [c for c in df.columns if not c.startswith("hist_")] + ["hist_var"]
    return df.sort_values(keys).reset_index(drop=True)


def test_summary_table_matches_golden(tmp_path):
    sys.path.insert(0, REPO)
    import run

    df = normalise(run.main(path=SAMPLES, outdir=str(tmp_path / "plots")))

    # compare through CSV on both sides, so dtypes are parsed the same way
    new_csv = tmp_path / "summary.csv"
    df.to_csv(new_csv, index=False)

    if os.environ.get("UPDATE_GOLDEN"):
        df.to_csv(GOLDEN, index=False)
        pytest.skip(f"golden output re-recorded: {GOLDEN}")

    assert os.path.exists(GOLDEN), "no golden output yet: run once with UPDATE_GOLDEN=1"
    pd.testing.assert_frame_equal(pd.read_csv(new_csv), pd.read_csv(GOLDEN), rtol=1e-6)
