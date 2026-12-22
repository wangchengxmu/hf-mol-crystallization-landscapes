"""Grouping, binned display, and protocol checks independent of model fitting."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import numpy as np
from scipy.spatial.distance import cdist

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from map_checks import atlas, near_groups


class MapChecks(unittest.TestCase):
    def test_close_groups_never_split(self):
        for linker in atlas.SYSTEMS:
            records = atlas.load_system(linker)
            x = records[atlas.FRACTION_COLUMNS].to_numpy()
            close = cdist(x, x, metric="chebyshev") <= 1e-4
            revised = near_groups(records)
            ids = revised.formulation_group_id.to_numpy()
            self.assertFalse(np.any(close & (ids[:, None] != ids)))
            np.testing.assert_allclose(revised.groupby("formulation_group_id").formulation_weight.sum(), 1.)

    def test_markers_preserve_protocol_and_all_rows(self):
        for linker in atlas.SYSTEMS:
            frame = atlas.load_system(linker)
            groups = atlas.grouped_observations(SimpleNamespace(system=linker, frame=frame))
            members = groups.assign(sample_id=groups.sample_id.str.split("|")).explode("sample_id")
            self.assertCountEqual(frame.sample_id, members.sample_id)
            lookup = frame.set_index("sample_id").loc[members.sample_id]
            for c in ("linker_mM", "reaction_time_min", "formic_acid_M"):
                np.testing.assert_allclose(lookup[c], members[c])
            if linker == "BBC":
                self.assertEqual(len(groups.loc[groups.formulation_group_id == "G041"]), 2)
                self.assertAlmostEqual(groups.loc[groups.y_anchor == 0, "linker_mM"].max(), .896, delta=.001)
