"""
Tests for Accessibility function.

The correctness of the function is veryfied by matching the output to
manually calculated values, using very simple dummy dataset.

"""

__author__ = "Lenka Hasova haska.lenka@gmail.com"

import numpy as np

from ..flow_accessibility import Accessibility, _generate_dummy_flows


class TestAccessibility:
    def test_accessibility(self):
        flow = _generate_dummy_flows()
        flow = flow.loc[
            :,
            [
                "origin_ID",
                "destination_ID",
                "distances",
                "volume_in_unipartite",
                "dest_masses",
                "results_all=False",
            ],
        ]
        flow["acc_uni"] = Accessibility(
            dest_nodes=flow["origin_ID"],
            distances=flow["distances"],
            weights=flow["volume_in_unipartite"],
            masses=flow["dest_masses"],
            all_destinations=False,
        )

        np.testing.assert_array_equal(flow["results_all=False"], flow["acc_uni"])

    def test_fractional_distances(self):
        flow = _generate_dummy_flows()
        args = flow["origin_ID"], flow["volume_in_unipartite"], flow["dest_masses"]
        whole = Accessibility(args[0], flow["distances"], args[1], args[2])
        tenth = Accessibility(args[0], flow["distances"] / 10, args[1], args[2])
        np.testing.assert_allclose(tenth, whole / 10)

    def test_all_destinations(self):
        """Missing flows do not matter when all destinations compete."""
        flow = _generate_dummy_flows()
        nodes, dist, mass = flow["origin_ID"], flow["distances"], flow["dest_masses"]
        volume = flow["volume_in_unipartite"]
        result = Accessibility(nodes, dist, volume, mass, all_destinations=True)
        expected = Accessibility(nodes, dist, volume * 0 + 1, mass)
        np.testing.assert_allclose(result, expected)
