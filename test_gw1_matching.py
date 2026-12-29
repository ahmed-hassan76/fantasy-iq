import unittest
from unittest.mock import patch

import pandas as pd

from src.gw1_builder import build_gw1_candidate_pool


def _current_roster() -> pd.DataFrame:
    # "id" values deliberately differ from last season; only "code" is stable.
    return pd.DataFrame([
        # New goalkeeper who shares a surname/web_name with last season's MID.
        {"id": 1, "code": 999, "web_name": "Wilson", "full_name": "Ben Wilson", "position": "GK"},
        # Returning goalkeepers used to compute the GK median.
        {"id": 2, "code": 301, "web_name": "Keeper", "full_name": "Alan Keeper", "position": "GK"},
        {"id": 3, "code": 302, "web_name": "Gloves", "full_name": "Bob Gloves", "position": "GK"},
        # Returning MID with the namesake surname.
        {"id": 4, "code": 100, "web_name": "Wilson", "full_name": "Harry Wilson", "position": "MID"},
        # Returning FWD whose names changed completely since last season.
        {"id": 5, "code": 200, "web_name": "Joao Pedro", "full_name": "Joao Pedro Junqueira", "position": "FWD"},
    ]).assign(
        team_name_current="Test FC",
        price_m=5.0,
        status="a",
        chance_of_playing_next_round=100,
    )


def _previous_archive() -> pd.DataFrame:
    return pd.DataFrame([
        {"id": 50, "code": 100, "first_name": "Harry", "second_name": "Wilson", "web_name": "Wilson",
         "total_points": 168, "minutes": 2800, "starts": 30, "now_cost": 60},
        {"id": 51, "code": 301, "first_name": "Alan", "second_name": "Keeper", "web_name": "Keeper",
         "total_points": 100, "minutes": 3000, "starts": 34, "now_cost": 45},
        {"id": 52, "code": 302, "first_name": "Bob", "second_name": "Gloves", "web_name": "Gloves",
         "total_points": 140, "minutes": 3200, "starts": 36, "now_cost": 50},
        {"id": 53, "code": 200, "first_name": "Pedro", "second_name": "Silva", "web_name": "Pedro",
         "total_points": 120, "minutes": 2500, "starts": 28, "now_cost": 70},
    ])


class GW1MatchingTests(unittest.TestCase):
    def setUp(self):
        roster_patch = patch("src.gw1_builder.build_players_master_table", return_value=_current_roster())
        archive_patch = patch("src.gw1_builder.load_previous_season_players_raw", return_value=_previous_archive())
        roster_patch.start()
        archive_patch.start()
        self.addCleanup(roster_patch.stop)
        self.addCleanup(archive_patch.stop)

    def _pool(self) -> pd.DataFrame:
        return build_gw1_candidate_pool(use_cache=False, season_folder="2025-26", verbose=False)

    def test_new_gk_sharing_surname_with_mid_is_unmatched(self):
        pool = self._pool()
        ben = pool[pool["full_name"] == "Ben Wilson"].iloc[0]
        gk_median = pd.Series([100.0, 140.0]).median()

        self.assertEqual(ben["matched_previous_season"], 0)
        self.assertEqual(ben["total_points_sum"], gk_median)
        self.assertNotEqual(ben["total_points_sum"], 168)

    def test_returning_player_with_changed_name_matches_by_code(self):
        pool = self._pool()
        joao = pool[pool["full_name"] == "Joao Pedro Junqueira"].iloc[0]

        self.assertEqual(joao["matched_previous_season"], 1)
        self.assertEqual(joao["total_points_sum"], 120)

    def test_pool_has_one_row_per_current_player(self):
        pool = self._pool()
        roster = _current_roster()

        self.assertEqual(len(pool), len(roster))
        self.assertEqual(sorted(pool["id"].tolist()), sorted(roster["id"].tolist()))


if __name__ == "__main__":
    unittest.main()
