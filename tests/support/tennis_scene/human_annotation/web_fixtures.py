import pytest

from src.tennis_scene.human_annotation.storage import save_annotation
from src.tennis_scene.human_annotation.web.service import Editor


@pytest.fixture
def editor(two_camera_project, two_camera_infos, match_layout):
    save_annotation(match_layout, two_camera_project)
    return Editor(two_camera_project, two_camera_infos, match_layout)


def _match_payload(*, no_ad=False):
    return {
        "sides": {"A": "青", "B": "赤"},
        "rules": {
            "type": "tennis",
            "best_of": 3,
            "no_ad": no_ad,
            "final_set": "tie_break",
        },
        "first_server": "A",
    }


def _anchor_winner(*, before, winner):
    return {
        "status": "confirmed",
        "before": before,
        "before_source": "anchor",
        "server": None,
        "server_source": "auto",
        "winner": winner,
        "note": "",
    }
