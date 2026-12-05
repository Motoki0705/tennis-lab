"""Register serve analysis snapshot metrics."""

import sqlalchemy as sa
from alembic import op
from alembic.util import CommandError

revision = "0012"
down_revision = "0011"
branch_labels = None
depends_on = None

_TABLE = "metric_snapshots"
_PREVIOUS_RATES = (
    "point.win_rate",
    "serve.point_win_rate",
    "serve.first_in_rate",
    "serve.first_point_win_rate",
    "serve.second_point_win_rate",
    "serve.double_fault_rate",
    "serve.ace_rate",
    "return.point_win_rate",
    "return.in_play_rate",
    "shot.type_share",
    "shot.terminal_error_rate",
    "conditional.point_win_rate",
    "game.service_win_rate",
    "game.return_win_rate",
    "score.break_point_conversion_rate",
    "score.break_point_saved_rate",
    "score.game_point_conversion_rate",
    "score.match_point_conversion_rate",
    "conditional.shot_error_rate",
    "conditional.landing_out_rate",
    "conditional.landing_geometry_out_rate",
    "conditional.landing_point_win_rate",
    "shot.miss_rate",
    "shot.net_error_rate",
    "shot.out_long_rate",
    "shot.out_wide_rate",
    "shot.out_both_rate",
)
_SERVE_RATES = ("serve.type_share", "serve.course_share")


def _replace_bounds_constraint(rates: tuple[str, ...]) -> None:
    name = op.f("ck_metric_snapshots_bounds_rate")
    op.drop_constraint(name, _TABLE, type_="check")
    op.create_check_constraint(
        name, _TABLE, "estimate_kind <> 'bounds' OR metric_id IN ("
        + ", ".join(map(repr, rates)) + ")",
    )


def upgrade() -> None:
    _replace_bounds_constraint((*_PREVIOUS_RATES, *_SERVE_RATES))


def downgrade() -> None:
    active = op.get_bind().execute(
        sa.text(
            "SELECT EXISTS (SELECT 1 FROM metric_snapshots WHERE metric_id IN :metrics)"
        ).bindparams(sa.bindparam("metrics", expanding=True)),
        {"metrics": (*_SERVE_RATES, "serve.mean_speed")},
    ).scalar_one()
    if active:
        raise CommandError("Serve analysis snapshots require analytics revision 0012")
    _replace_bounds_constraint(_PREVIOUS_RATES)
