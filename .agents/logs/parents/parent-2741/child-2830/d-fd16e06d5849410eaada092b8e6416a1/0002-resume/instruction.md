# #2830 続き: PR #2835 の正式レビュー（major 2件）を直す

正式レビュー（run `parent-2741-2bbdef5e46504d85a58070ab05ff4c0f`、HEAD `f20ea82`）のmajor 2件を、親が両方とも採用した。どちらも直して、このbranchへpushする。

## 1. LOESSが再捕捉の境界をまたぐ

WASBとtracklet DPは、実PTSの間隔や欠測長の上限で追跡を切り、別の軌道として再捕捉する。しかし `BallPointsModule._select`（`src/tennis_scene/pipeline/components/ball/ball_points.py`）は採用maskだけを `smooth_2d_coordinates` に渡す。LOESS（`src/utils/geometry/temporal_smoothing.py` の `_coordinate_loess`）はフレーム番号と公称FPSで区間を作るので、境界の反対側の候補が採用点の座標を動かす。動いた座標は `observed=true` のまま三角測量へ渡る。

レビューの数値例: 公称60 fps、欠測1フレーム、両側の実観測の実PTS間隔が約0.43秒、再捕捉前後の候補が x=100 px と x=500 px。既定LOESSで境界の採用点が約215 pxと385 pxへ移る。

- selectorが追跡を切った境界（実PTS間隔・欠測上限・再捕捉のすべて）を明示的な出力にし、LOESSの区間をその境界でも分ける。境界を推測で再計算しない。
- LOESSが使った境界（軌道IDなど）をschema v5の出力に保存し、後段の診断と動画で再捕捉を区別できるようにする。
- `current` の経路は変えない。保存済みv4との配列一致を保つ。
- レビューの数値例を含むテストを、selectorの出力ではなくコンポーネント（`BallPointsModule.process`）の出力で書く。境界の両側の採用点が、反対側の候補に動かされないことを確かめる。WASBとtracklet DPの両方で確かめる。

## 2. schema v5で既存の接続テスト2件が失敗する

PR CI（https://github.com/Motoki0705/tennis-lab/actions/runs/46224364963）でも失敗している。

- `tests/unit/tennis_scene/pipeline/test_orchestrator.py::test_runtime_dependencies_come_from_component_declarations`（`assert 5 == 4`）
- `tests/integration/tennis_scene/test_scene_join_provenance.py::test_excluded_middle_camera_preserves_observations_id_switch_and_world_points`

期待値をv5に更新する。既存の下流接続・軸・数値の検証は弱めない。同じ理由で失敗する他のテストが無いか、`ball_points` のschema版を参照するテストを検索して確かめる。

## 検証と受け渡し

関連テスト（ball selection・temporal smoothing・ball_points・orchestrator・scene join provenance・ball3d）、`clip_037` の `current` と保存済みv4の一致確認、pre-commitを通してpushする。各majorに対して、修正commit・追加/更新したテスト・結果を報告する。PR CI完了前に `state: "done"` を返す。
