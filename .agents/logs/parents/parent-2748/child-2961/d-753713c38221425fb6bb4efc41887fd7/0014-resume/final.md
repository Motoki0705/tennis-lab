正式レビューの指摘7件に対応し、既存の [PR #2997](https://github.com/Motoki0705/tennis-lab/pull/2997) に push しました。PR 本文も検証結果と記録へのリンクに更新済みです。

- 実装 HEAD `6135eb0dd83bbb1870d595104931a389c9f1c10c`
- 取り込んだ main `78a31b674d1b14f3f7eabf27c87da26722c8b9ee`（#2993 を含む）
- 記録 HEAD `01739dee37c7b14f4d20e4dbb1615879448b3805`

| 指摘 | 対応と検証 |
| --- | --- |
| M0 | 両段で検出モデルの実行来歴を強制。`test_point_replay_loads_the_detector_from_the_receipt` と `test_point_read_rejects_unexecuted_detectors` |
| M1 | 窓の時刻・メディアと上流工程の完了記録を照合。`test_release_rejects_a_shifted_window_with_an_unchanged_dataset_index` と `test_release_rejects_a_superseded_court_receipt` |
| M2 | 窓レポートと書き出しを元映像・同期値・書き出し設定に束縛。`test_window_report_and_reuse_reject_different_media_bindings` |
| M3 | 共通の整数フレーム軸でチャンクを連結。`test_fractional_chunks_use_one_output_and_source_frame_grid` |
| M4 | 選手位置は窓内の点分割に使う設計を明記。弱い飛行が時間余白に含まれる挙動を `test_tail_padding_can_include_a_flight_that_cannot_seed_a_window` で固定 |
| M5 | 留保区間と前後3秒を除いて再選定。`repro-review.sh` で採用結果と孤立 test を再現 |
| M6 | SceneResult 本体の v2 と特徴量の実行来歴を強制。`test_detector_window_validates_scene_body_and_feature_provenance` と `test_detector_window_release_uses_observed_boundaries_and_scene_v2` |

旧チャンクでは元フレーム6件が欠けていました。窓と oracle に重なる3件は、元映像から別に書き出した2段目の窓にすべて含まれていました。修正後の軸では4カメラ×4境界で連続性を確認でき、修正後の実映像での再計測は #2992 に引き継ぎます。[境界監査](https://github.com/Motoki0705/tennis-lab/blob/01739dee37c7b14f4d20e4dbb1615879448b3805/knowledge/runs/run-i2961-unsegmented-auto-pilot/README.md#チャンク境界の監査)

再選定でも WASB top-8 と同じ窓設定が選ばれました。設定を固定して旧試験軌道を再評価すると、9窓で区間の77.08%を占め、oracle 12/12本を被覆しました。孤立 test のCPU再生は11/11本でした。[再選定の記録](https://github.com/Motoki0705/tennis-lab/blob/01739dee37c7b14f4d20e4dbb1615879448b3805/knowledge/runs/run-i2961-window-selection/README.md#留保区間を除いた再選定)

ローカル検証ジョブは終了値0、全体で436.05秒でした。単体495件（22.48秒）、PostgreSQL結合41件（70.53秒）、パイプライン結合・境界検査82件（146.95秒）、CLI設定契約2件（146.61秒）が成功しました。`db check` は差分0件で、Ruff・mypy も通りました。

[実装 PR の CI](https://github.com/Motoki0705/tennis-lab/actions/runs/46413672913) は確認時点で実行中です。[記録ブランチの CI](https://github.com/Motoki0705/tennis-lab/actions/runs/46412755913) は成功しました。

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}