E003 を `codex/parent-3277-issue-3308-e003` の `8a2ff8bef2893592bc287a03b970b0c8662907c6` にコミットしました。pytest 60件が通過し、pre-commit の Ruff と mypy も通過しました。

配置 solver は三角測量済みの3D関節から yaw と平行移動を求めます。`solver_method=whole_then_view_refit` を指定すると、40 px 超の1視点を外して対象フレームの3D関節から再計算します。残存視点の最大残差が元の配置以下で、40 px と既存の速度ゲートを通ったときに更新します。scale は初回 fit の値を使います。

開始コミット `0bc1cec7d843ad0b8a50dd12adebf127dd4b0989` で validation 11 clip の参照と基準を再生し、#3307 の検証時と全22ファイルの SHA-256 が一致しました。候補の採点、無効設定での一致確認、回収フレームの品質集計はジョブ結果の受領後に報告します。[実行コマンド](https://github.com/Motoki0705/tennis-lab/blob/8a2ff8bef2893592bc287a03b970b0c8662907c6/outputs/e003/validation-qIHTIZyt/replay-candidate-and-score.sh)

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261203T031155Z_8dcf4d58e24e_e003-candidate-score","20261203T031337Z_7a04854b93e8_e003-disabled-and-refits"]}}