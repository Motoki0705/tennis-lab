#2787 の実装を `aa8961ce7022675f2dddb2fa0a5fbeb879ee1386` にコミットしました。レシピ名・出力パス、モデル資産、DAG 組立を `recipes/` 内の3モジュールに分離し、旧2ファイルを削除しました。

- 基準コミットから採取した DAG 回帰9件と preflight 29件が通過しました。Ruff・mypy も通過し、有効なコード・設定・README に旧パス参照は0件でした。
- 比較基準 `a21d8709c81aef54e3b0a82b01dc21df77ebfad6` に対し、`src` の digest 対象は4件追加・2件削除・10件変更でした。全 `src` の digest を使う標準系と `multiview_scene` は次回実行時に再計算対象になります。既存の互換 manifest 12件はバイト一致し、`multiview_pose` と `multiview_tracking` の個別 digest も一致しました。

横断回帰と PostgreSQL 17 結合テストを起動済みです。結果を受領後、依存 PR のマージ状況を再確認し、ready PR を作成します。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261129T044303Z_67239678afed_recipe-scene-regression-2787","20261129T044303Z_a3f17e252618_recipe-postgres-2787"]}}