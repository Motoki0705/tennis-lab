#2787 の ready PR を作成しました。レシピ名と保存先、モデル資産、DAG 組立を `recipes/` の3モジュールへ分離し、旧2ファイルを削除しました。 [PR #2861](https://github.com/Motoki0705/tennis-lab/pull/2861)

- HEAD `aa8961ce7022675f2dddb2fa0a5fbeb879ee1386`。ブランチは `codex/parent-2756-issue-2787-primary`、base は #2816 の `codex/parent-2756-issue-2785-v2` です。
- 横断テスト1,581件が1,053.87秒、PostgreSQL 17.12 結合テスト20件が28.86秒で通過しました。基準コミットとのDAG比較9件、Ruff・mypy、旧パス参照0件を確認しました。
- `src` の digest 対象は4パス追加・2パス削除・10パス変更です。標準系と `multiview_scene` は次回実行時に再計算対象になります。既存の互換 manifest 12件はバイト一致し、`multiview_pose` と `multiview_tracking` の個別 digest も一致しました。

実動画でのGPU推論と運用ストアの再計算は未実施です。PR CI はキュー登録済みです。 [CI 実行](https://github.com/Motoki0705/tennis-lab/actions/runs/46227510015)

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}