#3134の入力utilityを `codex/parent-2750-issue-3134-primary` の `856442084856fd86df15cbc82741cbcce281a696` にコミットしました。指定4モデルすべてで、固定revisionのprocessorとtokenizerを重みなしで取得できました。

実RGBを使った4件の結合テストで、質問・映像・assistant開始部分が `-100` になり、回答本文と終了tokenだけがloss対象になることを確認しました。CPTの文書境界を含む単体・結合テストは6件成功、pre-commitは成功、push前の規約テストは210件成功です。

明治multiview-v4の `clip_000/e001` を使った576条件の計測を実行中です。途中確認時点では384条件を処理し、processorの拒否は0件でした。短辺448・720はprocessorに渡す動画の寸法とし、2×2タイルでは各視点の短辺がその半分になります。

[仕様表とVRAM試算]([local path])は作成済みです。残作業は全格子のJSON・入力hash・実行ログの照合と、実装・記録のPR作成です。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261201T151845Z_ef19c8789f5c_vlm-inputs-prepush","20261201T152240Z_440e0bc8d267_vlm-input-grid"]}}