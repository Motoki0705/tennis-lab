PR #2865 の競合はローカルで解消済みです。D0ノードを **111 → 113** に振り直し、統合HEAD `592dce384cc72f5bf7d1441081b128e357353151` で、固定ソースによるCPU再現と記録の一致を確認しました。ジョブ `20261129T075011Z_cf835471589f_i2852-d0-verify-merged` は498.178秒で終了値0でした。診断表、manifest、表示画像、PC2 8本のハッシュが一致しました。 [PR #2865](https://github.com/Motoki0705/tennis-lab/pull/2865)

最新mainにも、`run-i2741-meiji-ball-evidence` と `run-meiji-body-placement-diagnosis` の112番重複が残っています。`kg_validate` はこの1件で失敗し、再現パス検査は638参照すべて通過しました。pushとPR本文の更新は保留中です。登録済みノードの重複を修復する方針を親に判断してもらう必要があります。

PARENT_RESULT {"schema_version":1,"state":"needs_parent","wait":null}