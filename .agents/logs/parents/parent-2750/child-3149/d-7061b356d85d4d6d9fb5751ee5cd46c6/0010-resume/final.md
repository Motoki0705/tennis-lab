`curated-3149-r2` を固定し、改修記録を `96a3f869784e2f382bac40e5abf1a56b4e0293b9` にコミットしました。再実行で6つのmanifestのSHA-256が一致し、関連pytestは145件通過しました。 [改修記録](https://github.com/Motoki0705/tennis-lab/blob/96a3f869784e2f382bac40e5abf1a56b4e0293b9/knowledge/runs/run-i3149-domain-corpus-fix/round-2/README.md)

採用した自然抜粋35行は全行の点検記録が揃いました。固定48件では欠けていた自然抜粋を1件復元し、r2で対応を確認できたのは8件です。出典数を満たす必須セルはNが11/34、Mが17/34でした。内部Codexの残り出力枠は19,836 tokenで、次の審査の予約45,000 tokenを下回ったため、新規収集は0件です。 [固定48件の対応表](https://github.com/Motoki0705/tennis-lab/blob/96a3f869784e2f382bac40e5abf1a56b4e0293b9/knowledge/runs/run-i3149-domain-corpus-fix/round-2/fixed-48.md)

このHEADでpush前の規約テストを起動しました。結果を確認して同じPR #3298を更新します。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261203T004208Z_ee3f3b323397_corpus-fix-r2-prepush"]}}