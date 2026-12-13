[PR #4643](https://github.com/Motoki0705/tennis-lab/pull/4643) の検証結果を更新しました。**#4570との統合順について親の判断が必要です。**

- pose 501件とWeb events 1,034件の移行・照合を完了しました。
- 関連pytest 205件、Node 18件、prepush 373件、pre-commitが合格しました。
- 全体CIの失敗IDはPR 206件、main 217件、共通205件です。PR固有の1件は、#4570担当の統計処理が旧readerを呼び出すために発生しています。
- #4570の変更と組み合わせた一時環境では27件が合格し、実データのHTTP表示と統計側の関節点も一致しました。

両変更を含む版で全体CIを再比較することを提案します。旧形式の互換処理は追加していません。[判断依頼の記録](https://github.com/Motoki0705/tennis-lab/issues/4571#issuecomment-7660371796)

PARENT_RESULT {"schema_version":2,"state":"needs_parent","wait":null,"pr":4643,"head":"ba306188d3eb5f897dfe30268a7e2fb7489faa50","verification":[{"status":"passed","summary":"pose 501 clip・224,362 frameとWeb events 1,034 clip・705,950 frameの照合完了。payload digest一致"},{"status":"passed","summary":"関連pytest 205件、Node 18件、prepush 373件、pre-commit合格"},{"status":"failed","summary":"全体CIでmainにない失敗1件。#4570担当の統計処理が旧形式のPlayerPoseStoreを呼び出すため、統合順の親判断が必要"},{"status":"passed","summary":"#4570の54d103d6eと組み合わせた一時環境で27件合格。実データのHTTP表示と統計readerの17関節点が一致"}]}