[#2888](https://github.com/Motoki0705/tennis-lab/pull/2888) のレビュー4件を同じブランチに反映しました。ローカルHEADは `7e0d37dfa91a1545fbcd099729023d5126ce513f` です。`main` を取り込み、公開処理の再export削除、動的importとanalyticsの境界検査、注釈版・manifest・SceneResultの対応表を更新しました。pushは横断検証の結果確認後に行います。

境界テスト48件、analytics単体155件、pre-commitのRuffとmypyが通過しました。故障注入13件は注入時に拒否され、除去後に通過しました。`main` 比で `src` のPythonファイル33件が変わり、全体と互換manifest適用後のdigestが変わりました。互換manifest 12件とpose・trackingの範囲digestは一致しました。

#2827との仮マージは競合なしで、analyticsの禁止依存は0件でした。再export検査では `point_outcome.evidence.NET_PLANE_GUARD_M` が1件検出されました。#2827側の `evidence.py` と `evaluation.py` を定義元参照へ移すと解消できます。[PR #2827](https://github.com/Motoki0705/tennis-lab/pull/2827)

横断pytest、PostgreSQL 17、CLI・Hydra・UI、実データの保存済み成果物の検証を登録しました。結果を受け取ったターンでPR本文を更新し、同じready PRへpushします。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261129T084721Z_efd781bd8d35_tennis-scene-pytest-review1-2789","20261129T084720Z_107bfc4b73bc_tennis-scene-postgres-review1-2789","20261129T084720Z_ba9c0d5ed0e3_tennis-scene-smoke-review1-2789","20261129T084720Z_ecfc1b3e8c4c_tennis-scene-archives-review1-2789"]}}