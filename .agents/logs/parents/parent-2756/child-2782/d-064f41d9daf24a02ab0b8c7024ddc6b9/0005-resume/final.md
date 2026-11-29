PR #2791 のレビュー指摘2件を修正し、同じ branch にステージしました。公開前にノード宣言・成果物参照・`SceneResult` の版を照合します。追加4件では、v2とv3の双方向の不一致を拒否し、既存の `scene.json` と公開済みファイルを保持することを確認しました。

`model_identities` の import を定義元へ統一しました。追加点検で見つかった `json_value` と `write_json_atomic` の旧転送も削除しました。対象単体テスト50件、PR全体の Ruff・mypy、wheel 内の互換 manifest 12件のバイト照合が通過しています。

修正後のキャッシュ digest は計測済みです。回帰スイートと frozen V4 監査の結果を確認してから commit・push し、PR 本文を更新します。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261129T012628Z_03697db3a0c2_phase1-review-regression","20261129T012628Z_f8606b896c5b_phase1-review-frozen-v4"]}}