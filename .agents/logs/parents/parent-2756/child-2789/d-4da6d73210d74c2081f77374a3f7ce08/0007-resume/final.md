#2888 のレビュー修正後、最初の横断pytestは3,098件、video batch CLIは2件、PostgreSQL 17は20件が通過しました。CLI・Hydra・UIと保存済み成果物の検証も通過しました。

その後 `main` に入った #2879 との競合2件を解消しました。統合後のローカルHEADは `0088a22c1b321a38b7a3f269e047c9a0d137c197` です。SceneResult v5・動画設定・キャッシュ互換の108件と、変更Python 62ファイルのRuff・mypyが通過しました。より広い検証はこのHEADで再投入済みです。結果確認後に同じready PRへpushします。

既存12件と #2879 が追加した1件の互換manifestは、取り込み元 `main` とバイト一致です。選手ID連結のmanifestは4ファイルのハッシュ差を検出し、このHEADでは適用されません。全 `src` のdigestは変わり、pose・trackingの範囲digestは一致しました。

#2827との仮マージは競合なしで、禁止依存は0件でした。`point_outcome.evidence.NET_PLANE_GUARD_M` の再export検出1件は、#2827側で定義元参照へ移すと解消できます。[PR #2827](https://github.com/Motoki0705/tennis-lab/pull/2827)

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261129T090727Z_62b0c9672cc7_tennis-scene-pytest-review1-main2879-2789","20261129T090727Z_070d9fc58bff_tennis-scene-postgres-review1-main2879-2789","20261129T090727Z_55b98d49fe3c_tennis-scene-smoke-review1-main2879-2789","20261129T090727Z_7c25fdd0a4fc_tennis-scene-archives-review1-main2879-2789"]}}