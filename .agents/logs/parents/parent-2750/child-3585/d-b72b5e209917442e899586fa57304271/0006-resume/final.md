CPU LSF 3577 が正常終了しました。`eval-3585` で M2 の重み 2 shard と val 848 件の梱包 1,434 ファイルの SHA-256、train 3,349 件の manifest を照合しました。

[PR #3596](https://github.com/Motoki0705/tennis-lab/pull/3596) の HEAD `6690cddffcf04bc3f0fff53513e67885c243aabd` で、非思考・思考の各 4 件を順に排他 GPU へ投入・監視するジョブを起動しました。スモークの結果は待機中です。[実行記録](https://github.com/Motoki0705/tennis-lab/issues/3585#issuecomment-7438243662)

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261205T124851Z_bf157e6776cb_i3585-a0-m2-gates-eval-3585"]}}