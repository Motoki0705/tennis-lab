E005 を `codex/parent-3277-issue-3308-e005` にコミットしました。開始は `9d5ac398585b813cce76ef8e7e0c3686ac1bb706`、実行は `8e5502a7cadd98df03fb7274292b8ce099f4d858` です。

単一外れ視点の除外で初めて通るフレームに、前後8フレーム以内の元の mesh 有効行との物理 heading 差が45°以下という条件を加えました。棄却時は使用した基準フレーム、角度差、理由を診断に記録します。 [実装差分](https://github.com/Motoki0705/tennis-lab/blob/8e5502a7cadd98df03fb7274292b8ce099f4d858/outputs/e005/implementation.patch)

pytest は59件成功（新規7件、6.13秒）。pre-commit の ruff・mypy も通過しました。円周補間を直線補間に変えると、新規テストが失敗することを確認しました。

E002 の参照・基準バンドルの SHA-256 を照合し、validation 11クリップの CPU 再生を起動しました。固定評価の採点と既定値での出力一致を確認した後、回収・棄却フレームの品質を集計します。 [ジョブ情報](https://github.com/Motoki0705/tennis-lab/blob/8e5502a7cadd98df03fb7274292b8ce099f4d858/outputs/e005/validation.nCE6wf/job.json)

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261203T034909Z_8e12c33c9689_e005-validation"]}}