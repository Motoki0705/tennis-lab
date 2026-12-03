LSF `3456` は入力取得前の Drive 書き込みで `EXIT 1 / drive_unwritable` になりました。サーバーの終端記録は SSH で回収しました。Drive には投入時の `submitted` が残っています。

WSL は preflight 27件と人物検出・追跡を通過しましたが、選手観測によるコート向き判定の支持率が `0.185` で閾値 `0.20` を下回りました。同じクリップの保存済み観測を既定のボール方式で CPU 再生すると、支持率 `0.728`、次点との差 `0.194` で通りました。両環境で `court_side.evidence=ball` を明示し、同じ commit `e828ed96eee0268acc884c1333a176a48f9ac214` と入力で再実行します。 [#3095](https://github.com/Motoki0705/tennis-lab/issues/3095)

Drive への書き込みと読み戻しを確認して LSF `3457` を再投入しました。LSF は1スロットで `RUN`、サーバー側は `preflight` です。新しい run の Drive への状態保存は確認待ちです。WSL のボール方式も共有キューに登録しました。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261202T134525Z_3c5648d9938c_e2e-3095-meiji-ball-recover"]}}