保存済みtestの集計を修正し、CPUジョブ `20261130T084949Z_0a53aa10a96b_i2855-analyze-saved-test-gate-parity` を起動しました。比較CLIは成功済みの1回の出力を使います。

前回の集計は、clip 064の棄却候補をfloat64の関節座標から投影したため、現行mesh gateが保存した残差との照合で停止しました。現行と同じfloat32に丸めてから投影すると、棄却候補30件すべてで保存値と一致し、40 pxのgate判定も全件一致しました。精度変換は照合にだけ適用し、ペア差の採点はvalidationと同じ手順で行います。[診断・ジョブ記録](https://github.com/Motoki0705/tennis-lab/blob/4004ac4acaf086a8511c62695fb6c29200720387/outputs/validation-2855/turn6-analysis-retry-job.json)

担当branchのHEADは `4004ac4acaf086a8511c62695fb6c29200720387` です。validationとの比較表とE5の判定は集計結果の受領後に確認します。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261130T084949Z_0a53aa10a96b_i2855-analyze-saved-test-gate-parity"]}}