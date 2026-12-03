#3346 を競合なしでマージしました。ブランチは `codex/parent-3226-issue-3300-primary`、HEADは `bf3a4c06000b0926d03ff52769d4b2ba838100d4` です。Ruff・mypyは通過しました。

**共有GPUの30分枠では、指定の実データ比較は収まらない見込みです。** `clip_027`・`clip_037` を空のstoreから1・4ワーカーで実行する場合、C1の模擬に #3301 の空store実測との差を加えると、標準から多視点までのGPU枠占有は約31〜42分です。GPUへの投入前に、枠を延長するか、検証範囲を見直すかの判断が必要です。実データ比較とPR作成は保留しています。 [見積もりの根拠と計算記録](https://github.com/Motoki0705/tennis-lab/issues/3300#issuecomment-7368390811)

同じHEADで、関連回帰試験、push前の規約試験、固定7本のCPU投入データ検証を起動しました。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261203T050545Z_74c0531cb9ee_i3300-normalization-regressions","20261203T050545Z_a5f257ee1701_i3300-normalization-prepush","20261203T050545Z_d96f932f9c2b_i3300-normalization-declarations"]}}