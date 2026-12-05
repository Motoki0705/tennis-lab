E008 の候補をレビュー後の起点 `dd821c2f6d3adc5305755d506a86a9c465781aa5` に適用し、`bfd1ade85204f56a0bbb5982e13bdb40d8fba6e7` でコミットしました。関連テスト88件と Ruff・mypy の pre-commit が通りました。

再測定した baseline は、両モードの全28条件で既存記録とレビュー後の記録に一致しました。新しい評価コードも、条件ごとに指定 split の合算 `overall` を出します。`compare` が連結経路の判定に使うため、保存時には `overall` と `train` の一致を検査します。

0.12 m は E002 の較正値を候補 branch 内の定数に採用しました。コード上の定数は独立で、再較正は行っていません。確定した候補 HEAD でも、`clip_050` の局所判定が参照 v2 の `net_error`・決め手 e014・終端 e015（752フレーム）と一致しました。[22点の分析](https://github.com/Motoki0705/tennis-lab/blob/bfd1ade85204f56a0bbb5982e13bdb40d8fba6e7/outputs/e008/hold-analysis.md)

両モード・train の全条件評価と `compare` を投入しました。全試合 DP の指標と誤確定は、その結果を照合してから push します。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261205T012757Z_a38635f5d490_e008-candidate-train"]}}