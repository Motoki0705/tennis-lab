PT16 の全7精度ジョブが完了し、各条件で6,844画像の採点結果を確認しました。共通 score ≥0.50 の保存値では、TAQ-MOTR Mix 標準が Recall@0.50／0.75 で **75.96%[local path]、MeMOTR 標準が **21.08%[local path] でした。全予測のハッシュ照合と bootstrap 判定を開始しました。

Co-DINO の連続区間計測も完了しました。定常 P50 は Swin-L が672.37 ms、ViT-L が1,331.64 msです。速度12条件の全24試行で外部 CPU 負荷が基準を超え、事前規則上の Pareto 採用点は0件です。

集計と `004/cam3`・`028/cam3` の overlay を独立したローカルジョブで起動しました。集計コードの HEAD は `e8ed73318e3850ca9ac7e7d8d76ab8d77ef1d493` です。対象テスト44件と再現手順テスト14件が成功し、1件はスキップでした。pre-commit は通過しました。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261202T115451Z_72439749c5d2_temporal-pt16-analysis","20261202T115451Z_f3a01bd6e5be_temporal-pt16-overlays"]}}