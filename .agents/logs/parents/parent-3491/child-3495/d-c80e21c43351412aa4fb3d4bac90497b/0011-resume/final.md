事前登録 `70ae41dbc64c36778e943f4785361b1d2bd99fbf` の4条件を確認し、val の評価ジョブを1件投入しました。固定 main の baseline を両モード・全14条件で測り、保存済みの val 採点との一致を確認してから、E012 `d181425fe286e4f97dfaca7537799ee08d66fa56` の全有効版を1回だけ採点します。

同じ実行の中で、E008 が適用されたサーブの正誤と点別の確定・保留の差を記録します。両方の固定コミットで合成入力による採点と一時データの受け渡しを検証しました。ジョブには条件ごとの採点開始・完了を記録する処理を入れています。 [実行スクリプト](https://github.com/Motoki0705/tennis-lab/blob/d181425fe286e4f97dfaca7537799ee08d66fa56/outputs/e012-val/measure.sh)

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261205T024416Z_da5c8db32e05_e012-val-once"]}}