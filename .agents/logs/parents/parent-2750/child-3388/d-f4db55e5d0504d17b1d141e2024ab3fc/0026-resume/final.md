HEAD `47702d3ea4e618e195abc7dd2b4bbe1ffaf9b1f9` の規約テスト292件が通過し、meiji-ia に反映しました。

3484 と同じ非思考64件で、同時要求数4・8、バッチ上限8,192・16,384トークンを比較する処理を起動しました。採点結果と生成文の一致率、所要時間を記録し、最速の設定で MTP の効果も測ります。GPU ジョブは `-n 1` で順に投入し、監視は SSH 切断時に再接続します。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261204T013955Z_5c3c725fc814_eval-3388-watch-m4-parity"]}}