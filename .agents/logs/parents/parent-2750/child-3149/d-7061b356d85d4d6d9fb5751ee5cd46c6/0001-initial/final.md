第1段の改修コードを `b808ca18446f6d903d3cc161c6c93997473a4364` にコミットしました。出典を先に棚卸しする台帳、抜粋の成立条件、文ごとの正例・対比ラベル、研究の方法・結果、出典セルの回帰を検査します。関連pytestは87件通過（新規12件、6.76秒）。pre-commitのruffとmypyも通過しました。

`curated-3149-r1` のclean manifestを固定し、既知の300項目と全train章節を照合する棚卸しジョブが実行中です。clean manifestのSHA-256は `7860426c2c53cfa412c2300bed4b0a55fe1604aaa6a1c5ea330385ed0df809cd` です。ジョブ結果を受け取ってから、教材生成と検査、同一分母での旧版比較、第2段の取得可否確認、PR作成に進みます。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261202T110208Z_90d69a8233e6_domain-corpus-inventory"]}}