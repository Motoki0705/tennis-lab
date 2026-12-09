全9候補と自作基準線の机上比較を [#4066 に投稿](https://github.com/Motoki0705/tennis-lab/issues/4066#issuecomment-7552852266)し、Open WebUI v0.14.0 と LibreChat v0.8.9 を PoC 対象に選びました。

Docker イメージの取得がタイムアウトしたため、公式の Python パッケージと npm ソースに切り替えました。val のテニス・ソフトテニス各1件は元 MP4 の SHA-256 を照合済みです。スタブの要求保存と Open WebUI フィルターの単体確認にも合格しました。準備資料4点は E: で照合済みです。

導入と M2 の CPU 計測結果を受け取り次第、実機で MP4 添付とサンプル指定の送信を検証します。UI からの実際の要求、L2 差分、採点案は未確定です。

PARENT_RESULT {"schema_version":2,"state":"waiting","wait":{"kind":"local","job_ids":["20261209T135028Z_1decc93e8964_i4066-openwebui-pypi","20261209T135029Z_03cb838fc5ed_i4066-librechat-source","20261209T135254Z_f46803ebf11e_i4066-mongodb-tarball","20261209T135359Z_014428106ec6_i4066-reference-tokens"]},"pr":null,"head":null,"verification":[{"status":"passed","summary":"全9候補と自作基準線の出典付き比較を #4066 に投稿"},{"status":"passed","summary":"val 2件の元動画、スタブの要求本文保存、Open WebUI フィルターの単体確認、E: の準備資料4点を照合"},{"status":"failed","summary":"Docker イメージ取得はレジストリ応答のタイムアウト。公式ソース配布の導入を開始"},{"status":"not_run","summary":"UI経由の要求採取、標準添付のL1/L2比較、C3のG1照合は未確認"}]}