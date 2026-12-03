M1・M2 の修正と再測定の記録をコミットしました。ローカル HEAD は `6fbb7a37a736ca761133ce7a56715ec85549f513` です。

- **M1**　空中の追加バウンドは両境界で保留され、観測された第2バウンドでは勝者・終端が確定しました。修正後の無介入照合で NPY 345件、ルールイベント列69本、C14 の参照3ハッシュが一致しました。B 系列19条件も、観測・ルール列のハッシュ、統計セル、採点が一致しました。
- **E 系列**　対照の接触 F1 は0.999から0.762、勝者確定は観測境界19点・既知境界17点から両方0点になりました。全15条件で勝者・終了原因の確定が0件となり、誤確定率は分母0で未定義です。後続バウンドを1件補うだけでは確定が戻らなかったため、指定時刻での観測支持の不足も結論に反映しました。 [修正前後の表](https://github.com/Motoki0705/tennis-lab/blob/6fbb7a37a736ca761133ce7a56715ec85549f513/knowledge/runs/run-meiji-v6-error-propagation-pilot/README.md%23%E4%BA%8B%E5%89%8D%E7%99%BB%E9%8C%B2%E3%81%8B%E3%82%89%E3%81%AE%E9%80%B8%E8%84%B1)
- **M2**　上下限のみのセルを含め、Auto の第2サービス時ポイント勝率が **6/8 → 8/8（+25 pp）** と CSV・Markdown の両方に出ることを確認しました。 [確認表](https://github.com/Motoki0705/tennis-lab/blob/6fbb7a37a736ca761133ce7a56715ec85549f513/knowledge/runs/run-meiji-v6-error-propagation-pilot/decision-material.md)

事前登録の JSON はバイト一致し、Markdown の差分は実行コマンドへの `-B` 追記でした。ノード184と summary を更新し、最新取得の `main` に対して knowledge 855ノードでエラー・警告0件を確認しました。規約テストを起動済みです。結果確認後に [PR #3371](https://github.com/Motoki0705/tennis-lab/pull/3371) へ push します。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261203T073537Z_2d003004947f_c17-major-prepush"]}}