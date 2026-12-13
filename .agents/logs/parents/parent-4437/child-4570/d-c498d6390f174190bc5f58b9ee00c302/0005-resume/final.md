[PR #4651](https://github.com/Motoki0705/tennis-lab/pull/4651) の初回CIで main にない失敗は2件でした。

- 教師マスク関連は、公開時に保留注記を保持するよう修正しました。関連93件と pre-commit が合格しています。
- 旧 pose HTTP テストは分担指定に従い未変更です。#4651 を先に統合するため、テストだけの修正可否について親の判断が必要です。

修正コミット `0537776b144f2773183e01834806043a420ab026` は未pushです。規約テスト、回帰、変異検査、実データ集計、初回CIの収集エラー比較を独立 job に渡しました。

PARENT_RESULT {"schema_version":2,"state":"waiting","wait":{"kind":"local","job_ids":["20261212T221037Z_c7ead5a1999e_i4570-prepush-0537776b1","20261212T221038Z_f63ae9aa3458_i4570-regression-0537776b1","20261212T221038Z_c2365b7b5b0f_i4570-contracts-0537776b1","20261212T221038Z_4b0b9aa7ced0_i4570-counts-0537776b1","20261212T221039Z_01fa82234df1_i4570-collections-54d103d6e"]},"pr":4651,"head":"54d103d6e5034c2706ca177a6b68bee20b4a1e39","verification":[{"status":"passed","summary":"基点とPR HEADで最終unknownと位置不明ジャンプの変異を検出し、復元後に両テスト合格"},{"status":"failed","summary":"初回CIはPR210件、main209件、共通208件の失敗。PRのみ教師マスクと旧pose HTTPの2件。両方でevent_vlmの収集エラーあり"},{"status":"passed","summary":"未pushの0537776b144f2773183e01834806043a420ab026で保留注記の消失を修正。関連93件、ruff・mypy、Node17件合格"},{"status":"not_run","summary":"修正HEADの独立検証と初回CI収集エラー比較が進行中。旧pose HTTPテストのみの修正可否は親判断待ち"}]}