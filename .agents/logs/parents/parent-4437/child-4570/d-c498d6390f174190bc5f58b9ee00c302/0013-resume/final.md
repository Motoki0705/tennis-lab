規約テストで失敗した Hydra ログのパス検証を修正し、最新の main を取り込んでローカル `9510b336a` にコミットしました。

- 修正後の設定テスト6件、ruff・mypy、Node 17件が合格。
- 修正前の CPU 回帰は1,760件合格、5件 skip。実データの3 digest と全件数は #4445 と一致。
- 修正版の再検証5 job を登録しました。push はしていません。

[学習側の不明・保留の扱い](https://github.com/Motoki0705/tennis-lab/issues/4570#issuecomment-7663176389)は引き続き親の判断待ちです。

PARENT_RESULT {"schema_version":2,"state":"waiting","wait":{"kind":"local","job_ids":["20261213T040015Z_719b2c345066_i4570-prepush-9510b336a","20261213T040015Z_a0eb7ddcb82a_i4570-regression-9510b336a","20261213T040016Z_ced2854b16be_i4570-preview-cli-9510b336a","20261213T040016Z_d8a03dce51a3_i4570-counts-9510b336a","20261213T040016Z_2e0131f7dfe3_i4570-contracts-9510b336a"]},"pr":4651,"head":"5cea2497562a29c4a4e1f26c4ebc8c85e3a828e5","verification":[{"status":"passed","summary":"ローカル9510b336ab1f3aea70e9a6f072452c21eda2775eで設定6件、ruff・mypy、Node 17件合格"},{"status":"passed","summary":"修正前74d32a8cfでCPU回帰1760件合格・5件skip、出力配置110件合格、実データ3出自のdigestと件数が一致"},{"status":"failed","summary":"74d32a8cfの規約テストは373件合格・設定監査1件失敗。原因を修正し新HEADで再検証中"},{"status":"not_run","summary":"全体CI比較は規約テスト成功とpush後に実施"}]}