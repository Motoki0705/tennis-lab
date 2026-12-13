main を取り込み、17ファイルの衝突を解消しました。ローカル HEAD は `74d32a8cf53b12645036e1e2e511b441d73dce26` です。対象テスト15件、Node 17件、ruff・mypy が合格し、担当範囲の旧参照は0件でした。

規約テスト、CPU 回帰、実データ統計、テスト増減・変異検査、プレビュー CLI の5 job を登録しました。このターンでは push していません。

**親の判断が必要です。** 公開 fixture で、#4630 の学習側が不明の空行を負例、保留注記付きの観測点を正例として扱うことを確認しました。学習側の修正は保留し、[担当 Issue に根拠と提案](https://github.com/Motoki0705/tennis-lab/issues/4570#issuecomment-7663176389)を記録しました。

PARENT_RESULT {"schema_version":2,"state":"waiting","wait":{"kind":"local","job_ids":["20261213T005810Z_94bdb4b94e7d_i4570-prepush-74d32a8cf","20261213T005811Z_82acc8b05ad8_i4570-regression-74d32a8cf","20261213T005811Z_e2859ed693b6_i4570-counts-74d32a8cf","20261213T005811Z_c5ce8b123a6e_i4570-contracts-74d32a8cf","20261213T005811Z_43526149293d_i4570-preview-cli-74d32a8cf"]},"pr":4651,"head":"5cea2497562a29c4a4e1f26c4ebc8c85e3a828e5","verification":[{"status":"passed","summary":"ローカル74d32a8cfで17ファイルの衝突を解消。変更Python 140ファイルのruff・mypy、Node 17件、担当入口の旧参照0件を確認"},{"status":"passed","summary":"統合後の対象15件合格。4cam端点・遮蔽・holdout・shard SHA・出力先拒否・公開・カメラ順を確認"},{"status":"not_run","summary":"全体CI比較は独立jobの結果確認とpush後に実施。学習側の不明・保留の扱いは親の担当範囲判断待ち"}]}