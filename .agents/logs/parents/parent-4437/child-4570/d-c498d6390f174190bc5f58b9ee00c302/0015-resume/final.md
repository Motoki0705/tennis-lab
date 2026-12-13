[PR #4651](https://github.com/Motoki0705/tennis-lab/pull/4651) に main 取込み後の `51ab99807` を push しました。リモートとローカルの HEAD は一致しています。

- CPU 回帰1,760件合格、5件 skip
- 規約374件合格（267.17秒）、ruff・mypy 合格
- 出力配置・パス397件、Node 17件、プレビュー CLI 合格
- 3出自の digest・実データ統計が #4445 と一致

[PR CI](https://github.com/Motoki0705/tennis-lab/actions/runs/49067864646) と [main CI](https://github.com/Motoki0705/tennis-lab/actions/runs/49067867013) を起動しました。比較 job `20261213T044332Z_0be523a64d28_i4570-ci-4651-51ab99807` は登録済みです。指定どおり次ターンで待機を報告します。

[学習側の不明・保留の扱い](https://github.com/Motoki0705/tennis-lab/issues/4570#issuecomment-7663176389)について、担当範囲の判断をお願いします。

PARENT_RESULT {"schema_version":2,"state":"needs_parent","wait":null,"pr":4651,"head":"51ab998073c351e459ce83bba09c4c6b1a9ffc84","verification":[{"status":"passed","summary":"対象HEADでCPU回帰1760件合格・5件skip、規約374件合格、ruff・mypy合格"},{"status":"passed","summary":"出力配置・パス397件、Node 17件、プレビューCLI合格。担当入口の旧参照0件"},{"status":"passed","summary":"Web・TrackNet・Meijiのdigestとclip・frame・点種別件数が#4445と一致"},{"status":"not_run","summary":"全体CI差分は登録済みjob 20261213T044332Z_0be523a64d28_i4570-ci-4651-51ab99807で照合中。push後のため次ターンで待機報告"}]}