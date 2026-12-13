[PR #4651](https://github.com/Motoki0705/tennis-lab/pull/4651) に修正版 `59817bf95` を push しました。

- 教師判定18通りに合格し、3種類の変異を検出しました。
- 実データ全1,250,861行で不明・保留ともに0件です。3出自の digest と統計も一致しました。
- CPU 回帰1,760件合格、5件 skip。規約374件、出力配置・パス397件、ruff・mypy、プレビュー CLI も合格しました。

[PR CI](https://github.com/Motoki0705/tennis-lab/actions/runs/49070126481) と [main CI](https://github.com/Motoki0705/tennis-lab/actions/runs/49070128929) を起動済みです。比較 job は `20261213T050908Z_c815be0a102e_i4570-ci-4651-59817bf95` です。

指定どおり、push 後の報告で区切ります。次ターンの待機報告に向けて続行をお願いします。

PARENT_RESULT {"schema_version":2,"state":"needs_parent","wait":null,"pr":4651,"head":"59817bf95813d272be9aafea512ba069cd1f3d73","verification":[{"status":"passed","summary":"教師判定18通りと変異3種類を検証。実データ全1250861行で不明・保留・追加除外とも0件"},{"status":"passed","summary":"CPU回帰1760件合格・5件skip、規約374件合格、出力配置・パス397件合格、ruff・mypy・Node 17件・プレビューCLI合格"},{"status":"passed","summary":"Web・TrackNet・Meijiのdigestおよび統計が#4445と一致。担当入口の旧参照0件"},{"status":"not_run","summary":"全体CI差分は登録済みjob 20261213T050908Z_c815be0a102e_i4570-ci-4651-59817bf95で照合中。push後のため次ターンで待機報告"}]}