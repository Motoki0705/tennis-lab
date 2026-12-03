[PR #3266](https://github.com/Motoki0705/tennis-lab/pull/3266) に親の採否を反映し、本文の `Closes #3261` と実行証拠を更新しました。ブランチは `codex/parent-2750-issue-3261-primary`、検証済みHEADは `89d86b95d7d5725cfa737d3b07a10d7eb0f7690c` です。

広い自然本文は40万tokenまで量について親の確認なしに拡張でき、超える場合は歩留まり・監査費・層別の充足を実測して親が判断します。合成の20%固定を廃止し、#3151の固定対象を明記しました。Wikipedia日英の公式ダンプは次の収集子Issueで #3143 の取得器を使って経路を判定し、供給量を測ります。今回は未取得・未計数です。

pre-commitのRuff・mypy、関連pytest **83件**（4.91秒）、push前規約テスト **222件**（237.89秒）、OA標本14件のオフライン再計数が通過しました。新HEADのCIは起動済みです。[CI実行](https://github.com/Motoki0705/tennis-lab/actions/runs/46899687905)

採否反映ターンの実測は入力2,796,839 token（cache除外31,783）、出力11,647 tokenでした。公開ターンの最終確認時点は入力726,865 token（cache除外5,969）、出力1,038 tokenです。

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}