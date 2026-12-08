#2600 の固定準備との差を試合入力の版更新として受け入れる親判断を、実装PRと記録に反映しました。両ブランチに最新のmainを競合なく取り込みました。 [実装PR #3936](https://github.com/Motoki0705/tennis-lab/pull/3936)

最大の旧シーンで読込と抽出が約11秒だったため、保存済みの試合側配列を再利用して、全69本のSHA-256照合を開始しました。統合後のpush前規約テストも実行中です。結果を受け取り次第、照合結果を記録して両PRを更新します。

PARENT_RESULT {"schema_version":2,"state":"waiting","wait":{"kind":"local","job_ids":["20261208T065020Z_44aa0fd15710_issue3927-compare-all-scenes","20261208T064912Z_942972b7f697_issue3927-main-prepush"]},"pr":3936,"head":"0ce28bfd39196829ffa72fbdd6567587607c68ea","verification":[{"status":"passed","summary":"両ブランチにmain d6ec5ceb936aaf4355a1029e5ee3dbe8fec7e42cを競合なく取り込んだ"},{"status":"passed","summary":"最大の旧シーン約651 MBでCPU読込・抽出10.993秒を実測し、記録の再現スクリプト参照検査に合格"}]}