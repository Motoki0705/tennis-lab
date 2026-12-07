[#3767](https://github.com/Motoki0705/tennis-lab/pull/3767) を `codex/parent-3700-issue-3755-primary` の `1477bd9e35a8f2c0b7cb7c8c5f8f25a2ff22f1dd` に更新しました。公開時は対象親のナビゲーションと親一覧だけを再生成します。既存の公開済みログは同じURLで読めます。

実stateとmainのログ27,845ファイルの写しで計測しました。

| 条件 | 所要時間 | 結果 |
| --- | ---: | --- |
| 定常回収 | 0.676〜0.694秒 | 全92親を確認。初回の検査結果作成は40.637秒 |
| 残件ありの全親回収 | 120.030秒、120.050秒 | 処理途中で中断し、段階・親番号・未確認件数を記録。初回で #3700 の判断ログ421件を保存 |
| #3700 の対象限定回収 | 37.333秒 | 421件を保存し、判断ログ残件0件。前回案は247.839秒 |
| 通常の `parent handoff` | 49.637秒 | 引継ぎを適用し、判断ログ429件を保存。判断ログ残件0件 |

対象限定回収の内訳は、ワーカーログ回収8.027秒、判断ログの残件照合3.699秒、判断ログの公開25.344秒でした。ナビゲーション描画は公開工程のうち1.749秒です。定期回収は同じ経路を持つ直前のコミットで計測し、引継ぎは最終コミットで再計測しました。写しには既存のワーカーログのエラー4件と最終報告待ち2件が残りました。

回帰606件、規約194件、pre-commit、systemd unitの静的検証に合格しました。失敗注入では、親の照会で `git_failed` または `service_timeout` と判断ログの残件を確認しました。

マージと世代有効化の後、親が `spin ops install parent-publications`、`spin ops on parent-publications`、`spin ops run parent-publications` を実行します。journalと `tl parent --repo Motoki0705/tennis-lab --parent 3700 status` で所要時間と回収結果を確認し、判断ログの残件が消えてmainに新しいイベントがあることを照合してください。中断した場合は、理由・未確認件数・次回の進捗を確認します。本番での実行と公開確認はこの段階に残ります。

PARENT_RESULT {"schema_version":2,"state":"done","wait":null,"pr":3767,"head":"1477bd9e35a8f2c0b7cb7c8c5f8f25a2ff22f1dd","verification":[{"status":"passed","summary":"最終HEADで回帰606件（102.42秒）、規約194件（84.04秒）、pre-commit、systemd unitの静的検証に合格"},{"status":"passed","summary":"定期回収の経路が同一の83c31cce836752028f30fddde12efd8e07765162で、定常0.676〜0.694秒で92親を確認。残件ありの全親回収は約120秒で中断して理由と未確認件数を記録し、初回で#3700の判断ログ421件を保存。対象限定は37.333秒"},{"status":"passed","summary":"最終HEADの引継ぎCLIは49.637秒で判断ログ429件を写しのmainに保存。判断ログ残件0件"},{"status":"not_run","summary":"本番unitの有効化・実行とGitHub上の公開確認はマージと世代有効化の後に親が実施"}]}