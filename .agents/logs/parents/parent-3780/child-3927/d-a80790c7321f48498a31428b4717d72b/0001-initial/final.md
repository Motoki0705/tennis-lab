広域コーパスの評価入力とプロセッサテストの映像を、試合ディレクトリへ切り替えました。対象pytest 89件、pre-commit、push前規約テスト296件が合格しました。 [実装PR #3936](https://github.com/Motoki0705/tennis-lab/pull/3936)

独立採点のAIラベル6本を `match_001/evaluation/independent_ball_events/` に追加しました。採点イベントと有効フレームの一致を確認し、試合目録を再生成しました。既存の評価3ファイルと、追加6件を除いた `SHA256SUMS` の36,599行は追加前とバイト一致しました。試合全体の `match_manifest verify` は実行中です。結果受領後に記録PRへ追記します。 [記録PR #3938](https://github.com/Motoki0705/tennis-lab/pull/3938)

**親の判断が必要な点**

- 後処理学習では、比較した3本すべてで現行シーンの選手特徴が #2600 の固定配列と異なりました。既存重みの再現に使う入力と、現行シーンから作る学習入力の扱いを決める必要があります。
- #2750 が使う固定SFTは旧ID付きのリプレイ・短窓・教師を参照しています。旧IDを除外集合から外すと、固定SFTのval/test 444行がIDによる遮断から外れます。固定成果の変換と旧ID対応の削除は、#2750 との調整後に進める必要があります。 [実データの照合結果](https://github.com/Motoki0705/tennis-lab/issues/3927#issuecomment-7507226044)

PARENT_RESULT {"schema_version":2,"state":"waiting","wait":{"kind":"local","job_ids":["20261208T053602Z_282d6075d320_issue3927-scoring-labels"]},"pr":3936,"head":"d7727bc9377f25f11964dd5070b4de35c6db1340","verification":[{"status":"passed","summary":"対象pytest 89件、pre-commit、push前規約テスト296件が合格した。"},{"status":"passed","summary":"採点ラベル6本を追加して試合目録を再生成し、既存の評価3ファイルと照合行36,599件のバイト一致を確認した。"},{"status":"failed","summary":"比較した3本で現行シーンの選手特徴は固定済み学習配列と一致しなかった。旧IDを除くと固定SFT評価444行のIDによる遮断が失われる。"}]}