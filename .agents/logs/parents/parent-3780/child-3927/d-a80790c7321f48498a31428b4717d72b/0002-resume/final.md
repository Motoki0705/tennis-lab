独立採点ラベル6本の移設が完了しました。`match_manifest generate` と `verify` は69クリップ・36,605件で同じ結果を返し、既存の評価3ファイルと人・AIの注釈142件がバイト一致しました。元ラベルと変換後のSHA-256、検証結果を追記しました。 [記録PR #3938](https://github.com/Motoki0705/tennis-lab/pull/3938)

広域コーパスの評価入力とテスト映像は試合ディレクトリへ切り替え済みです。対象pytest 89件、pre-commit、push前規約テスト296件が合格しました。 [実装PR #3936](https://github.com/Motoki0705/tennis-lab/pull/3936)

**親の判断が必要な点**

- 比較した3本すべてで、現行シーンの選手特徴と #2600 の固定学習配列に差がありました。既存重みの再現用に固定配列を移すか、現行シーンを新しい前処理条件として扱うかを決める必要があります。
- #2750 の固定SFTは旧ID付きのリプレイ・短窓・教師を参照しています。旧IDを除外集合から外すと、val/testの444行がIDによる遮断から外れます。変換と旧ID対応の削除には #2750 との調整が必要です。 [実データの照合結果](https://github.com/Motoki0705/tennis-lab/issues/3927#issuecomment-7507226044)

PARENT_RESULT {"schema_version":2,"state":"needs_parent","wait":null,"pr":3936,"head":"d7727bc9377f25f11964dd5070b4de35c6db1340","verification":[{"status":"passed","summary":"対象pytest 89件、pre-commit、push前規約テスト296件が合格した。"},{"status":"passed","summary":"ラベル6本を移設し、試合目録の生成・検証が69クリップ・36,605件で一致した。既存の評価3ファイルと注釈142件はバイト一致した。記録PR #3938 のHEADは256b3a72c7d8be708e7ca9419f6da5227d27e4cc。"},{"status":"failed","summary":"比較した3本で現行シーンと固定学習配列の選手特徴に差があった。旧IDを除外集合から外すと固定SFT評価444行がIDによる遮断から外れる。"}]}