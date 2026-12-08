[PR #3932](https://github.com/Motoki0705/tennis-lab/pull/3932) をレビュー可能な状態で作成しました。`match_001` を常駐保管に変更し、明治3カメラと単眼サンプルの固定参照を整理しました。既存データの操作は読み取りと dry-run までです。 [容量・参照一覧](https://github.com/Motoki0705/tennis-lab/issues/3785#issuecomment-7507215523) · [移設・削除手順](https://github.com/Motoki0705/tennis-lab/issues/3785#issuecomment-7507218664)

作業側では旧動画・音声・切り出し映像282件が `match_001` と inode を共有しており、旧4カメラ配置から回収できる容量は最大1.22 GiBです。同期4件、区間とスコア各69件、終了原因の人手レビュー2回分の移行を照合しました。

**親判断が必要です。** 旧公開版を読む経路が残り、人物poseの固定採点bundleも試合内での移行を確認できなかったため、該当データを削除対象から外しました。保管側の `match_001` は497ファイルの部分コピーです。完全なミラーの作成方針と書き込み予算を決め、旧リンクの解除後に現物の配置検査と全件チェックサム検証を行う必要があります。

pre-commit は合格し、push 前検査は固定依存を一時補完して296件合格しました。影響範囲は171件合格、12件はVLMキャッシュ未設定でスキップです。出力パス検査は共有データを使う環境で29件失敗し、隔離環境では114件すべて合格しました。

PARENT_RESULT {"schema_version":2,"state":"needs_parent","wait":null,"pr":3932,"head":"bb300bdb8b62298d39741486de7d4a6b10cdb326","verification":[{"status":"passed","summary":"pre-commit合格。影響範囲171件、隔離環境の出力パス114件、push前規約296件に合格。移設・削除dry-runと移行後fixtureの保管scanを確認"},{"status":"failed","summary":"現物の新設定scanは旧リンクの残存で停止。共有DATA環境の出力パス検査は29件失敗し、隔離環境では全件合格"},{"status":"not_run","summary":"固定VLMプロセッサ12件、現物切替後の保管scanとmatch_manifest全件検証"}]}