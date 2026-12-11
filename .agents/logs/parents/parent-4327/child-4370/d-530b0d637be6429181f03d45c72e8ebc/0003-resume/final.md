4問投入の固定 M2 pilot（LSF 4300）では、生成時間が2,174.50秒から1,540.65秒へ **29.15%短縮**しました。対応付き bootstrap では pass@64 が12/112問から8/112問に下がり、差は **−3.57ポイント（95%区間 −6.96〜−0.86）**でした。差の4問はすべて DB QA です。結果を knowledge に記録し、混合 SFT の4問投入を保留して、同じ固定 pilot の2問投入を **LSF 4302** で計測中です。

混合 SFT の初回4301は、合成モデルの digest をディレクトリ単体の pin として渡したため停止しました。3モデルとも元の合成 digest と一致し、同じ実ファイルから再投入用の pin を確認済みです。終了済みジョブの GPU 枠消費は **1時間50分55秒**です。

旧 CLI を参照していた再現スクリプトを修正し、再現パスのテスト14件に合格しました。2問投入の前後比較と規約テストを独立ジョブに引き渡しました。[子Issueの進捗記録](https://github.com/Motoki0705/tennis-lab/issues/4370#issuecomment-7621942927)

PARENT_RESULT {"schema_version":2,"state":"waiting","wait":{"kind":"local","job_ids":["20261211T132636Z_ebc81baf4dbc_rl-readiness-4370-batch2","20261211T132531Z_191d95124d85_rl-readiness-4370-verify-repro-path"]},"pr":null,"head":"c180c275f54e9f001a14de942f4650c8e316e7fb","verification":[{"status":"passed","summary":"LSF 4300で統合CLIの固定pilot全7,168件とDrive成果物を確認"},{"status":"passed","summary":"混合SFT 3モデルの合成digestを元記録と照合し、ディレクトリ単体のpinを算出"},{"status":"passed","summary":"周辺pytest 133件と、修正後の再現パステスト14件に合格"}]}