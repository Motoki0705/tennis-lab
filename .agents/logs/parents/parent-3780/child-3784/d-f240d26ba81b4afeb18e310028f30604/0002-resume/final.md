#3784 の試合内ストアと、試合ディレクトリを入力にする analytics・Web の標準経路を実装中です。変更は未コミットで、PRは未作成です。

- 移行元35,791ファイルのSHA-256に不一致はありませんでした。採用中の69クリップすべてについて依存鎖を構成できることを事前検証し、自動連結276行の判断スコアが公開時のハッシュと一致することを確認しました。
- 分岐元 `2b0e7d45d29b208bf6b7c64520c83477de53348d` 上の作業ツリーで、マニフェスト4件とWeb検証・サイト書き出し25件が通過しました。配置テストの失敗5件と収集エラー1件は修正し、回帰検証を投入しました。
- 固定基準は集計 `v18`、分岐元は `v19` でした。固定基準との比較に加え、配置変更の影響を判定するため、分岐元を固定して旧配置から `v19` の対照DBを構築しています。

移行と回帰検証の結果を受け取り次第、69クリップの実データ読み込み、配列照合、マニフェストの生成・検証、新配置からのDB再構築を進めます。評価系に残る旧版参照の整理と、コミット前・push前の検証も残っています。

PARENT_RESULT {"schema_version":2,"state":"waiting","wait":{"kind":"local","job_ids":["20261207T212646Z_cc55ed09ab34_scene-store-migrate-match","20261207T213059Z_7bb4783e99b0_scene-store-layout-regressions","20261207T214434Z_226771bdcaad_scene-store-web-control","20261207T215401Z_47b7adc2642c_scene-store-shared-layout-tests"]},"pr":null,"head":null,"verification":[{"status":"passed","summary":"移行元35,791ファイルのSHA-256照合で不一致0件"},{"status":"passed","summary":"69クリップの依存鎖を事前検証し、自動連結276行の判断スコアのSHA-256が公開時と一致"},{"status":"passed","summary":"マニフェスト4件とWeb検証・サイト書き出し25件に合格。変更対象94ファイルのmypyと変更Pythonファイルのruffに合格"},{"status":"not_run","summary":"移行後の実データ受入検証、Web用DBの基準照合、pre-commit、push前の規約テスト"}]}