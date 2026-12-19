実装を `4b55f485b078a0ae6d7981e0ca417cc61366dd09` にコミットしました。

- 修正前に境界テスト5件が失敗し、修正後は関連150件が合格しました。ruff・mypy も合格しています。
- 画像端の16点は観測14点、遮蔽推定2点でした。観測14点の heatmap 最大値は0から0.9978以上に回復し、長系列の座標は前後一致しました。
- [16点の比較表と原本の根拠](https://github.com/Motoki0705/tennis-lab/issues/4771#issuecomment-7867837266)を子Issueに記録しました。#4493 との変更ファイルの重複は0件です。

全データ照合と規約テストの独立ジョブを開始しました。規約テスト初回は共有環境の SQLAlchemy 不足で停止したため、作業用に依存を補って再実行しています。結果は `outputs/ball_detection/4771/` に保存します。

再開後に両ジョブの結果を確認し、push・PR作成・mainとのCI比較を進めます。README更新は #4493 のマージ後に残しています。

PARENT_RESULT {"schema_version":2,"state":"waiting","wait":{"kind":"local","job_ids":["20261219T132453Z_fc319207ead7_i4771-compare-4b55f485b","20261219T132454Z_928e1359dd30_i4771-prepush-4b55f485b"]},"pr":null,"head":"4b55f485b078a0ae6d7981e0ca417cc61366dd09","verification":[{"status":"passed","summary":"修正前に境界5件の失敗を確認し、修正後は関連150件合格。pre-commitのruff・mypy合格"},{"status":"passed","summary":"原注釈1800件のSHA-256一致。16点の比較で観測14点のピーク回復と長系列座標の一致を確認。#4493との変更ファイル重複0件"},{"status":"failed","summary":"初回prepushは共有venvのSQLAlchemy不足で収集エラー。作業用依存を補い独立jobで再実行中"},{"status":"not_run","summary":"全2076クリップの教師・座標比較は独立jobで実行中。push、PR作成、全体CI比較は結果確認後"}]}