[PR #4169](https://github.com/Motoki0705/tennis-lab/pull/4169) を ready で作成しました。検証済み HEAD は `7426801f0347fd9e8bc47fb5961612eca13d893b` です。

同じ A1 val サンプルで、M2 の4モデルと M4・M5 のリプレイを6列に表示しました。既定条件と切替後の計9応答で、サンプルIDと入力映像のSHA-256が一致しました。全6モデルの来歴は最大2クリックで開けます。

- [6モデルの比較画面]([local path])
- [思考なしに切り替えた Run A と保存条件のリプレイ]([local path])
- [A1 SFT の来歴]([local path])と[要求・応答ログ]([local path])

関連テスト181件、pre-commit、push前の規約テスト278件が通過しました。Open WebUI の新規venvへの導入はキャッシュありで3コマンド、約29秒でした。初回の起動タイムアウトはUIをCPUで先に初期化して解消しました。画面検証は WSL2 の Chromium で実施し、Windows側ブラウザからの接続は未計測です。

PARENT_RESULT {"schema_version":2,"state":"done","wait":null,"pr":4169,"head":"7426801f0347fd9e8bc47fb5961612eca13d893b","verification":[{"status":"passed","summary":"実機でM2の4モデルとM4・M5を6列表示。9応答のサンプルIDと入力映像SHA-256が一致"},{"status":"passed","summary":"全6モデルの来歴が最大2クリック。思考と非評価条件の表示、DB QA未対応の明示を確認"},{"status":"passed","summary":"関連181件、pre-commit、push前の規約テスト278件が通過。E:の証拠31ファイルをSHA-256で照合"}]}