#3679 を実装し、`codex/parent-3538-issue-3679-primary` の `511d77ed1ef7a8b4c0994960a1e3f9b5a588e6ee` にコミットしました。

同じ実 V6 DB のコピーで計測した中央値は以下のとおりです。

| 対象 | 変更前 | 変更後 |
|---|---:|---:|
| 試合一覧 API（ウォーム時） | 1,946 ms | 8.84 ms |
| 完全な試合詳細 API（ウォーム時） | 2,120 ms | 42.45 ms |
| ポジショニング画面の遷移 | 10.73秒 | 0.72秒 |

完全な試合詳細は前後で同じ JSON を返し、gzip 転送量は2.81 MBから205 KBになりました。コールド起動後の一覧初回は2.27秒です。全エンドポイントと全タブの計測は [final.md](https://github.com/Motoki0705/tennis-lab/blob/511d77ed1ef7a8b4c0994960a1e3f9b5a588e6ee/outputs/issue-3679-validation/final.md) に記録しました。

Python 138件、frontend 単体174件、実 V6 の招待制 Playwright 11件、lint、型検査、API・デモ両ビルド、pre-commit が通過しました。デモ Playwright と prepush の結果を受け取り、成功を確認してから `Closes #3679` 付きの ready PR を作成します。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261206T073922Z_664022a1191a_3679-browser-demo-fixed","20261206T073957Z_07c7f32a7dea_prepush"]}}