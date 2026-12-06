#3679 を実装し、`Closes #3679` 付きの ready PR を作成しました。 [PR #3681](https://github.com/Motoki0705/tennis-lab/pull/3681)

ブランチは `codex/parent-3538-issue-3679-primary`、HEAD は `511d77ed1ef7a8b4c0994960a1e3f9b5a588e6ee` です。

| 同じ実 V6 DB のコピーで計測 | 変更前 | 変更後 |
|---|---:|---:|
| 試合一覧 API・ウォーム時 | 1,946 ms | 8.84 ms |
| 完全な試合詳細 API・ウォーム時 | 2,120 ms | 42.45 ms |
| ポジショニング画面の遷移・中央値 | 10.73秒 | 0.717秒 |

完全な試合詳細は同じ JSON を返し、gzip 転送量は2.81 MBから205 kBに減りました。コールド起動直後の一覧は2.27秒、位置画面は3回中1回が1.02秒でした。全 API・全画面の計測を PR 本文と [final.md](https://github.com/Motoki0705/tennis-lab/blob/511d77ed1ef7a8b4c0994960a1e3f9b5a588e6ee/outputs/issue-3679-validation/final.md) に記録しました。

Python 138件、frontend 単体174件、Playwright 118件、prepush 289件が通過しました。Playwright の6件は端末条件によるスキップです。認可・セッション失効・同意撤回・`409 metrics_stale`、lint・型検査、API・デモ両ビルド、pre-commit も確認しました。GitHub Actions は進行中です。 [CI](https://github.com/Motoki0705/tennis-lab/actions/runs/47624681217) · [Tennis Web](https://github.com/Motoki0705/tennis-lab/actions/runs/47624681190)

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}