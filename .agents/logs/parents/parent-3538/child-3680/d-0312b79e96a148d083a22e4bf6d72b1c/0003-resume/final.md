PR #3683 の正式レビュー4件を修正し、`codex/parent-3538-issue-3680-primary` にコミットしました。検証対象の HEAD は `868c611dc2a47ea882d7ca85b03ee587a58e88b7` です。

サーバー本人確認の矛盾を API と選手別集計に引き継ぎ、別選手と判明した試行は結果の欠測判定より先に除外します。位置集計は残り枠から成立する得失点区分だけを保留します。サービスゲーム獲得率とブレークポイントをしのいだ割合を選手比較に追加し、コート図は打球ごとの向きを使い、向きが不明な打球は画面に明示します。

対象の Python 回帰、PostgreSQL/API 3件、フロントエンド単体176件、lint・型検査、pre-commit が通過しました。V6 再計測、全対象テスト、両構成のビルド、Playwright、prepush を投入済みです。結果を確認した継続ターンで同じ ready PR へ push します。[final.md](https://github.com/Motoki0705/tennis-lab/blob/868c611dc2a47ea882d7ca85b03ee587a58e88b7/outputs/final.md)

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261206T083427Z_56fbfd974e49_v6-frontend-review-3680","20261206T083427Z_cfa53c8a33c3_python-review-3680","20261206T083427Z_939729fdef6c_prepush-review-3680"]}}