第1回レビューの major 4件を修正し、[PR #3676](https://github.com/Motoki0705/tennis-lab/pull/3676) に push しました。HEAD は `d1a3f6aa4d72981ecef75e9a6d966b80891d070b`、ブランチは `codex/parent-3538-issue-3664-primary` です。

- V6 全2,220セルで、実装前から単一値が842件→1,588件、区間が431件→0件、算出不可が947件→632件になりました。厳格な根拠は全セルで一致し、ショット種類・打点エリアの単一値は96件→335件でした。
- サーブコースは、イン記録と代表着地が食い違った1本を保留し、68本を採用しました。まとめは台帳条件で26失点、注釈ベースの集計で推定勝敗を含む35失点を確認しました。
- Python 921件、frontend 単体157件、デモ Playwright 99件、prepush 291件が通過しました。lint、型検査、デモビルド、pre-commit も通過しました。招待制 Playwright 5件はレビュー前HEADでの実績です。

旧世代の指標は再生成が必要です。push 直後は PR の検証チェックが未登録で、ラベル付けは起動時に失敗しました。CI の確認は親のレビュー進行 CLI に引き継ぎます。[ラベル付けの実行記録](https://github.com/Motoki0705/tennis-lab/actions/runs/47606741068)・[再計測の詳細](https://github.com/Motoki0705/tennis-lab/blob/d1a3f6aa4d72981ecef75e9a6d966b80891d070b/outputs/issue-3664-validation/final.md)

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}