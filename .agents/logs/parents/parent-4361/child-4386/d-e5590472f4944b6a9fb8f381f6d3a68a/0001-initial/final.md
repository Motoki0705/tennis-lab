#4386 を実装し、一覧と詳細のスクリーンショットを添えた [PR #4425](https://github.com/Motoki0705/tennis-lab/pull/4425) をレビュー可能な状態で作成しました。

Papers は読了した論文を読書日の新しい順に表示し、読書状態・採録タスク・メモの書き手で絞り込めます。詳細ではメモを記録時刻順に並べて3種類の書き手を区別し、関係から別の論文やノードを開けます。

固定質問15件すべてで、画面と CLI の上位5件が順番まで一致しました。lint、単体テスト245件、build、ブラウザテスト37件、push 前の規約テスト176件が合格しました。

現行の保存検証は `edited_by_ai: false` のユーザーメモを拒否します。この形式のメモを閲覧できることと、同じデータを検索した際に CLI のエラーが表示されることを固定例で確認しました。

PARENT_RESULT {"schema_version":2,"state":"done","wait":null,"pr":4425,"head":"e62495fb67f9bfbb625c5c22bfcf015b38ebfe67","verification":[{"status":"passed","summary":"npm run lint、npm run test 245件、npm run build、npm run test:e2e 37件に合格。固定質問15件の上位5件がCLIと一致"},{"status":"passed","summary":"コミット時のpre-commitは正常終了。push前の規約テスト176件に合格"},{"status":"passed","summary":"npm startでCLIと同じ順位を確認。.venvがない環境では検索欄に実行エラーを表示"}]}