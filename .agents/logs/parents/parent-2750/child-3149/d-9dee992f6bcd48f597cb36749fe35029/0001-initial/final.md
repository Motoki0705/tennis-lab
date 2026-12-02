#3149 の計測CLIと監査実装を `codex/parent-2750-issue-3149-primary` の `1e2fc1878dedcb3fc881e27cc8d93fe9b3b01ca3` にコミットしました。対象の5 manifest は指定ハッシュと一致しました。計測結果、一次資料との照合、改善提案6件を記録しました。 [knowledge 草稿](https://github.com/Motoki0705/tennis-lab/blob/1e2fc1878dedcb3fc881e27cc8d93fe9b3b01ca3/knowledge/nodes/event_vlm/000004-run-i3149-domain-corpus-review.md)

- **全体計測**。Qwen本文1,000 token当たりの知識密度は N が **1.792**（35 ID／19,536 token）、M が **1.665**（40 ID／24,025 token）。採用本文の出典リンクが必要原資料数に達したセルは両版とも **19／34** でした。収集時の充足は21／34でした。
- **固定標本12件の二重監査**。必須ゲートは59／60、8軸の評点は77／96で一致しました。一次資料で裁定した正確性は **2／12**。重大欠陥は、硬式の頭上スマッシュと自己トスによるサーブを区別できない抜粋と、ソフトの正面ボレーで右利きの前提が欠けた抜粋の2件です。
- **保持率の分母**。試行で確認した条件37出現のうち10が台帳にあり、例外10出現は該当項目がありませんでした。全標本92ケース・出典箇所の組のうち75組が未確認です。判定役2セッションの実績は入力1,133,652、cache除外入力188,244、出力51,719 token。統合担当の使用量はターン終端レシート待ちです。
- **標本 SHA-256**。固定48件は `cfd49b70a578360041d6cfaaf6d10a81cd43e98d8a6fdb7b4d52c6b6c9020da1`。追加24件を含む標本は `b1f9f1db332cc4d517459324224fe6ab0118fc2f5abf21e47336711c69b8ee81`。

関連pytestは84件通過（追加9件、7.30秒）。pre-commit と knowledge 検証も通過しました。旧HEADの規約テストは実行中の差分更新を検出して終了したため、コミット済みの現HEADで再実行中です。残り60件の二重監査も起動済みです。規約テスト通過後に draft PR を作成し、残りの裁定と除外・保留の誤判定を集計します。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261202T094441Z_372bce5c4de6_tennis-corpus-review-round1-remaining","20261202T095041Z_29139e2a144d_corpus-review-round1-head-prepush"]}}