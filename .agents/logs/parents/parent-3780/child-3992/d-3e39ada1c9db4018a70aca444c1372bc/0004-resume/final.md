記録専用PR [#4004](https://github.com/Motoki0705/tennis-lab/pull/4004) をreadyで作成しました。候補は作業worktreeの `.cache/issue-3992/staged/match_001` にあります。

- 注釈69本の326か所を置き換え、対象欄の旧版表記は0件でした。レビューは入力ハッシュ38件だけを付け替え、全69ポイントの確定終了原因が一致しました。
- 変換前後の目録、配列・映像のSHA-256、候補69クリップの標準読み込みを確認しました。
- 来歴を対応付けた比較で、DB全40表の行数、26表の行ID、統計3,412セル、Web APIの検証出力が一致しました。学習準備も69アーカイブ・420配列が一致しました。
- 適用dry-runは2,694パスに合格しました。適用・復旧コマンドは試験データで検証済みです。[親による適用と復旧の手順](https://github.com/Motoki0705/tennis-lab/blob/de56e18eecb0ff515befaa42d908bc11ec2dfa80/knowledge/runs/run-i3992-annotation-wording/README.md#親による適用と復旧)

既存単体テスト31件とknowledge検証は合格しました。コミット時のpre-commitは記録専用差分のため両フックをスキップし、記録用スクリプトは別途構文検査を通しました。Vercelのプレビュー2件はビルド上限で失敗しています。

PARENT_RESULT {"schema_version":2,"state":"done","wait":null,"pr":4004,"head":"de56e18eecb0ff515befaa42d908bc11ec2dfa80","verification":[{"status":"passed","summary":"注釈69本の326か所の置換と残存0件、レビュー38ハッシュ、確定終了原因69ポイント、両目録と配列・映像のSHA-256を照合"},{"status":"passed","summary":"PRのHEADで40表・10200行、行ID26表、統計3412セルとWeb APIの検証出力を再照合"},{"status":"passed","summary":"学習準備69アーカイブ・420配列が一致。実データ2694パスの適用dry-runと試験データでの適用・復旧に合格"},{"status":"passed","summary":"既存単体テスト31件、記録用スクリプトの構文検査、knowledge検証に合格。コミット時のpre-commitは記録専用差分のため両フックをスキップ"}]}