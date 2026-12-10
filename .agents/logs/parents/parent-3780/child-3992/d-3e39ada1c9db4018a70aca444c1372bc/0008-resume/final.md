記録専用PR [#4004](https://github.com/Motoki0705/tennis-lab/pull/4004) を更新し、最新の `main` を取り込みました。候補は作業worktreeの `.cache/issue-3992/staged-active/match_001` にあります。

- 旧世代2,484パスと実行時ロック69件を候補から外しました。配列2,277パスはハードリンクで再利用し、目録36,605項目の検証と標準APIでの69クリップの読み込みに合格しました。元の試合の置換・取り除き対象2,694パスもSHA-256が一致しました。
- 注釈69本の対象文言を326か所置き換え、レビューの入力ハッシュ38件を付け替えました。全69ポイントの確定終了原因、分析DBの40表・10,200行、統計3,412セル、Web API出力、学習準備の69アーカイブ・420配列が対照と一致しました。
- 適用dry-runで置換210件、追加2,484件、取り除き2,484件を照合しました。試験データで適用と復旧を往復しました。実データへの適用と保管ディスクへの反映は、親が確認後に行います。 [適用と復旧の手順](https://github.com/Motoki0705/tennis-lab/blob/5f06bbbb2bed87e074bae31fd844070da7f77036/knowledge/runs/run-i3992-annotation-wording/README.md#親による適用と復旧)

関連pytest 33件とpush前の規約テスト174件に合格し、knowledge検査はエラー・警告0件でした。pre-commitのruff・mypyは対象ファイルがなく、同梱スクリプトは別途検査しました。候補DBは起動待ちを延長した1回の再試行で比較まで完了しました。Vercelのプレビュー2件にはビルド回数上限による失敗表示が残っています。 [PRのチェック結果](https://github.com/Motoki0705/tennis-lab/pull/4004/checks)

PARENT_RESULT {"schema_version":2,"state":"done","wait":null,"pr":4004,"head":"5f06bbbb2bed87e074bae31fd844070da7f77036","verification":[{"status":"passed","summary":"候補の目録36,605項目と標準APIで69クリップを検証。旧世代2,484パスを除き、実行時ロック0件、元の試合の対象2,694パスのSHA-256一致を確認"},{"status":"passed","summary":"注釈69本とレビュー入力38件を照合し、全69ポイントの確定終了原因が一致"},{"status":"passed","summary":"対照とDB40表・10,200行、26表の行ID、統計3,412セル、Web API出力、学習準備69アーカイブ・420配列が一致"},{"status":"passed","summary":"実データの適用dry-runで5,178パスを照合し、試験データで置換・追加・取り除きの適用と復旧を確認"},{"status":"passed","summary":"関連pytest33件、push前規約テスト174件、knowledge930ノードの検査に合格。PR本文の実行証拠は完全HEADと一致"}]}