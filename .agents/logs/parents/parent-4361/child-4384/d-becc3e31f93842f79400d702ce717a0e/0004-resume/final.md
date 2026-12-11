[PR #4397](https://github.com/Motoki0705/tennis-lab/pull/4397) を更新しました。75本の論文IDを短縮し、接頭辞を除く最長は29文字で、衝突はありません。既存カード2本への追記を含む81件の登録来歴を `legacy_migration` に修正し、PR本文の86項目の対応表も更新しました。

新しいHEADで採録103行と読書状態「未確認」81本を再照合しました。`kg_validate.py` と `kg_repro_paths.py` は指摘0件、規約テストは64件合格です。

記録専用PRの自動判定は、GitHub APIの比較元SHAと試験マージの第1親が一致せず停止しています。試験マージの実差分は読書カード81ファイルと確認しました。Vercelの2チェックは配信レート制限で失敗しています。

PARENT_RESULT {"schema_version":2,"state":"done","wait":null,"pr":4397,"head":"ba577885d0ffbafe7b0fecf9a767945c32065828","verification":[{"status":"passed","summary":"75本のIDを短縮し、最長29文字で衝突なし。移行来歴81件、入力86項目、採録103行、読書状態 unverified 81本を照合。PR本文の対応表と検証証拠を更新。"},{"status":"passed","summary":"対象HEADで kg_validate.py --check-summary --base-ref origin/main と kg_repro_paths.py が終了値0。規約テスト64件合格。"},{"status":"failed","summary":"記録専用PRの自動判定はGitHub APIの比較元SHAと試験マージの第1親の不一致で停止。試験マージの実差分は読書カード81ファイルと確認。"}]}