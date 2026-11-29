{
  "schema_version": 1,
  "repair_id": "[private identifier]",
  "pr": 2803,
  "outcome": "needs_parent",
  "head_sha": "e4881f387675a3027d8e4dfdcd3f39f31e47ebc4",
  "summary": "先行PR #2794 が未マージです。#2803 が依存するコート・ボールの新しいモジュールは main にまだ入っていません。現時点で #2803 のベースを main に切り替えると、先行PRの差分も含まれます。",
  "verification": [
    "#2803 のローカルとGitHubのHEADが一致し、直前のコミットが #2794 のHEADであることを確認しました。",
    "最新の origin/main を取得し、#2794 のコミットが未統合で、依存先の court/camera_alignment.py と ball/triangulation.py が存在しないことを確認しました。",
    "#2794 は open で、現在のHEADの Python CI は成功しています。",
    "git diff --check は通過し、作業ツリーはクリーンです。このターンの変更・push・追加テストはありません。"
  ],
  "parent_request": "先行 #2794 のレビューと main へのマージを先行してください。統合後に同じセッションへ継続指示をいただければ、#2803 を最新 main に載せ替え、ベース・差分・検証証拠を更新します。"
}