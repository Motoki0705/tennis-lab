{
  "schema_version": 1,
  "repair_id": "[private identifier]",
  "pr": 3461,
  "outcome": "repaired",
  "head_sha": "6454be8f9660c4455363dd66680c93e358ec33b4",
  "summary": "C23のテストで読み込んだ補助モジュールをテスト終了時に解放し、実行前のモジュールキャッシュを復元するよう修正しました。C20が同じpytestワーカーで別のsummarizeを誤って参照する問題を解消し、#3461にpushしました。変更はテストとテスト用ヘルパーの6ファイルです。",
  "verification": [
    "失敗時のCIマージコミット619963d8c5c98eaaaa2ae5382f70e615e58b740dで、C23のテストに続けてC20を実行し、同じImportErrorを6件再現しました。",
    "同じCIマージコミットに修正を適用し、C23とC20を同じプロセスで実行した32件が通過しました。CIでエラーになった6件と追加回帰1件を含みます。",
    "PostgreSQL結合テスト15件が通過しました。pre-commitのruff・mypyも通過しました。",
    "変更後の規約テスト一式と新HEADのGitHub CI結果は未確認です。"
  ],
  "parent_request": null
}