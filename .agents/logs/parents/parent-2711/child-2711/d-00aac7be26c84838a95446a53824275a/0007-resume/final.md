CI失敗4件の修正を同じブランチにコミットしました。HEADは `02c7210240bce2673274dfbaaf5e3247511ceb4b` です。

CLI入口を `scripts/` 配下へ移し、実際のパス検証をinventoryに登録しました。DINOソースは `EXTERNAL_ASSET` ルートから解決し、実ビルドのfingerprintが変わらないことを確認しました。3言語のpreflightコマンドは同じ1行に揃えました。

失敗していた4件を含む9件、pre-commit、シェル構文検査が通過しました。実worktreeでも `outputs` を含む共有先を表示して終了コード1で停止しました。指定テスト一式と既存独立cloneでの再実行を起動済みです。結果を照合してからPR #2851へpushし、実行証拠を更新します。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261129T063702Z_6afaac7b8e6d_spin2711-ci-tests","20261129T063702Z_17b1b618e98d_spin2711-ci-dev","20261129T063702Z_b5bacea8d3d9_spin2711-ci-scene"]}}