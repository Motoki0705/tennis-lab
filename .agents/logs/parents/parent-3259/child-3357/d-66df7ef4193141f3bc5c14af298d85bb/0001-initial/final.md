#3357 の実装を `codex/parent-3259-issue-3357-primary` にコミットしました。HEAD は `a276798f48ef8f0e683ef4ab90835d22ed9a4ce8` です。

- `add --estimate-seconds` と `set-estimate` を追加し、初回値・更新履歴・開始時点の値・終端時刻を記録します。
- `list --schedule` と `status --schedule` は、既存 FIFO に沿って開始・終了予定を表示します。算出できない時刻には `unknown` と理由を出します。
- 委任する本番学習と全件計測は、混雑時も見積もり付きで登録し、`.job` ID を待機宣言する手順に更新しました。

隔離キューと CPU で関連テスト39件が通過し、pre-commit も通過しました。規約テストは所要が見込みを超えたため、前景実行を中断してローカルジョブに切り替えました。成功結果を受け取ったら push し、ready PR を作成します。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261203T044949Z_6bf0208b7c9b_issue-3357-prepush"]}}