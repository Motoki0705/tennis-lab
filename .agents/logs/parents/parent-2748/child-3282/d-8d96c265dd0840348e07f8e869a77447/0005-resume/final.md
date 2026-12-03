[PR #3310](https://github.com/Motoki0705/tennis-lab/pull/3310) の major 1〜3 を `a71ed2d8c93e5be5dc375ba71d5dd18ad2044537` で修正しました。再連結の疑いを個人・チーム・両チームのエンドに伝え、打者 root の欠測時はサーブの4項目を保留します。競合打者が同じサービスコートを支持する場合は確定できます。

固定 V6 の各69点・94試行を再生成しました。両 ID 条件で、再連結・root 欠測・サービスコートの競合によって確定から保留に変わった点・試行は、理由ごとに **0件** でした。候補 JSON は旧版とバイト単位で一致し、監査 JSON には保留理由の集計を追加しました。README の比較表と再現スクリプトの出力 SHA-256 も更新しました。

関連テスト92件、pre-commit、最終 HEAD での対象テスト15件が通過しました。最終 HEAD は `7cc618cfc7272d6cf4f47232375c22106bc9b7f8` です。この HEAD の規約テストと再現をローカルジョブに投入しました。結果確認後に同じ PR へ push し、本文の実行証拠を更新します。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261203T013559Z_bb3390a2ae0d_meiji-v6-review-prepush"]}}