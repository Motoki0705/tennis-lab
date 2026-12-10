動画から統計までの接続を `3f7d232e16befce1ba258e49fe2a0649ff908fd3` にコミットしました。`match_pipeline` に `--statistics-output` を指定すると、再構成から統計まで同じ入口で進みます。人手入力の不足で終了値3になり、再開方法を記録するテストと pre-commit が合格しました。

実データの2クリップは旧版と映像・ポイント鍵が一致しましたが、人の確認が参照した接触IDやサーブ試行の根拠が異なりました。実データではレビュー待ちと明示したAI統計を検証し、レビュー後の再開は合成映像で確認します。

実データ3クリップ、`match_001` の全表・全セル比較、移行 `0018` を含む回帰・規約テストを独立ジョブで起動しました。結果確認後に #3989 のブランチを基底にした実装PRと、再現記録を作成します。

PARENT_RESULT {"schema_version":2,"state":"waiting","wait":{"kind":"local","job_ids":["20261209T165802Z_02b542febdb1_issue-4033-generated-match","20261209T165802Z_aa57441ef3e8_issue-4033-stacked-match001-parity","20261209T165802Z_f3b3a15fd2dd_issue-4033-stacked-verification"]},"pr":null,"head":"3f7d232e16befce1ba258e49fe2a0649ff908fd3","verification":[{"status":"passed","summary":"動画入口で人手入力不足をGPU予約前に検出して待機するテストと、対象コミットのpre-commitが合格"},{"status":"passed","summary":"生成済み3クリップの目録SHAが指定値と一致。旧版の人レビュー2件はポイント鍵と映像が一致するが、レビュー対象の証拠と注釈ダイジェストが異なることを確認"},{"status":"not_run","summary":"統合HEADの実データ3クリップ、match_001の全表・全セル比較、合成の再開、移行0018と規約テストは独立ジョブで実行中"}]}