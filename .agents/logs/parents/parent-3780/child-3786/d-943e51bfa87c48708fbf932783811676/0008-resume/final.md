[PR #3989](https://github.com/Motoki0705/tennis-lab/pull/3989) を `906d7cd1b83a6313aeee9d83005fb5b1a23a8f96` に更新しました。pre-commit、push前の規約テスト278件、回帰テスト56件が通りました。

共有コートと独立ドリフトのCPU検証は440.321秒、終了値0でした。3クリップ×4カメラの全12組が使用可能で、正常6組、警告6組でした。

同じ3クリップを現行 `match_001` の元動画と人の作業から別の出力先に生成するジョブを共有training queueに登録しました。終了後にCodexの利用量、目録とチェックサム、形式差、イベント・終了原因・ボール2D・再構成の比較を記録します。

PARENT_RESULT {"schema_version":2,"state":"waiting","wait":{"kind":"queue","job_ids":["0-8203225403173771632_2026-12-09T00-03-16-826228367Z_55857_i3786-match001-end-to-end.job"]},"pr":3989,"head":"906d7cd1b83a6313aeee9d83005fb5b1a23a8f96","verification":[{"status":"passed","summary":"対象HEADでpre-commit、push前規約テスト278件、影響範囲の回帰56件に合格"},{"status":"passed","summary":"共有コートと独立ドリフトのCPU検証は終了値0、440.321秒。全12組が使用可能で正常6組・警告6組"},{"status":"passed","summary":"比較元の目録SHA-256を照合し、CPU検証記録を作成。knowledge検証でエラー・警告0件"},{"status":"not_run","summary":"元動画からの全工程、Codex注釈、目録・形式・品質の比較は共有queueの結果待ち"}]}