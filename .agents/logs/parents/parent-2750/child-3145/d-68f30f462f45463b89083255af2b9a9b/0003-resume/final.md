初回拡張 `expanded-3145-v1` を固定し、集計と不足理由を [knowledge記録](https://github.com/Motoki0705/tennis-lab/blob/509e1eb89b1f0da612acc22b3e82fef16540c752/knowledge/nodes/event_vlm/000002-run-i3145-tennis-domain-corpus-collection.md) にまとめました。

- 台帳119件のうち取得32件・独立原典28件。選定本文は独立出典26件・125章節・72,057 token。取得原文32件のSHA-256が一致し、保留・除外の混入と学習ファイルは各0件でした。
- 必須34セルの出典条件は23件充足、5件が版未確定、6件が不足です。探索10実行の上限消費率は入力72.06%、cache除外入力52.61%、出力56.19%。不足セルの追加探索で条件を満たす資料が得られなくなったため、収集を終了しました。
- corpus関連テスト49件、knowledge検証、両版の実データ再監査が通過しました。

ブランチ `codex/parent-2750-issue-3145-primary` のHEAD `509e1eb89b1f0da612acc22b3e82fef16540c752` でpush前の規約テストを起動しました。終了結果を受け取ったターンで確認し、同じ [PR #3234](https://github.com/Motoki0705/tennis-lab/pull/3234) にpushしてreadyにします。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261202T045455Z_4697d54e3d64_corpus-3145-expansion-prepush"]}}