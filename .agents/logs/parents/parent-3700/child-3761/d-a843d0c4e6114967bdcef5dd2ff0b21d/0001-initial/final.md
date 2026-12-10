#3761 を実装し、レビュー可能な状態でPRを作成しました。[PR #3768](https://github.com/Motoki0705/tennis-lab/pull/3768)

- **B1** 修正予約が `starting` に残っても、ランナーの終了と修正依頼の一致を確認できれば、`worker-diagnostics` が再開IDを返します。
- **B2** dispatcherが起動前に予約を取り消した場合、直前に実行されたターンのIDで同じセッションを再開できます。
- **2本目のPR** 同じリポジトリ・予約ブランチの開いているPRを1本まで認めます。修正直送、マージ、その後の再開までE2Eで確認しました。PRが競合すると、対象PRとclosing参照の修正方法を案内します。

最終HEADで回帰・受入テスト91件、push前の規約テスト195件、pre-commitに合格しました。実環境の写しでは #3739 の修正ターン3件を照合し、最後の予約を `starting` にしても同じ再開IDが返ることを確認しました。本番レビュアー・ワーカーを使った通し実行は未実施です。

PARENT_RESULT {"schema_version":2,"state":"done","wait":null,"pr":3768,"head":"ad468c30b123a90425ebf2c3c093ca78fa9a1dd8","verification":[{"status":"passed","summary":"最終HEADで回帰・受入91件、push前の規約テスト195件、pre-commitのruffとmypyに合格"},{"status":"passed","summary":"実環境stateの写しでPR #3739の修正ターン3件と同じセッションを照合し、最後の予約がstartingでも再開IDを確認"},{"status":"passed","summary":"#3743・#3755との仮マージに競合なし。#3743と合わせた状態で直送拒否時のPR照会コマンドを確認"},{"status":"not_run","summary":"本番レビュアー・ワーカーを起動する通し実行"}]}