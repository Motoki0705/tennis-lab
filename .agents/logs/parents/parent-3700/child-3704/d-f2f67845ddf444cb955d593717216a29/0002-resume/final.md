[#3704 の ready PR #3708](https://github.com/Motoki0705/tennis-lab/pull/3708) を作成しました。ブランチは `codex/parent-3700-issue-3704-primary`、HEAD は `cc0fc56505427e9a950bb56ed3a995f0ea140fa6` です。

手動親と自律親の標準手順を `delegate` → `receive-worker` に統一しました。起動を確認して最終報告を読むまでの親の操作は、従来のCLI 3回とファイル読取1回から、CLI 2回になりました。受領応答には報告本文、PR・完全HEAD、検証結果、次の操作が入り、受領済みの記録も自動で付きます。共有memoryの旧手順は専用CLIで差分を生成し、切替と同じPRに含めました。

回帰109件、push前の規約テスト418件、pre-commitが通過しました。実stateの写しで親台帳90件と保存済み進行303件を検査し、`runtime.verify` に合格しました。実機のsystemdを使った隔離試験でも、ワーカー終了前に起動応答が返り、その後に結果を受領できました。[全件CPU CIは実行中です。](https://github.com/Motoki0705/tennis-lab/actions/runs/47779446046)

実Issueと実際のCodexワーカーによる委任1回の確認は、PRのマージと新世代の有効化後に残ります。

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}