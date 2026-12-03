#3202 を実装し、ready PRを作成しました。Herdrはセッション単位で全担当・未読・未対応結果を表示し、片方を解除・引継ぎしても残る担当を表示します。通知は親ごとに照合し、Codexの再開時は保留した掲示板通知を配送します。期限処理では強制解除した親を全件報告します。 [PR #3219](https://github.com/Motoki0705/tennis-lab/pull/3219)

- ブランチ `codex/parent-3101-issue-3202-primary`
- HEAD `f9b4298920e24e0971038207728674dcad432fcd`
- 受入・互換性テスト28件、期限処理の再検証80件、規約テスト120件とpre-commitが成功しました。
- TUIパッチは固定タグへの適用とRust構文を確認しました。TUIクレートのビルドと実機での再開確認が残っています。

PRのCIは実行中です。 [CI run](https://github.com/Motoki0705/tennis-lab/actions/runs/46771587232)

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}