#3043 を実装し、ready PRを作成しました。[PR #3058](https://github.com/Motoki0705/tennis-lab/pull/3058)

- ブランチ `codex/parent-2891-issue-3043-primary`
- HEAD `8a727b941cc9d5e922026c4792853d6539518111`

待機を張っていない自動再開で `needs_parent` に達したとき、担当親に呼び鈴が1回だけ届くことを確認しました。担当交代後の配送は拒否され、配送不可・結果不明は同じ担当世代の次のCLI応答に表示されます。`status` とHerdrの担当表示から未対応結果を確認でき、`ack-worker-result` で対応済みにできます。

`wait-worker` の接続中も呼び鈴を1回送る設計にしました。待機側の終了で結果を取りこぼさないためです。

主要E2Eは上記HEADで7件通過しました。ワーカー・待機の回帰15件、配送・担当表示の回帰16件、関連規約148件、pre-commitも通過しました。PR CIは進行中です。実運用のp90は未計測で、マージ後の再計測手順をPRに記載しました。

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}