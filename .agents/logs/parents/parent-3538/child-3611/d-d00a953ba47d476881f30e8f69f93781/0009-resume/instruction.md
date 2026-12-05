# 続き: ローカル検証の完了（PR #3631）

投入した3件のローカルジョブ（`positioning-main-v6`・`positioning-main-regression`・`positioning-main-prepush`）は終わっています。親CLIの自動再開が一時的なエラーで断られたため、親が手動で再開します。各ジョブの結果（`output.log`・`completion.json`）を確かめ、すべて成功ならpushしてPRのCIを照合する。失敗があれば直す。最後の返答にHEAD・検証（V6照合の件数を含む）・CIの結果を短く書く。
