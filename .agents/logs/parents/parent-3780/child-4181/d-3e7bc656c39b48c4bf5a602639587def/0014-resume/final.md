試合入口の既定を GPT-6.2 Sol に変更し、GPT-6.1 Sol を比較用に残しました。Terra は起動前に拒否します。候補 `27cf2743b41c459dfe6221eeb2c338d68179a11f` で回帰55件と pre-commit が通り、push 前の規約テストを実行中です。 [PR #4193](https://github.com/Motoki0705/tennis-lab/pull/4193)

CPU 試験ではコマンドの HTTP・外部 IP への接続が拒否され、ファイル保存と `./check` が通りました。実際の Codex はモデル API から応答しましたが、こちらが設定した48秒の期限に達し、その起動では接続試験まで進みませんでした。承認された起動1回は使用済みです。

隔離版 Sol の221コマンドを再監査し、外部取得と検出器の読み込み・推論はいずれも0件でした。Terra の2件は不採用の診断記録に更新し、#4182 の比較入力は3種類で確定しました。 [比較入力](https://github.com/Motoki0705/tennis-lab/issues/4182#issuecomment-7590993195)

PARENT_RESULT {"schema_version":2,"state":"waiting","wait":{"kind":"local","job_ids":["20261210T155725Z_933b35d6bbb6_i4181-prepush-27cf2743b"]},"pr":4193,"head":"5958ff8ae031abb421d08c633d6747cf7be1a286","verification":[{"status":"passed","summary":"候補27cf2743bで回帰55件、pre-commit、CPUでの通信遮断と書き込み・検証に合格"},{"status":"passed","summary":"隔離版Solの外部取得と検出器利用は0件。Terra不採用と比較入力3種を記録"},{"status":"failed","summary":"実際のCodexはモデルAPIから応答したが、48秒で期限に達し、実モデルが起動する接続試験は未実施"}]}