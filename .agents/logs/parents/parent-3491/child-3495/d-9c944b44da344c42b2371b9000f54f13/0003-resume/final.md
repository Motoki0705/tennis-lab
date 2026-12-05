閾値は初回計測前のコミット `abda0e3b1efb6575ebbc18a7e90877e8b504baf2` に入っています。規則は「最小棄却での確定値と異なる具体値を取る合法な全試合経路が、追加棄却1グループ以内にあれば、その確定を保留する」です。コミットは10:52:23、初回計測の開始は10:55:36でした。

承認どおり、固定条件で主評価と C20 の3ジョブを各1回再投入しました。比較には成功済みの固定起点 baseline と再投入の出力を使います。[再投入の記録と入力ハッシュ](https://github.com/Motoki0705/tennis-lab/blob/abda0e3b1efb6575ebbc18a7e90877e8b504baf2/outputs/e010/retry-receipt.json)

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261205T020201Z_e9063abc416c_e010-main-retry","20261205T020201Z_13f74a4d1618_e010-c20-unconstrained-retry","20261205T020201Z_e2e69886ca09_e010-c20-match-complete-retry"]}}