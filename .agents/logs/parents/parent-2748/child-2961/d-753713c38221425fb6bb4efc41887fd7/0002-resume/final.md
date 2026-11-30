150〜450秒の実映像で、9窓・231.247秒を生成し、oracle 12本すべてを覆いました。窓の割合は **77.08%** で、C3 の79.6%から2.52ポイント下がりました。時間見積もりの目安61.2%には15.88ポイントの差があります。

選択したのは WASB top-8 と12 m/sの飛行基準です。孤立クリップの被覆は開発56/58、留保 test 11/11でした。連続区間の12本中11本は開発標本です。3D有効率は27.76%から25.54%に下がりました。GPUで検出済みの5チャンクをCPUで再処理し、20件の検出をすべて再利用しました。生成した軌道と有効マスクは、設定選択時の結果と一致しました。

- 実装 `codex/parent-2748-issue-2961-primary`、HEAD `ed6374624b85715ae218f79cb77f60a3cf33adce`。親が取り込んだ C3 の修正を確認し、統計は `analytics_statistics.v9` を使っています。単体と Auto の PostgreSQL 結合は13件、13.59秒で通過し、pre-commit も通過しました。 [実装CI](https://github.com/Motoki0705/tennis-lab/actions/runs/46358753468)
- 記録 `codex/parent-2748-issue-2961-record`、HEAD `84eac221b3993450d19e1a4a0852ab48fd4115e0`。ノード130に選択規則、候補一覧、留保 test の結果を保存しました。ライブラリ検証と再現参照検査は通過しました。 [記録CI](https://github.com/Motoki0705/tennis-lab/actions/runs/46359448021)

CPUジョブで9窓の映像を書き出しています。共有コートの準備が終わったら2段目の実行に進みます。点・サーブ・終了原因・勝者の精度、全長の時間と容量の見積もりは、その実測後に報告します。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261130T051923Z_ca408c71651c_i2961-wasb-windows-and-court"]}}