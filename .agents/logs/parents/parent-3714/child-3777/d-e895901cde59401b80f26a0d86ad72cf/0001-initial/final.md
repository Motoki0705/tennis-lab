明治 V6 では、案 A と同一選手の確認を加えた案 B が同じ結果でした。新たに勝者が決まったのはレビュー済みの train 2点と Auto の train 1点で、3点とも得点台帳と一致しました。

| 構成 | train 新規確定／正解／誤り | val 新規確定／正解／誤り | test 新規確定 | 既存のクリップ内確定が変わった点 |
| --- | ---: | ---: | ---: | ---: |
| reviewed_sequence | 2／2／0 | 0／0／0 | 1 | 0 |
| Auto | 1／1／0 | 0／0／0 | 0 | 0 |

- **レビュー済みの保留一覧**。`serve_restart_tracking_gap` は9点でした。train は clip_011・016・049・055・058、val は clip_023・029、test は2点です。val の clip_002・022 は先行サーブの結果が未確定、test の別の2点は `flight_gap_contact_possible` でした。clip_023 ではレット後にも再開保留が発火しました。
- **Auto の保留一覧**。train の clip_049 は再開区間、clip_013 は終端の着弾探索で保留になりました。どちらも該当フレームの3D位置はあり、検出器のカバレッジが欠けていました。
- **clip_029**。サーブ間の f263–434 は172フレームすべてに3D位置がありました。両案でサーブ間を通過しましたが、2本目 f435 の打球判定窓にも未確認の f430–434 が含まれ、`flight_gap_contact_possible` で保留が残りました。

独立照合で新たな誤りはありませんでした。新規の終了原因はレビュー済み clip_016 と Auto clip_049 で一致しました。レビュー済みの新規サーブ結果2件は参照と観測を共有しており、独立正解数から除きました。サーブ番号を含む全照合は報告に記載しています。

**下流では、厳格統計の値または上下限がレビュー済み33セル、Auto 3セルで変わりました。** 例として、レビュー済みでは選手の敗戦時の終端位置がベースライン後方にある割合が 0% → 10%、Auto ではチーム A のネットエラー数が 8 → 9 でした。得点前後の確定値と現行 QA の設問数は同じでした。QA はレビュー済みが train 1,574問・val 419問、Auto が0問です。

次の確認案には **B** を推奨します。同一選手を確認した上で、この試合では A と同じ点を回復できました。val の勝者回復は0点で、A/B の判断が分かれる場面も得られていません。

既定の台帳・3種の読み出し・厳格統計6,756セルは固定出力とバイト一致し、既存テスト116件が通過しました。専用DBは読み取り専用で使用し、Git管理下の差分は0です。

[点別表・セル差分・集計報告](https://github.com/Motoki0705/tennis-lab/blob/7dfed86f48109e891c4caf519bf618db25c4b1f9/outputs/issue-3777/report.md) · [再現手順](https://github.com/Motoki0705/tennis-lab/blob/7dfed86f48109e891c4caf519bf618db25c4b1f9/outputs/issue-3777/README.md) · [計測コードと結果の SHA-256 一覧](https://github.com/Motoki0705/tennis-lab/blob/7dfed86f48109e891c4caf519bf618db25c4b1f9/outputs/issue-3777/SHA256SUMS)

`SHA256SUMS` 自体の SHA-256 は `f3134785a4ebb7ee70148d71dfb28b03f186e0ca16386bd02ec82edbf2554292` です。

PARENT_RESULT {"schema_version":2,"state":"done","wait":null,"pr":null,"head":"7dfed86f48109e891c4caf519bf618db25c4b1f9","verification":[{"status":"passed","summary":"明治V6の2構成・各69クリップでA/B両案を再実行。train・valの独立照合とtestの件数を記録し、系列・スコア・厳格統計・台帳・QAの差分を生成"},{"status":"passed","summary":"既定の台帳・3読出し・厳格統計6756セルが固定出力とバイト一致。両ローカル計測jobの終了値0"},{"status":"passed","summary":"既存テスト116件、Ruff、成果物24件のSHA-256照合に合格。Git管理下の差分0"}]}