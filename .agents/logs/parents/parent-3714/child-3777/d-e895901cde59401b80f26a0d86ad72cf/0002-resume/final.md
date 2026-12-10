**推奨は、確認済みの範囲を残す案 C です。** 名目フレームだけを使う案と回復数・下流結果は同じで、打球時刻の不確かさを残せます。

A/B 後も勝者が保留だったレビュー済みの点は train 3点・val 1点・test 1点でした。train・val の4点はいずれも `certain` で、未確認区間に3D位置がありました。

| クリップ | 名目打球・注釈誤差 | 規則の打球窓 | 窓内の未確認 | 案 C の結果 |
| --- | --- | --- | --- | --- |
| clip_011・train | f442 ±1 | f439–445 | f439–445、7フレーム | 打球フレーム自体が未確認で保留 |
| clip_029・val | f435 ±5 | f430–440 | f430–434、5フレーム | f435–440 を使い、−Y の勝ち・`unreturned` |
| clip_049・train | f853 ±4 | f849–857 | f849–852、4フレーム | f853–857 を使い、+Y の勝ち・`net_error` |
| clip_058・train | f479 ±3 | f476–482 | f481–482、2フレーム | 打球後にも未確認があり保留 |

両案 C とも、**B から train・val 各1点が追加で決まり、勝者と終了原因は2点とも独立参照と一致**しました。既定比の勝者新規確定は train 3点・val 1点で、誤りと既存確定の変更は0点です。test は新規確定1点で、B からの増分は0点でした。Auto は B の時点で再開候補 f855 が検出範囲内にあり、C による追加確定は0点でした。

レビュー済み系列では B から勝者5点と得点前後8項目が追加で確定し、得点台帳と一致しました。台帳の確定は train で12件、val で10件増え、厳格統計の値または上下限は **B 比17セル、既定比32セル**で変わりました。現行 QA はレビュー済み train 1,574問・val 419問、Auto 0問で、両案とも同数でした。

案 C は、確定フォールト後に同側・同一選手が再開し、間の観測がポイント外で、注釈者が旧球と次のサーブを区別できた場合に限ります。それでも未確認区間に別の打球がなかったことは、この1試合では証明できません。採用判断には、残球の区分を構造化した上で別試合での照合が必要です。

専用 DB の読み取り専用を確認し、既定の台帳・読み出し・厳格統計6,756セルと前回の B の出力を再照合しました。回帰・境界テスト128件に合格しました。

[追加計測の報告・点別表](https://github.com/Motoki0705/tennis-lab/blob/7dfed86f48109e891c4caf519bf618db25c4b1f9/outputs/issue-3777/contact-window/report.md) · [再現手順](https://github.com/Motoki0705/tennis-lab/blob/7dfed86f48109e891c4caf519bf618db25c4b1f9/outputs/issue-3777/contact-window/README.md) · [成果物の SHA-256 一覧](https://github.com/Motoki0705/tennis-lab/blob/7dfed86f48109e891c4caf519bf618db25c4b1f9/outputs/issue-3777/contact-window/SHA256SUMS)

`SHA256SUMS` 自体の SHA-256 は `fbeb0fec0911459c12cce48f8c0d5b7d001fbbdf2dcff44f81762d102ad7330b` です。

PARENT_RESULT {"schema_version":2,"state":"done","wait":null,"pr":null,"head":"7dfed86f48109e891c4caf519bf618db25c4b1f9","verification":[{"status":"passed","summary":"明治V6の各69クリップでC範囲・C名目を計測。Bから増えた勝者はレビュー済みtrain 1点・val 1点で双方正解。Autoは追加0点、testは件数のみ"},{"status":"passed","summary":"両案の系列・台帳・厳格統計・QAを再集計。レビュー済みの厳格値・上下限はB比17セル、QA件数差0。既定の台帳・読み出し・統計6756セルと前回Bの出力がバイト一致"},{"status":"passed","summary":"ローカル計測job両方が終了値0。既存・境界テスト128件、Ruff、成果物SHA-256照合に合格。Git管理下の差分0"}]}