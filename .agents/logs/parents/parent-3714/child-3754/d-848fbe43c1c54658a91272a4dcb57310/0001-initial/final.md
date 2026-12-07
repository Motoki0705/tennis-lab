同一選手・ペア比較は train 18問・val 6問減りました。保留の接触をまたいで連続打球を確定できないためです。区間打数は train 13問・val 3問減り、うち14問は接触の保留、2問は注釈範囲の分断によります。

| split | 旧版 | 新版 | 独立参照との一致 |
|---|---:|---:|---:|
| train | 1,574 | 1,492 | 47/47 |
| val | 419 | 400 | 39/39 |
| test | 0 | 0 | 対象外 |

新版の1,892問はすべて確定事実に基づき、全設問の根拠IDを台帳と照合しました。追加7問・削除108問で、対応した1,885問の正解は一致しました。#3694 の終了原因14件では、両版で同じ8件を出題しました。旧版は監査用と #3696 用の両方を再生成し、保存済みファイルとのバイト一致と既存の読み込みを確認しました。

`clip_006` は、得点台帳が確定として返す勝者側から新版に1問追加されました。人手判断との食い違いが残るため、独立照合では参照未確定に計上しています。

- 実装 HEAD `f5371eff2e029760ac6bd219c48a387d7a987b71`。対象テスト89件と pre-commit の Ruff・mypy が通過しました。
- 記録 HEAD `90d5d5d96ac3113953e0a692f4be76d5779e4261`。`kg_validate.py` と `kg_repro_paths.py` が通過し、再現実行で13ファイルの SHA-256 が一致しました。
- 件数・増減理由・参照の内訳・終了原因14件の記録を保存しました。[比較 JSON](https://github.com/Motoki0705/tennis-lab/blob/f5371eff2e029760ac6bd219c48a387d7a987b71/outputs/issue-3754/comparison.json) · [SHA-256 一覧](https://github.com/Motoki0705/tennis-lab/blob/f5371eff2e029760ac6bd219c48a387d7a987b71/outputs/issue-3754/SHA256SUMS)

両PRの公開は、投入済みの回帰テストと push 前の規約テストの結果待ちです。

PARENT_RESULT {"schema_version":2,"state":"waiting","wait":{"kind":"local","job_ids":["20261207T131248Z_6831ffc3ffeb_issue-3754-regression","20261207T131248Z_159878b0502f_issue-3754-prepush"]},"pr":null,"head":"f5371eff2e029760ac6bd219c48a387d7a987b71","verification":[{"status":"passed","summary":"DB-QA・事実台帳の対象テスト89件と、実装HEADのpre-commit Ruff・mypyが合格"},{"status":"passed","summary":"明治V6の新版1,892問の台帳IDを全件照合。独立参照はtrain 47/47・val 39/39で一致。test生成0問"},{"status":"passed","summary":"旧版2構成の全ファイルをバイト一致で再現。#3696の学習・val読み込みと既存動画バンドルを確認"},{"status":"passed","summary":"記録HEAD 90d5d5d96ac3113953e0a692f4be76d5779e4261 でkg_validateとkg_repro_pathsに合格。再現実行で13ファイルのSHA-256一致"}]}