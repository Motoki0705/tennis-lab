[PR #3346](https://github.com/Motoki0705/tennis-lab/pull/3346) を ready で作成しました。ブランチは `codex/parent-3226-issue-3321-primary`、HEAD は `ae4cad2951933d204881163356d6adce87a65505` です。

CLIP-ReID の L2 正規化を固定16行の FP32 計算に変更しました。CPU の B=1〜16 と、本番 TensorRT の実crop **420件**で、バッチサイズ・行位置・相手を変えたときのバイト一致を確認しました。

固定7本では、変更前後で有効159,199行のうち4行が変化し、埋め込みの最大差は `1.49e-8` でした。追跡・選別・対応付けのIDと割当は完全一致し、整列から scene までの**最大座標差は0 mm**でした。

| 計測区間 | 変更前 | 変更後 |
| --- | ---: | ---: |
| GPU観測の正規化 | 0.794秒 | 0.869秒 |
| 三角測量 | 778.08秒 | 811.08秒 |
| S1配置 | 170.53秒 | 181.08秒 |

関連 pytest 65件、push 前の規約テスト99件、pre-commit の Ruff・mypy が成功しました。初回GPU検証はDINOの初期化漏れで停止し、固定版を用意して再実行しました。[PRのCI](https://github.com/Motoki0705/tennis-lab/actions/runs/47027300762) は実行中で、統合レビューは親に引き渡します。

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}