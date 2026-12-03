[PR #3385](https://github.com/Motoki0705/tennis-lab/pull/3385) をreadyで作成しました。ブランチは `codex/parent-3226-issue-3300-primary`、HEADは `bf3a4c06000b0926d03ff52769d4b2ba838100d4` です。CIは実行中です。

`clip_027`・`clip_037` の標準・多視点で、1・4ワーカーの配列とscene NPZ本体がバイト一致しました。指定のsolver計時値2種類だけを正規化すると、artifact ID・execution key・sidecarも一致しました。標準ではViTPose・CLIP-ReID・HMR2のバッチの組が変わり、4ワーカーで別クリップのCPU処理と重なる推論区間を86件確認しました。

| 経路 | wall（1→4ワーカー） | ピークRSS |
| --- | ---: | ---: |
| 標準 | 978.74 → 908.71秒 | 4.60 → 5.09 GiB |
| 多視点 | 208.02 → 193.04秒 | 3.33 → 4.19 GiB |

初回の比較スクリプトは自動生成された出力パスの差で停止したため、正常に公開済みの標準成果物を再利用し、多視点だけを再投入しました。共有GPU枠の占有は合計約38分12秒でした。 [検証記録](https://github.com/Motoki0705/tennis-lab/issues/3300#issuecomment-7369615675)

関連試験159件、push前の規約試験286件、Ruff・mypyが通過しました。固定7本のCPU投入要求112件を復元でき、CUDA初期化はありませんでした。固定7本の統合E2E比較は #3304 に残ります。

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}