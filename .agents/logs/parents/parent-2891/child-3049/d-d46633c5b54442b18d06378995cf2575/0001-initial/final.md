#3049 のready PRを作成しました。CIは実行中です。 [PR #3060](https://github.com/Motoki0705/tennis-lab/pull/3060) · [CI](https://github.com/Motoki0705/tennis-lab/actions/runs/46561322412)

- ブランチ `codex/parent-2891-issue-3049-primary`
- HEAD `83da029b067269f4802d4f2f18030a09dc1752cd`

pytestラッパーとdetached jobが同じCPU・メモリ枠を使い、枠内のjobは並行実行します。12 vCPUでの暫定値はCPU 10枠とRAMの3分の2です。E2Eでは `-n 8` 相当の実行中に `-n 4` 相当の2件が理由つきで待機し、枠の解放後に並行して進むことを確認しました。機能・回帰79件、規約153件、pre-commitが通過しました。

改善前のピークは1分load 84.27、CPU PSI 69%、swap 8.0 GiBでした。3件の投入から全件終了までは約2時間16分で、うち1件は失敗でした。同条件での改善後の計測と監視サービスのOOM停止有無の確認はmerge後に行います。手順はPRに記載しました。 [過去のピーク観測](https://github.com/Motoki0705/tennis-lab/issues/2891#issuecomment-7297085196)

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}