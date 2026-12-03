[#3190](https://github.com/Motoki0705/tennis-lab/pull/3190) に入力照合の記録、worktree 配置、Drive 同期の3修正を統合しました。HEAD は `c8764fb4bfdff438a35fbe4bcefd7d8b089d2c59`。対象26件が29.60秒、規約テスト120件が58.22秒で成功し、pre-commit も通過しました。#3264・#3268 は統合先を本文に記して閉じました。[CI](https://github.com/Motoki0705/tennis-lab/actions/runs/46914467175)

[#3288](https://github.com/Motoki0705/tennis-lab/pull/3288) に共有校正とドリフト診断の Drive pin を追加しました。HEAD は `8cde3be5c1db900138baf20715754cb05c9aad95`。`download-tree --manifest-pins` で10点・11,055,469 Bを80.249秒で回収・照合し、標準ローダーで元動画4本との対応を確認しました。規約テストはメモリ予約を2 GiBから4 GiBへ修正して再実行し、123件が2.23秒で成功しました。[CI](https://github.com/Motoki0705/tennis-lab/actions/runs/46915353141)

旧 WSL ジョブ `e2e-3095-clip037-ball` は実行前に取り消し、`cancelled` を確認しました。[取消の記録](https://github.com/Motoki0705/tennis-lab/issues/3095#issuecomment-7350033673)

別 issue の再現条件は `e828ed96eee0268acc884c1333a176a48f9ac214`、`video_000/clip_037` の4視点、クリップ単位の校正、ボールによる向き判定、各サイド2人です。保存した校正・追跡・外観特徴・ボール観測で `CourtSideModule` → `select_linked_candidates` → `associate` をCPU再生します。選別半幅5.485 mでは、cam2 由来の次点が選手の290フレームに対して meiji-ia で200、WSLで196となり、比率閾値0.5を超えます。半幅4.115 mの対照では該当区間が49フレームとなり、必要な73フレームを下回って4人の対応が通りました。[再現の記録](https://github.com/Motoki0705/tennis-lab/issues/3095#issuecomment-7349880787)

#3190・#3262・#3288 のマージ後、対象の main で環境をそろえ、SceneResult の生成・回収・可視化と両環境の比較を再開します。

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}