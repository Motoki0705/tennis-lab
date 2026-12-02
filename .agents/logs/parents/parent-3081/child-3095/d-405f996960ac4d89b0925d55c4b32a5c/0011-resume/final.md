[#3190](https://github.com/Motoki0705/tennis-lab/pull/3190) の branch に、入力照合の記録、`checkout` への配置変更、Drive 同期の修正を統合しました。ローカル HEAD は `c8764fb4bfdff438a35fbe4bcefd7d8b089d2c59`。対象テスト26件が29.60秒で成功し、pre-commit の Ruff・mypy も通りました。push 前の規約テストを起動しました。

共有コート校正とドリフト診断は、元動画4本との対応を照合し、10点・11,055,469 B にまとめました。入力追加 branch のローカル HEAD は `8cde3be5c1db900138baf20715754cb05c9aad95` です。Drive への公開、`download-tree --manifest-pins` による読み戻し、規約テストを起動しました。結果確認後に両 branch を push し、#3190 の本文更新、#3264・#3268 のクローズ、入力追加 PR の作成を行います。

WSL の `e2e-3095-clip037-ball` は実行前に取り消し、キューの終端記録で `cancelled` を確認しました。[取消の記録](https://github.com/Motoki0705/tennis-lab/issues/3095#issuecomment-7350033673)

**別 issue の再現条件**  
`e828ed96eee0268acc884c1333a176a48f9ac214` の `video_000/clip_037` を、クリップ単位の校正、ボールによるコート向き判定、各サイド2人で実行します。選別半幅5.485 mでは、cam2 由来の次点が meiji-ia で200、WSLのCPU再生で196フレームとなり、選出境界の290フレームに対する比率閾値0.5を超えます。CPU再生では、保存済みの校正・追跡・外観特徴・ボール観測を照合し、`CourtSideModule` → `select_linked_candidates` → `associate` を実行します。半幅だけを4.115 mにした対照では、cam2 の該当区間が49フレームとなり、必要な73フレームを下回って4人の対応が通りました。[再現の詳細](https://github.com/Motoki0705/tennis-lab/issues/3095#issuecomment-7349880787)

通し試験は #3190・#3262 と入力追加 PR を取り込んだ main で実施します。現時点の main では `uv.lock` が初回構築時から変わっているため、投入前に対象 commit の環境を照合し、必要な再構築を行います。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261202T151944Z_e9f66bd8e519_e2e-3095-integrated-skill-prepush","20261202T152021Z_6e8ea186b94d_e2e-3095-shared-court-publication"]}}