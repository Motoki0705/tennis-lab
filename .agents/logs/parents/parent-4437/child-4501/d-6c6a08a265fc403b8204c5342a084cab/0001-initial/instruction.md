Issueにない事情だけを添える。

- 着手の基準は、PR #4475 のマージ後のmain（`d344ba867` 以降）。削除対象の一覧と使用実績は、PR #4475 本文の「長系列の学習選択に含まれないモデルと設定」の表にある。
- PR #4475 の正式レビュー指摘R3-B4で、`MDDHybridConfig.load` が5ch DPT用YAMLを受理しないよう明示拒否を足した。hybridを削除すれば、この拒否もまとめて不要になる。
- 全体CIの比較基準: mainには ball_detection 外の既存失敗が約215件ある（agents_ops 178件、tennis_scene 15件など）。比較には、同じ時期にmainで手動実行した全体CIを使う。
- 既定のcheckpoint `ball_detection/i935-mixed-ft-s42-epoch09.ckpt` は 2ch入力・8frame・288×512 で、tennis_sceneの `src/tennis_scene/configs/pipeline.yaml` の `ball_detection` 節が設定の正本。
