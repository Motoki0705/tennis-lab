# #2702 primary 第8ターン: TRT16 診断点の照合と、最終版の仕上げ

自動再開の上限に達したので、親が手動で再開する。第7ターンの排他ジョブ（`...i2702-codino-trt16-full-diagnostic-b1`）は done で終わった。親が確認した出力は次のとおり。

- 両モデルの `trt16-parity-failed-diagnostic/` に accuracy.json、predictions.jsonl、speed-b1.json がある。
- 親が速度の receipt で見た値（model_gpu）:
  - Swin-L TRT16 は P50 804.5 ms。PT16 の stage wall P50 618.92 ms より遅い。
  - ViT-L TRT16 は P50 922.5 ms。PT16 は 1,200.13 ms。
- この比較は親の目視なので、表には同じ定義（stage wall P50/P95）の値をあなたが receipt から取り直して載せる。
- 第7ターンのジョブが使ったファイルは、もう変更してよい。

## 1. 第7ターンの指示 3 を実行する（CPU のみ）

第7ターンの「3. 結果を受けたターン」の1〜4をそのまま行う。

1. **全件の照合**: 全件の予測から、PT16 対 TRT16 を共通の比較器で比べる。全行と共通 score ≥0.50 の両方で比べ、ECDet の full-cohort 比較と同じ形にする。
2. **Recall の比較**: Recall@0.50/0.75、小人物、共通 score の Recall を PT16 と比べる。
3. **表と図**: 比較表と Pareto 図に「TRT16（parity 不合格・診断点）」として載せ、frontier からは外す。
4. **不具合か揺らぎかの判断**: 変換の不具合なのか、低 score 行の揺らぎなのかを判断し、根拠とともに CODINO.md と COMPARISON.md に書く。

加えて次の2点を守る。

- **Swin-L の TRT16 が PT16 より遅い件**: 同じ定義の値で確かめたうえで、事実として記録する。原因を書く場合は、手元の証拠で言える範囲にとどめる。例: 単一の Myelin ForeignNode への融合、workspace 4 GiB。
- **追加の GPU 計測はしない**: 原因究明のための追加 GPU 計測は行わない。B=2、層精度の変更、別 backend も扱わない。

## 2. DINOv3 7B の記録を「欠測（B）」で確定する

人間が会話で方針を変えた（2026-12-02、原文「INOv3 7B を B（欠測の記録だけ）に切り替えましょう」）。

- **決まったこと**: RTX 5060 Ti での PT16・TRT16 は、VRAM 容量超過として根拠付きで欠測に記録するだけにする。重みは取得せず、meiji-ia などの別機材でも実測しない。
- **更新するファイル**: DINOV3.md、COMPARISON.md、run README、比較表の DINOv3 7B 行。「人間の回答待ち」「別機材での実行を確認中」を「欠測（VRAM 容量超過。人間の判断 2026-12-02、選択肢 B）」に直す。
- **根拠**: 前の dinov3 ターンの見積もり（PT16 B=1 の下限 17.30 GiB など）を使う。
- **掲示板の扱い**: 掲示板の旧回答（board:0006619bce503b0af9d5d1c1472b2236 の選択肢 A）は、会話での判断で置き換えられた。そう分かるように書く。
- **統合しないもの**: dinov3 worktree に残っている未 commit の meiji-ia 準備ファイル（`dinov3_meiji_ia.py`、`dinov3_meiji_input.py`、`tests/unit/knowledge/test_dinov3_meiji_ia.py`）は使わない。統合もしない。

## 3. 仕上げ

次を済ませてから `done` で返す。

1. 比較表・Pareto 図・診断・overlay・evidence JSON の最終版を、hash 付きで knowledge に記録し、commit・push する。
2. 関連テスト、pre-commit、pre-push の規約テストを通す。
3. 既存の比較結果と標準経路が変わっていないことを確かめ、その根拠を残す。
4. PR #3197 の本文を更新する。この PR が完了条件をすべて満たす統合 PR になるので、closing を `Closes #2702` に変える（親の判断）。
5. PR を ready にする。

最終報告には次を書く。
- 完了条件5項目それぞれの充足状況と、根拠へのリンク。DINOv3 7B は欠測（B）として、その中に含める。
- TRT16 についての判断（不具合か揺らぎか）と、速度の事実。
- push した HEAD と、テストの件数・結果。

## 守ること

- primary worktree と Co-DINO の assets は消さない。#2707 の親が、この worktree の commit `829cda0d08fde4b5347a26e28a565d8f7c31266a` で Co-DINO の PT16 速度を測る予定がある。
- GPU は使わない。
