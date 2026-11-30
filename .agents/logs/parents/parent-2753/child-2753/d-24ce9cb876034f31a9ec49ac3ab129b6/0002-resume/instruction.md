# 人間の確認結果: 終了原因GTの確定版と記録専用PRを作る

人間（このプロジェクトの所有者）が確認ページを見て、次のように判断した。

## 人間の判断

1. **手動記録（projects.json の得点側）は絶対に正しい。** 映像の判断が手動記録の得点側と食い違ったら、誤っているのは映像の判断である。手動記録を変更する選択肢は取らない。
2. **`video_000/clip_008`**: 人間の言葉は「clip 008についてはボレーがアウトで、そこが間違っています」。アウトの方向は **ロング（ベースラインを越えた）**。
   - `terminal_cause = out_long`、勝者は手動記録どおり A。
   - 下書きでは f582 の着地をインとみなしたため勝者が逆になっていた。f582（またはそのボレーの直後の最初のバウンド）がアウトだったと読み替え、規約どおりに `deciding_contact_event_id`（アウトにしたボレーの接触）、`deciding_contact_side`、`winner_side`、`terminal_event_id`[local path]`terminal_frame`[local path]`terminal_time_s`、`serve_attempts` を整える。どのイベントがそのボレーか・どのバウンドが終端かは、V4イベント列と映像で決める（3D・S4の線判定は使わない。これまでの規約どおり）。
   - `provenance = human_corrected`、`reviewer = human:owner`、`confidence = high`、`winner_consistency = consistent`。`rationale` に人間の判断（ボレーがロングでアウト）と、AI下書きが誤った箇所（f582 をインと見た）を書く。
3. **残り11点（clip_006/010/011/019/020/031/035/039/041/052/067）は AI 下書きのまま確定する。** `provenance = ai_draft`、`confidence = low` を残す。人間は個別には確認していない。
4. 確認対象にしなかった high の57点も `provenance = ai_draft` のまま（人間は確認していない）。

## 作業

1. 下書きに上の判断を反映して、確定版 `data/tennis_multiview/processed/meiji_4cam/point_outcome_gt/terminal_cause_gt.v1.json` を作る。確定後は書き換えない。下書きファイルは残す。
   - 69点すべてのID・point_key・勝者（projects.json と一致）・V4イベント参照を実データで再照合する。`winner_consistency = conflict` が0件であることを確かめる。
   - 生バイトの SHA-256 を記録する。
2. 判定規約（`knowledge/runs/run-i2753-terminal-cause-gt/README.md`）に次を追記する。
   - 手動記録の得点側を勝者の正とし、映像判断との矛盾は映像判断を直すという原則。
   - 確定版のSHA-256、件数（原因別・confidence別・split別・provenance別）、`clip_008` の訂正内容と、AI下書きが誤った理由（暗いライン際の着地をインと見た）。最終評価の誤り分析で、AIの映像判断の誤りの事例として参照できるようにする。
   - 低確信11点はAIの判断のまま確定したこと。最終評価では全点の数値と、低確信点を除いた数値の両方を出すこと。
3. knowledge-control に従って、記録専用PRを作る（PR本文は日本語、`Refs #2753, #2827`、closing keyword は付けない。`## 実行証拠` の json ブロックに確定版のパス・SHA-256・件数・入力の manifest/projects SHA-256 を入れる）。データ本体と動画はgitに入れない。
4. pre-commit と knowledge 検査を通して push する。

## 返すもの（最終メッセージ）

確定版のパスとSHA-256、件数の表（split × 原因、confidence・provenance 別）、`clip_008` の確定値（原因・終端イベント・時刻・勝者側）、記録専用PRのURLとHEAD。PR CI 完了前に `PARENT_RESULT {"schema_version":1,"state":"done","wait":null}` で終える。
