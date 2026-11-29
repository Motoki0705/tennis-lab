# #2833: 主要7条件をvalで調整し固定testで比較する

親 #2741 の子 #2833 の本文（目的・範囲・対象外・Acceptance checklist）と、親本文の「調査方針：主要7条件」「条件付き追加」「データ・評価契約」「実験順序・予算・停止条件」を読む。先行する子の成果は次のとおりmainに入っている（または記録PRとして固定済み）。

- #2830（PR #2835、merge `d54ff4d`）: `ball_points.method = current / wasb / tracklet_dp`、`max_candidates` K=1/8、方向転換遷移の切替、schema v5（候補の出自・選択順位・採否理由・LOESS前座標・`track_start`）。候補方式のLOESSは再捕捉の境界で区間を分ける。
- #2831（PR #2837、merge `ff4d299`）: `src/tennis_scene/evaluation/ball3d` の4view・4fold LOCO、球の情報を使わない共通幾何（69/69 clip適格、train 47・val 11・test 11）、固定分母の指標、イベント窓、paired bootstrap、外部2D参照とAI目視監査ラベルの別々の採点。入口と契約は `src/tennis_scene/evaluation/ball3d/README.md`。
- #2832（記録PR #2876、HEAD `de33775464f8db830577254ae6fe67341557ddab`、受入は親が照合済みでマージ待ち）: 69 clip×4 camの検出証拠store、来歴監査、val候補診断、AI目視監査subset（val/test各300 camera-frame）のラベル。記録は `knowledge/runs/run-i2741-meiji-ball-evidence/`。検出証拠storeのパスとSHA-256はその README と `verified-evidence/evidence-manifest.json` にある。

## 人間の判断（親の合意）

2Dの位置一致の主な幅は **FHD相当10px未満**（対角長比で換算、元画像単位で記録）とし、方式選択の2D F1もこれで計算する。4px未満（既存 `BallDetectionMetrics`）と20pxは同じ予測からの感度として必ず併記する。根拠は #2832 の外部2D参照と検出のずれの点検（同時刻でも中央値約6px）。評価基盤の既定値と違う場合は、評価の呼び出し側で明示的に指定し、既定値を黙って変えない。

## 先行診断から分かっていること（結論ではない）

- valの外部参照 `observed`（22,747件）に対する候補recall@1/@8（#2832 の記録）:

  | 一致幅 | 閾値前 | 閾値後（score 0.5） |
  | --- | ---: | ---: |
  | 4 px | 18.52% / 23.20% | 15.48% / 15.55% |
  | 10 px | 54.14% / 68.24% | 42.94% / 43.32% |
  | 20 px | 66.29% / 85.59% | 50.63% / 51.13% |

  同じscore閾値の下では recall@8 と recall@1 がほぼ同じで、候補の再選択で回復できる余地は小さい見込み。閾値前は差が大きいが、新方式だけ閾値を下げない合意なので、このturnの比較では閾値を変えない。K=1とK=8の差が小さいこと自体も結果として扱い、閾値が余地を消している点は今後の課題として記録に書く。
- AI目視監査の印は検出候補と外部参照の位置そのもので、選んだ印の座標がラベルになる。候補を選ぶ方式に有利で、平滑化した座標は印から少し外れる。監査subsetでの結論はこの性質を書き添えて示す。

## 土台のbranch

このworktreeは未マージの記録PR #2876 のHEAD `de33775` を土台にしている（stacked）。記録PRは #2876 のbranch `codex/parent-2741-issue-2832-primary` をbaseにして作り、境界commit `de33775` をPR本文に書く。#2876 がmainにマージされたと親が伝えたら、cleanなworktreeで境界から後のcommitだけをmainへ載せ替え、PRのbaseをmainに変えて差分・CIを新HEADで確認する。#2876 の記録ファイルは変更しない。

## 進め方

1. 7条件（R/C/W1/W8/G1/G8/G8-cont）を同じ検出証拠・同じ共通幾何で再生する。R は raw argmax＋既定score閾値（時間gate・LOESSなし）。検出器・候補生成・score閾値・checkpointは全条件で固定する。新方式だけ閾値を下げない。
2. valだけで設定を探索する。W系・G系は各最大6組、Kペアで共通の設定を選ぶ。G8-contはG8の設定を再tuneせずに使う。探索した全設定と結果を保存する。
3. 方式の選択規則（valの2D F1＠10px、LOCO failure/coverage、イベント近傍の劣化の組み合わせ方）と選んだ設定をcommitしてから、testを一括で1回だけ評価する。commitと評価実行の時刻を記録する。testを見て条件や設定を足さない。
4. 指標は #2831 の評価基盤で出す: 2D（P/R/F1・出力率・回復・誤棄却・改悪、10px主・4/20px感度）、候補上限、gross error（10/20/40px）、4fold LOCO failure/coverage、イベント窓内外、固定 `event_detection.method=rule` の下流イベント（P/R/F1@±2frame・時刻誤差）、コスト（CPU時間[local path]）。外部2D参照はstatus別（`observed` が主）、AI目視監査ラベルは別に採点する。clip単位のpaired bootstrapを付ける。
5. 共通・回復・喪失点の比較表と、同一フレームで raw・current・候補方式・参照位置・候補順位・棄却理由・3D軌道を並べる動画を作る。成功例と、接触近傍・誤回復・長い欠測の失敗例を含める。
6. 条件付き追加（M、Ilin/Ilearn）を行うべきかを、親本文の条件（Mは「正しい候補が残るが単眼選択を誤る」例がvalで確認できた場合のみ、など）に照らして判定し、根拠の数値を添えて報告する。このturnでは実行しない。
7. knowledgeの実験ノードと再現手順を、同梱スクリプトとともに記録PRにまとめ、`Closes #2833` を書く。PR本文に `## 実行証拠` を置く（[ナレッジ記録PRの作成](.agents/skills/parent-session/references/workers.md#ナレッジ記録prの作成)）。`src/` やテストの変更が要るなら、記録PRとは分けて親へ理由を返す。

GPUを使う処理があればtraining queue経由にする（`TRAINING_QUEUE_DIR` はmain checkoutの `.training_queue/`）。長い処理はjob IDを `kind: "queue"` か `kind: "local"` で宣言して待つ。

## 受け渡し

記録PRの番号・完全なHEAD、7条件のval/test主要指標の表（10px主、4/20px感度）、選択規則と選んだ設定、条件付き追加の判定と根拠を報告して `state: "done"` を返す。
