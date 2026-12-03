# #2707 primary: 実重みの GPU smoke と TRT16 の構築・parity（queue 経由）

Co-DINO の取り込みと同一 job 計測の準備をありがとう。CPU CI も成功した（`a1cd76a2`）。

## 人間の承認

TAQ-MOTR Mix と MeMOTR の公開重みについて、人間から次の回答があった（board `0006619bc58afffb6ea0fd9b7e240527`）。
> A（推奨）: 非商用の内部研究評価として両モデルを使う

重みは再配布せず、knowledge と PR には SHA-256 と出典だけを記録する。重みファイルは commit しない。

## このターンの範囲: GPU の軽い確認

本番の全件実験の前に、短い GPU job で次を確かめる。**全件の精度 job と同一 job の速度計測は、このターンでは投入しない**（結果を見て親が指示する）。

1. **PT16 smoke**（`--resource half`）: TAQ・MeMOTR の標準設定で、各モデル1系列を stride 1 で最後まで流す（例: `003/cam0`、369フレーム）。逐次 runner の receipt、raw・track の保存と再読込、採点まで通す。記録するもの: 初期化時間、ms/frame（P50・P95）、NVML のピーク VRAM 増分、NaN の有無。同じ数フレームで GPU FP32 と PT16 の差（raw の score ≥0.50 と公式 track の BBox・score・ID の一致）も測る。
2. **TRT16 の engine 構築と parity**（`--resource all`）: `TRT16.md` の手順で両モデルの engine を作る。`verify_temporal_onnx.py` で PT16 との parity（BBox・score・ID・状態、NaN、リセット後の再実行）を、連続入力で確かめる。交差を含む区間も入れる。#2636 の `028/cam3` の source frame 641 前後か、`004/cam3` の 282 前後を使う。engine の SHA-256、build 時間、VRAM を記録する。
   - parity が通らなければ、その事実と差の分布を記録して止める。TRT16 を Pareto 候補から外すかどうかは親が判断する。fallback や単フレーム化で通さない。
   - build に失敗したら、原因の切り分けを1〜2回までにする。それでも直らなければ止めて報告する。
3. 結果から、全件の各条件の GPU 時間・VRAM・ディスクの見積もりを更新する。

## queue の使い方

- `TRAINING_QUEUE_DIR` を main repo の `.training_queue/` にして、worktree から `add` する。queue worker は起動しない（`worker: RUNNING` は親が確認済み）。
- 投入前に `status` を見る。他の親の job が実行中・待機中でも、smoke と build は短いので後ろに並べてよい。job 名には `i2707-` を付ける。
- 1つの job が他の親を長く止めないように、build と parity は1 job あたり概ね30分以内に収める。全体の目安は合計1時間程度まで。
- 投入したら job ID をすべて `PARENT_RESULT` の `wait`（`kind: "queue"`）で宣言して終了する。結果を受け取ったターンで集計し、commit・push する。

## 返すもの（結果を受け取ったターン）

- 各 job の終了状態と receipt の場所・SHA-256
- PT16 の ms/frame・VRAM・GPU FP32 との差
- TRT16 の build 可否、parity の結果、engine の SHA-256
- 全件の見積もりの更新
- 未解決点
- HEAD（PR はまだ作らない）

## ARUDet・MotionDETR

人間の回答（board `0006619bc8930d43c28263e09cfac471`）:
> A（推奨）: 公開資産で動くTAQ-MOTR MixとMeMOTRの2系列で比較を進める

この2モデルは実測しない。`ASSETS.md` に入手不可の根拠（調べた公開先、確認日、見つからなかったもの）がそろっているかを確認し、足りなければ補う。比較表では「公開資産なし・未実測」と明記する。
