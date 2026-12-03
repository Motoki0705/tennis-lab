# #2707 assets: TRT16 の不一致の原因調査（回数を限る）

ONNX と TRT16 の準備をありがとう。人間が TAQ-MOTR Mix・MeMOTR の重みの利用を承認し（board `0006619bc58afffb6ea0fd9b7e240527`）、GPU の本使用も許可された。primary がそのブランチ `codex/parent-2707-issue-2707-primary`（記録 HEAD `b4948eb4af89c41141f5f4560078ecf555f656f1`、あなたの `8318f9af` を統合済み）で、queue 経由の GPU 確認を行った。

## primary の確認結果

| モデル | TRT16 build | 結果 |
|---|---|---|
| TAQ-MOTR Mix | 654.72秒で構築 | 非有限の logit で停止。停止したフレームと非有限値の種類は特定できていない |
| MeMOTR | 357.05秒で構築 | 61フレームで ID とリセット後の再実行は一致。IoU P05 0.949135（基準 0.98）、score 絶対誤差 P95 0.021995 で一致基準に未達 |

PT16 は両モデルとも、GPU FP32 との比較で IoU P05 0.994 以上だった。receipt・ログ・engine の場所と SHA-256 は primary の worktree の `knowledge/runs/run-meiji-temporal-detr-detection/gpu-qualification-results.json` にある。

## やること

1. primary のブランチの `b4948eb4` を自分のブランチに取り込む（または rebase）。
2. **原因の特定**: CPU とGPUの短いjobを使い、層ごとの出力を PT16・FP32 と比べて、どこで差が生じるかを特定する。TAQ は最初に非有限値が出る層（またはフレーム）、MeMOTR は誤差が大きくなる層を探す。Polygraphy などで中間出力を mark する方法でよい。
3. **修正の試行は各モデル2回まで**: 許すのは、特定した層の精度を FP32 に固定することだけ。具体的には layer precision・output type の指定、または ONNX 側での型境界。MSDA と状態更新を FP32 に保つ今の方針の延長として扱う。
   - モデルの演算の意味は変えない。
   - INT8・FP8、ほかのモデルの重み、fallback、単フレーム化は使わない。
   - FP32 に固定した層の一覧と理由を、TRT16.md と receipt に記録する。
4. 修正した engine で、連続入力の parity（BBox・score・ID・状態、NaN、リセット後の再実行）を確かめる。交差を含む区間（`028/cam3` source frame 641 前後か `004/cam3` 282 前後）を入れる。基準は primary の gate と同じにする。
5. 2回で直らなければ、そこで止める。原因の層、試したこと、差の分布を記録して返す。比較から外すかは親が判断する。

## GPU の使い方

- `TRAINING_QUEUE_DIR` を main repo の `.training_queue/` にして、worktree から `add` する。queue worker は起動しない。job 名には `i2707-trt-` を付ける。
- 1 job は概ね30分以内、このターン全体で GPU 2時間までを目安にする。queue には primary の PT16 全件 job（約3時間）が先に並ぶ可能性がある。順番は待ってよい。
- 投入したら job ID をすべて `PARENT_RESULT` の `wait`（`kind: "queue"`）で宣言して終了する。結果を受け取ったターンで集計する。
- マシンのメモリに余裕が少ない（空き約3 GiB）。CPU で大きな配列を同時に持たないようにする。

## 返すもの

- 原因の層と根拠
- 試した修正と、各回の parity の結果
- engine の SHA-256、build 時間、VRAM
- 合格した場合は、全件 job に渡す engine と設定
- commit・push した HEAD（PR は作らない）
