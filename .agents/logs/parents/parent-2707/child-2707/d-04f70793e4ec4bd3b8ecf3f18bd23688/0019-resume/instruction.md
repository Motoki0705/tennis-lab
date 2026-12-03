# #2707 primary: push、標準経路との ID 比較、PR の作成

集計をありがとう。MeMOTR TRT16 の全件結果と、新しい基準による速度の Pareto を受け取った。前のターンは、push 前の規約検証（`temporal-trt16-final-prepush`）を待つ間に、自動再開の上限で止まった。検証は exit 0 で終わり、846ノードでエラーは0件だった。

## 0. push

`7620db7dc99cdadfe03d2a0e1bd8029d1dd400d9` を push し、同じ HEAD の CPU CI を起動する（origin はまだ `193ece37`）。

## 1. 親の判断（PR に書く）

- **TAQ TRT16**: parity 不合格（2回の修正後も IoU P05 0.975）。Issue の「変換故障は Pareto 候補から除外」に従い、frontier の外に置く。
- **Co-DINO ViT-L の wall**: 新しい基準でも適格にならなかった。「共有負荷下の参考値」として、負荷の値を付けて載せる。主の Pareto には、適格な点だけを使う。補助の CUDA event の Pareto には載せる。
- **4視点から 3D までの置換**: 今回は実施しない。理由は次の2つ。
  - Issue は、下流の実験を有望な条件が出てからの追加判断にしている。今回は、両時系列モデルが精度と速度の両方で RF-DETR-L TRT16 に劣った。
  - #2636 の交差の仮説についても、native track の独立 box（TAQ 220/521、MeMOTR TRT16 25/521）が Co-DINO の検出（333/521）を下回った。
  - 代表2区間の 2D overlay、artifact 契約の照合、局所 ID の確認は実施済みとする。置換の手順と確認項目は、下流検証の候補として `TENNIS_SCENE.md` に残す（記述は今のままでよい）。この判断は、人間が覆せるように PR 本文に明記する。

## 2. 抜けている比較: 標準経路との ID 比較

Issue の C 節には「ID を出すモデルは、既存の単フレーム検出＋person_tracking の経路との比較も行う」とある。いまの ID 診断（RESULTS.md の64行目以降）は native track だけで、標準経路との比較が無い。
- 共通6 clip・4 camera について、既存の標準経路の追跡成果物を探す。対象は、単フレーム検出から StrongSORT++[local path] を通した camera 内の track。#2487・#2495・#2496 の run や multiview の評価 run など、同じ媒体・同じフレームのものを使う。
- あれば、同じ採点契約で ID 診断を出し、native track と並べる。
  - 指標: ID switch、断片化、ID 付き対応点、ID 一貫性。
  - 部分参照の player ID に対応する観測だけを使い、未ラベルの人物を FP として扱わない。
  - 使った成果物の hash と、検出器・tracker の設定を記録する。
- 無いか、同じ媒体・フレームに対応できない場合は、新しく生成しない。そのときは、必要な処理（検出、ViTPose、CLIP、tracker）、GPU 時間、ディスクを見積もって返す（実施は親が決める）。この場合、PR は作らずに止める。

## 3. PR の作成（2 が保存済みの成果物で完了した場合）

テスト・pre-commit・push 前の規約検証を通して push し、PR を作る。
- **対象**: branch `codex/parent-2707-issue-2707-primary` から main へ。日本語の本文で、`Closes #2707` を付ける。
- **本文に書くこと**:
  - 完了条件の各項目と、その根拠になる knowledge の場所
  - 主の結論。時系列の2系列は、全体と難例の全層で、最良の単フレーム対照に劣った。ARUDet・MotionDETR は公開資産が無く、未実測
  - 速度と Pareto
  - 1 の判断3点
  - 交絡（学習データ、backbone、解像度）
  - 既存の比較と既定の recipe を変えていないこと
  - 重みは commit せず、SHA-256 と出典だけを記録したこと
- **形式**: draft ではなく ready にする。`review-preflight` は親が行う。

## 返すもの

- push した HEAD と CI
- 標準経路との ID 比較の結果（または生成の見積もり）
- PR 番号（作った場合）
- 親の判断が要る未解決点
