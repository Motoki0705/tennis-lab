# #2707 primary: Co-DINO の取り込み、同一job速度計測、overlay、下流接続の確認

統合（ce81302e）と速度差の切り分けをありがとう。CPU CI も成功した。TAQ・MeMOTR の重みの利用については、まだ人間の回答待ち。このターンも **実重みを GPU で動かさず、queue にも投入しない**。CPU でできる準備を進めてほしい。

## 1. #2702 Co-DINO の PT16 予測の取り込み

#2702 の親（Farah）から、Co-DINO Swin-L・ViT-L の PT16 全件予測が届いた。

- 記録: PR #3197 の commit `3a1e5802f72e90ec12a0d9c5a1160ebe853b8e03`、`knowledge/runs/run-meiji-codetr-dinov3-detection/stage1-evidence.json`（予測の場所、receipt、queue job の hash）。`git fetch origin pull/3197/head` で読める。
- 予測ファイル（`player_model_predictions_v1`、評価 manifest `3dc49651…` と同じ。SHA-256 は親が照合済み）
  - Swin-L: `[local path]` — `b4f3dce2b579b74cd2f51ead7ff3ea0253072dc080c12b516ca441059588d91f`
  - ViT-L: `[local path]` — `9540299cdfea38490e5600d2ed2d08a6126f5ea25fb4d0756c172c4004a3098e`
- #2702 の報告値: Swin-L Recall@0.50 99.04%・Recall@0.75 49.00%、ViT-L 99.14%・49.93%（PT16 B=1）。

やること:
- 2ファイルを自分の worktree の outputs に複写し、SHA-256 を照合する。#2702 のファイルと worktree は読むだけで、変更しない。
- 出典（PR・commit・evidence の SHA-256・receipt の SHA-256）を記録する。
- 同じ採点器で採点し、#2702 の Recall@0.50/0.75 を再現できることを確かめる。再現できなければ、そこで止めて差を報告する。
- 単フレーム対照8条件と同じ時間診断（欠測run・再検出遅延・交差時の独立box維持・重複・BBox残差・層別）を、Co-DINO の公式閾値と score ≥0.50 で計算し、`baselines.json` と比較表に加える。公式閾値は Farah に掲示板で問い合わせ中。`stage1-evidence.json`、receipt、#3197 の adapter で決まっていれば、その根拠を記録して使う。決まっていなければ score ≥0.50 だけを出し、公式閾値の列は保留と書く。
- cluster bootstrap（判断ID `5f3d845b62f4462cbda7d1cee9764733` の規則）で比べる対照に Co-DINO の2モデルも入れられるようにする。

## 2. 同一 job の速度計測（スクリプトまで、投入しない）

前のターンの提案どおり、単フレーム対照と時系列モデルを1つの排他 job（`--resource all`）で続けて測る job を作る。

- 対象: 単フレーム対照8条件、TAQ・MeMOTR の PT16、TRT16（parity が通った場合）。Co-DINO の Swin-L・ViT-L PT16 B=1 は、#2702 の adapter を固定 commit から読み込んで呼ぶ案を Farah に相談中。いまは、#2702 のコードを変更せずに呼ぶ方法を読むだけで調べ、必要な環境・入口・見積もりを報告する。単フレーム対照は長系列（1,288フレーム）を省き、3区間の390フレームだけを測る。ほかの単フレーム対照で長系列を測っていれば、それに揃える。
- 各条件の前後に、loadavg、CPU を使っている上位プロセス、GPU のプロセス一覧を記録する。
- 他の負荷を記録した場合の扱いを先に決めて、コードにする。例: 計測中に、自分以外で CPU を一定以上使うプロセスがいれば、その条件を同じ job の中で1回だけ測り直す。それでも負荷があれば注記して残す。基準値はあなたが決め、その根拠を README に書く。
- 条件の順番を交互にするか、2巡目を入れるかを判断して決める。順番による偏り（温度・クロック）を抑えるためで、GPU 時間とのバランスで選び、その根拠を書く。
- 途中で失敗しても、条件単位で再開できるようにする。
- 合計の GPU 時間を見積もる。

## 3. Pareto と overlay の準備

- 精度（Recall@0.50・Recall@0.75・小人物 Recall）と連続区間の定常 ms/frame で Pareto frontier を計算するスクリプトを作る。速度は同一 job で測った値だけを使い、既存の96画像の表とは混ぜない。いまは単フレーム対照の既存の連続区間の値で動作を確認するだけでよい（結論には使わない）。
- 代表 clip の overlay を作るスクリプトを作る。#2636 の候補は `004/cam3` の source frame 282 前後と `028/cam3` の source frame 641 前後。参照 box、単フレーム検出、時系列モデルの native 検出と track（ID の色分け、`origin` が当該フレームの decoder 出力でない行の区別）を、連続フレームで並べる。いまは単フレーム対照の既存予測で描けることを確認する。動画か連番画像のどちらにするかは、人間が見て確かめやすいほうを選ぶ。

## 4. Tennis Scene への接続の確認（読むだけ）

`src/tennis_scene` と `src/tasks/person_tracking` の README とコードを読み、次の点を報告する。pipeline のコードは変更しない。
- 時系列モデルの native track 出力（カメラ内の ID）を、標準 pipeline の人物検出・追跡の段にどう渡せるか。
- 既存の tracker を置き換えるのか、検出だけを差し替えるのか。
- 必要な変換と、合わないところ。
- 下流の検証候補（#2636 の停止例など）。

## 受け渡し

テストを足し、pre-commit を通して commit・push する（PR はまだ作らない）。返すもの:
- HEAD とファイル一覧、テスト結果
- Co-DINO の再現結果と時間診断の表
- 同一 job の速度計測の設計（順番、負荷の扱いの基準、GPU 時間の見積もり）と、Co-DINO を呼ぶ方法の調査結果
- Pareto と overlay の確認結果
- Tennis Scene への接続の所見
- 未解決点
