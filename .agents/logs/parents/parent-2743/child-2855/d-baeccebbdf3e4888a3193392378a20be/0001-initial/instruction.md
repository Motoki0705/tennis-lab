# #2855 ターン1（計画）: validationでの比較と、閾値・validation記録の案

Issue #2855 の本文と、親 #2743 の「全体方針・合意事項」を読む。合意の要点: 手動注釈を作らない（注釈なしの指標で評価し、限界を明記する）。採否の閾値はvalidationで決めて親Issueへ記録してからtestを開く。採用構成を本番表示へつなぐ前に、人間がraw・refinedの比較動画を確認する。主指標に改善がない方式は不採用の結論で完了してよい。

このターンは計画と、validationだけの計測。**testは開かない**（testのclipを読み込まない・指標を見ない）。PRはまだ作らない。

## 使えるもの
- 後段処理と比較CLI: main にmerge済みの `src/tennis_scene/player_motion_refinement/`（#2850、PR #2867）。READMEに実行方法とvalidation記録によるtestの起動条件がある。
- D0の記録: branch `codex/parent-2743-issue-2852-primary`（PR #2865、merge待ち）の `knowledge/runs/run-i2743-player-motion-d0/`。評価manifest（SHA-256 `6cd26882b242cdce2a3473e3261e6b52736b0e0083f530c6a9a7aa42cb4a2609`）、人工破損の窓、表示経路の追診（Blender既定の頂点補間による身体の潰れ）。
- #2742 の評価部品: main にmerge済みの `src/tennis_scene/evaluation/body_placement/`（PR #2823、replay・stage trace・幾何参照headingの基本列）。#2742 の子 #2871（PR #2874、未merge）が、後段向けの列（rad・2π周期・SMPL正面基準の `reference_heading_rad`、腰・肩別、理由コード、品質列、左右取り違えのフラグ、結合キー）と採点mask `heading_score_mask` を確定させる予定。**未mergeのコードには依存しない**。#2823 の基本列で計測し、#2871 のmerge後に列とmaskを差し替える箇所を1か所にまとめる設計にする。

## やること
1. validation 11 clipで E0・E1・E2・E4・E5 を比較CLIで実行する（CPU、`parent.local_jobs start`）。A2の窓（0.15・0.30秒）×強度3候補と、A1・C2の設定候補も比較する。
2. 注釈なしの主指標を出す: 幾何参照が強く支持するframeでの最終headingとの円周差（中央値・P95、処理前後の増減）、幾何参照が強く支持するターンへの追従（ピーク時刻差・振幅比）、固定採点点の再投影残差、物理dtの角加速度・jerk（静止・緩動作とターン区間を分ける）、mesh可用率・連続消失長、人工破損の復元一致度、禁止条件（誤ID接続・実退出・区間越しの補完）の件数、追加の未来参照量と計算時間。clip単位のbootstrapで不確かさを付ける。
3. 採否の閾値と、各方式の設定を選ぶ規則の**案**を作る（例: 幾何参照との差のP95の許容増分、ターン振幅比の下限、再投影P95の許容増分、禁止条件は0件、未来参照の上限）。根拠となるvalidationの数値を添える。比較CLIのvalidation記録（JSON）の下書きも作る。確定と親Issueへの記録は親が行う。
4. E3（B1、後段の誤反転判定）: validationで、幾何参照に照らして残る誤反転候補（急変候補12件を含む）の件数と内容を出し、B1を比較する価値があるかの根拠を示す（B1は現在保留）。
5. E6と2×2の構成案と、省略する条件があればその根拠。
6. 比較動画の計画: 元FPSで、同期4視点とraw・refinedの3Dを並べ、player ID・元frame・補完状態を表示する。対象の区間（改善例・悪化例・ターン・補完区間・Blender潰れの例）、作り方（既存のrenderer・Blender exportをどう使うか。renderer・exportの改修は #2855 の対象外）、所要時間、GPUの要否（必要ならtraining queue経由）。

## 返すもの
上の1〜6の結果と案、validationの比較表（構成×指標）、計測の実行記録（ローカルジョブID・処理時間・入力のSHA-256）、#2871 のmerge後に差し替える箇所、未確定の点。
