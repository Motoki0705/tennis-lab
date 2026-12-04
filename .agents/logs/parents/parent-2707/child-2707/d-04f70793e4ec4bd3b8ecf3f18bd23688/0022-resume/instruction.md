# #2707 primary: 接続 job の反映、main の取り込み、push

major 2 の固定 CSV と、元の commit を含まない環境での一致確認をありがとう。前のターンは、queue を待つ間に自動再開の上限で止まった。接続 job `0-8203733681916460257_…_i2707-tennis-scene-connection-v1.job` は `done` で終わっている。ログによると、両区間（`028/cam3` 1,288フレーム、`004/cam3` 586フレーム）で、ViTPose、CLIP、person_tracking、decoder-retracked、native-ids、overlay の各段が完了した。`connection_sha256` は、028 が `d6c13ab3…`、004 が `571903e2…`。

## やること

1. **接続の結果を確認して記録する**（major 1）。
   - 両経路の成果物が、既存の codec と契約の検査、選手選別、選別後の pose 出力に受け付けられたか。
   - track 数と、選別後に残った選手。
   - 交差（028 f641、004 f282）の前後で、独立 box と ID がどう変わったか。標準経路（#2363）と比べる。
   - overlay を目で確認する。
   - receipt と hash を照合する。
   - `TENNIS_SCENE.md`、`RESULTS.md`、evidence JSON を、実行の証拠で書き直す。受け付けられなかった段があれば、その段と理由を「接続不可」として書く。
2. **最新の main を取り込む**。12/03 に main で、knowledge ノードの番号が重複する事故があった（#3310 と #3320）。PR #3291 は `knowledge/nodes/player_detection/000013-…` を追加し、`.sequence` を 12→13 に変える。
   - merge の後に `kg_validate.py --check-summary --base-ref origin/main` を実行する。
   - 番号が重複していたら、この PR の側を次の番号へ振り直す。
3. 対象テスト、pre-commit、push 前の規約検証を通して push する。同じ HEAD の CPU CI を起動する。
4. **PR 本文を更新する**。
   - major 1: 1視点の接続を実施したことと、その結果。
   - major 2: 固定 CSV で再現できるようにしたこと。
   - 4視点から 3D までは、引き続き実施していないこと。

## 返すもの

- 各 major への対処と証拠（commit、テスト、一致の確認、接続の結果）
- main を取り込んだ後の kg_validate の結果
- push した HEAD と CI
- 未解決点
