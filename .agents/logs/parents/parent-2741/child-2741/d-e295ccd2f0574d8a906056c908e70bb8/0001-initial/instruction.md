# #2741 primary: 観測選択strategyの実装

Issue本文の「tennis_sceneへの拡張設計」1〜3節を実装し、ready PRを作る。

## 実装すること

1. `BallPointsModule` の観測選択をstrategyとして分離する。設定は `ball_points.method=current|wasb|tracklet_dp`、`max_candidates=1|8`、tracklet_dpの明示的な方向転換遷移のon/off（G8-cont用）。設定の正本はHydra。既定は `current`。
2. `smooth_2d_trajectory` の採否判定と座標補正を分け、新方式に共通のcoordinate-only LOESSを適用できるようにする。`current` は元実装とmask・座標・診断が一致することをテストで固定する。
3. 新方式は保存済みのgate前evidenceから始める。旧gate・consensusを重ね掛けしない。gate済みのゼロ座標や無効slotを候補にしない。K=1とK=8の先頭候補はraw argmaxの座標・scoreで統一する。NMS先頭とargmaxの一致を監査し、異なる場合は `argmax/local_peak` の出自を明示する。argmaxは保存heatmapを既存decoderで復号する（W−1/H−1変換とsubpixel decoderを再利用）。
4. WASB着想の局所ゲート、tracklet＋DAG/DPは本文の仕様どおり。null状態・最大欠測長・再捕捉・開始/終了cost、探索上限（K≤8、軌道片数・遷移数・欠測長）、pruning規則と脱落件数の診断を持つ。GTイベント・GT位置・注釈の欠測maskを入力にしない。
5. 出力は1 camera/frameに高々1点を維持し、raw top1、選択candidate index/rank、採用・棄却・再選択、理由、平滑化前後座標を保存する。confidenceは実際に選んだ候補の元score。補間・推定は別フィールドに置き、`observed` へ昇格させない。`source_observed/accepted/rejected` の分割規則を変える場合はschema versionを明示的に上げる。
6. `ComponentNode`、assembler、IO schema、artifact codec、設定identityへ登録する。runnerに方式別の分岐を足さない。

探索するパラメータ（閾値・時間窓・cost等）は設定で変えられるようにし、初期値には根拠を書く。val探索（各方式最大6組）は後段で行うので、このPRでは行わない。

## テスト

[tests README](tests/README.md#テスト作成方針) に沿って設計する。少なくとも次の不具合を検出できること: currentの非等価、K=1/8で先頭候補が食い違う、ゼロ埋め・無効slotの候補化、補間点のobserved昇格、探索上限の不履行、長い欠損を越えた強制接続、方向転換遷移の切替が効かない。単発spike、別物体への連続張り付き、バウンドでの真の方向転換を含む合成系列を使う。

実データでは、ball_detectionを実行済みの既存store（Meiji 3camや公開sample clip等）を探して、currentの等価性と新方式が完走することを確かめる。見つからなければ1clip分だけtraining queue（`--resource half`、worktreeのcwdからadd、`TRAINING_QUEUE_DIR` はメインcheckoutの `.training_queue/`、データ・出力は絶対パス）で検出してよい。queue workerは起動しない。Meiji-4cam全体の検出はdata担当が行う。

## 受け渡し

ローカル検証とpre-commitを通してpushし、ready PR（`Refs #2741`）の番号・完全なHEAD・検証結果を報告して、PR CI完了前に `state: "done"` を返す。

## #2741 の分担（同時に3担当が動く）

#2741（issue:standalone、正式な子なし）を3担当で並行に進める。担当外の作業は重複させず、必要な前提は親へ返す。

| 担当 | 範囲 |
|---|---|
| primary | 観測選択strategy（current/wasb/tracklet_dp、K=1/8、方向転換遷移on/off）をtennis_sceneへ実装するPR |
| eval | 4view・4fold LOCOと指標の評価基盤、校正・共有向きの来歴監査のPR |
| data | Meiji-4cam全69clip×4camの検出証拠（GPU）とcurrent再生、注釈・split・検出器学習データの来歴監査、AI目視監査subset |

主要7条件の比較実験・val探索・test評価・動画・最終knowledge記録は後段で別に依頼する。いずれの担当も本番既定（`ball_points.method` 等）を切り替えない。PRは日本語で、#2741を閉じず `Refs #2741` とする。

人間の合意（2026-11-29）: 外部ボールJSONは別AIツール製で独立の人手正解ではないため「外部2D参照」と表記し、予測比較の前に固定規則で選んだval/testのcamera-frameをAI目視で確かめた独立監査subsetでも主な結論を確認する。監査の目視には比較方式（C/W/G）の出力を見せない。
