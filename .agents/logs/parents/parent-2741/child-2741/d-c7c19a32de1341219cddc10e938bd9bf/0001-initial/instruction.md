# #2741 eval: 4view・4fold LOCOの評価基盤と幾何の来歴監査

Issue本文の「データ・評価契約」のうち、校正・LOCOの漏洩対策と指標の計算基盤を `src/tennis_scene/evaluation/ball3d` へ実装し、ready PRを作る。

## 実装すること

1. 既存の全view＋3LOVO（旧3view bundle）を、4view＋4fold LOCOへ明示的に対応させる。1台を外して残り3台で再構築し、外したcameraへ再投影して採点する。旧3viewの結果を4viewへ読み替えない。入出力分離・hash照合・masked採点は再利用する。
2. 方式間で共通のcamera/side/court幾何を固定し、方式ごとに校正を変えない。原則として球ラベルを使わないcourt/player由来の幾何にする。除外cameraの球情報（evidence・観測・参照）は候補選択・補間・bootstrap alignment・共有side・event処理のどこにも渡さない。除外cameraのcourt由来の静的校正を採点の投影に使うことは区別して許可する。
3. 隔離テスト: heldout cameraの球データを入れ替えても、method入力と出力が変わらないことを確かめる。
4. 指標: 本文の指標表に従う。2DのPrecision/Recall/F1（位置一致つき）、出力率、元誤検出→正解の回復率、正しいraw観測の誤棄却率、正解→誤位置の改悪率、recall@1/@8（oracleは採点専用）、gross error率と単発/連続の内訳、LOCOのmedian/p90/p95・coverage・固定分母Sのfailure rate（本文の式）、共通・回復・喪失点の件数と誤差、shot/bounce/netの±3frame窓とイベントから離れた区間の別集計、clip単位のpaired bootstrap。一致幅は既存 `BallDetectionMetrics` の画素距離規約を確認して事前に固定し、元画像単位で記録する。gross errorはFHD相当20px（対角長比で換算）、10/20/40px相当の感度も同じ予測から出す。空集合はN/A。
5. 参照: 外部ボールJSONを「外部2D参照」として扱い、status（observed主、estimated/candidate_supported/interpolatedは由来別、approved allは互換用）で層別する。未知・未レビュー・遮蔽を確認済み不在へ変換しない。data担当が後で作るAI目視監査subsetのラベルを別の参照として差し込める入口を用意する（形式は親と調整。最低限 clip/camera/frame ごとの可視状態と中心座標）。イベントGT（multiview-v4/v5）は採点専用。
6. 採点の入力はprimary担当の新schemaに依存しない共通形にする（camera/frameごとの選択2D点・observed・confidence、raw top1座標・有効、任意で候補列）。primaryの未マージbranchに依存しない。下流イベントのevent-level P/R/F1（固定 `event_detection.method=rule`）は既存のイベント評価を再利用できるか調べ、後段の実験で使う入口と手順を報告する。

## 来歴監査（PRと最終報告に記す）

- `camera_alignment`（設定に `evidence: ball` がある）、#2241の共有向き・共有コート・drift、[外部ボール反映](knowledge/runs/run-meiji-external-ball-20261124/README.md)の55clip（既存alignment）と14clip（保存校正＋共有の半回転）が、球情報（外部JSON・検出器の球）を使ったかを確かめる。
- 除外viewの球が使われていないと証明できないcacheはLOCO主評価に使わない。代わりに球ラベルを使わない共通幾何を作れるか、その手順と、LOCO主評価で使えるclip数・使えない理由を出す。
- 全69clip中の実行可能数と失敗理由を共通に報告できるようにし、校正不成立のclipを黙って除外しない。

## 受け渡し

ローカル検証とpre-commitを通してpushし、ready PR（`Refs #2741`）の番号・完全なHEAD・検証結果と来歴監査の結論を報告して、PR CI完了前に `state: "done"` を返す。共通幾何の作成に長時間のCPU処理が要る場合は `parent.local_jobs start` で起動して `kind: "local"` で待機を宣言してよい。

## #2741 の分担（同時に3担当が動く）

#2741（issue:standalone、正式な子なし）を3担当で並行に進める。担当外の作業は重複させず、必要な前提は親へ返す。

| 担当 | 範囲 |
|---|---|
| primary | 観測選択strategy（current/wasb/tracklet_dp、K=1/8、方向転換遷移on/off）をtennis_sceneへ実装するPR |
| eval | 4view・4fold LOCOと指標の評価基盤、校正・共有向きの来歴監査のPR |
| data | Meiji-4cam全69clip×4camの検出証拠（GPU）とcurrent再生、注釈・split・検出器学習データの来歴監査、AI目視監査subset |

主要7条件の比較実験・val探索・test評価・動画・最終knowledge記録は後段で別に依頼する。いずれの担当も本番既定（`ball_points.method` 等）を切り替えない。PRは日本語で、#2741を閉じず `Refs #2741` とする。

人間の合意（2026-11-29）: 外部ボールJSONは別AIツール製で独立の人手正解ではないため「外部2D参照」と表記し、予測比較の前に固定規則で選んだval/testのcamera-frameをAI目視で確かめた独立監査subsetでも主な結論を確認する。監査の目視には比較方式（C/W/G）の出力を見せない。
