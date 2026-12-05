# コート上の3D表示の部品

React Three Fiber（three.js）で、試合のデータをコートの3Dに描く部品。分析画面（#3538）に組み込む前に、合成データの確認ページ `/dev/viz` で見た目と操作を確かめる。

| 場所 | 内容 |
|---|---|
| `src/components/viz3d/*-view.tsx` | 画面に置く部品。props・凡例・件数・選択・2Dの代替図を持ち、three.jsを含まない |
| `src/components/viz3d/scenes/`, `three/` | 3Dの描画。`next/dynamic`（`ssr: false`）で、部品が表示されるときだけ読み込む |
| `src/components/viz3d/fallback/` | WebGLが使えないときの2Dの図（同じpropsから描く） |
| `src/components/viz3d/lab/`, `src/app/dev/viz/` | 確認ページ |
| `src/lib/viz3d/` | 型・検査・カメラ・密度・骨格などの純粋な計算（単体テスト `tests/viz3d.test.ts`） |
| `src/lib/viz3d/adapters.ts` | APIの行を部品のpropsへ変換する唯一の場所。部品の型（ペアは `side.ts` の `CourtSide`）はAPIの型を参照しない |
| `src/lib/viz3d/synthetic/` | 確認ページとテスト用の合成データ（デモの試合 `demo-001` から作る） |

## 部品

| 部品 | 描くもの | 主なprops |
|---|---|---|
| `CourtView` | コート・ネット・座標軸 | `showAxes` |
| `TrajectoryView` | 打球の軌道（`[t, x, y, z]` の点列）と着地。多数を重ね、色の組ごとに表示を切り替え、1本を強調する | `items: TrajectoryItem[]`, `categories`, `missing`, `limit`, `onOpenPoint` |
| `ServeView` | サーブの軌道。デュース/アド×得点/失点の4枠（カメラを共有）か、重ねて表示 | `serves: ServeItem[]`, `serverSide`, `limit`, `onOpenPoint` |
| `PositionView` | 選手の位置の点と密度。比較する組ごとの枠で、密度の目盛りを共有する。2Dの代替図も同じ表示切り替えと凡例に従う | `samples: PositionSample[]`, `groups`, `missing`（表示中の局面の分）, `sideLabels`, `limit` |
| `PoseView` | 関節の骨格（COCO17、またはSMPLの22・24関節。メッシュなし）と時刻スライダー、打点の時刻幅、品質の理由。並べる/重ねる | `sequences: PoseSequence[]`, `ghostTimes` |

座標系は [coords.ts](../../lib/viz3d/coords.ts) の定義（APIの `court_pair_a_negative_y`）に従う。部品はエンドの入れ替えも、統計も計算しない。

### 値と件数の扱い

- 描けないものは描かずに数える。点列の誤り（`trajectoryProblem`・`poseProblem`）、データ側の欠測（`missing`）、描画上限の超過、絞り込みで隠したものを、部品の下の件数に分けて示す。部品の呼び出し側の誤り（idの重複・未知の色の組）は例外にする。
- 推定の着地・位置は輪、観測は塗りで描き、色だけに頼らない。観測か推定かをデータが示さない位置（APIの `quality.observed: null`。`positionQuality` で変換）は「不明」として灰色の中心つきの輪で描き、凡例で数える。勝敗が未確定の打球は灰色の破線で、得点・失点に入れない。
- 1回に描く量には上限があり、超えた分は「表示の上限を超えた」と数える。

  | 部品 | 上限 |
  |---|---|
  | 打球・サーブ（4枠・重ねるの両方） | 既定300本、最大1000本。1本の点は120まで（超えると描けないものとして数える）。曲線の細分化は全体で約6万点までに抑える（`subdivisionsFor`） |
  | 位置 | 既定2000点、最大5000点 |
  | 骨格 | 4本まで。残像は3時刻まで。1本のフレームとボールの点は900まで |
- 選んだ項目は `PointLink`（ポイントのidと映像の有無）を持つ。映像があれば「このポイントの映像を見る」、なければ「このポイントを開く」と映像がないことを示し、`onOpenPoint(pointId)` を呼ぶ。

### 共通の枠（`VizFrame`）

- WebGLを確かめてから3Dを読み込む。使えない・読み込みに失敗した・描画が止まった場合は、理由を書いて2Dの図に切り替える。どの部品も代替図を必須の引数に持つ。
- 画面外では描画を止める（`frameloop` を `never`）。画面内でも、カメラや表示が変わったときだけ描く（`demand`）。画素密度は2倍まで。
- 視点のボタン（A側の後ろ・B側の後ろ・真上・横）は、枠の縦横比に合わせてコート全体が収まる距離を計算する。OSの「視差効果を減らす」が有効なら、視点は移動の動きなしに切り替わり、姿勢の再生は自動で始めない（再生は常に利用者の操作で始まる）。
- タッチ端末では「3Dを動かす」を押すまでページのスクロールを優先する。マウスのホイールでの拡大は、図をクリックしてから有効になる。
- 打球は、本数に応じて曲線の細かさ・太さ・不透明度を下げる（`trajectory-layer.tsx`）。
- 骨格を並べるときは、各枠のカメラがその選手の腰の位置へ移り、反対のエンドの選手には半周回る（`PanelView`）。重ねるときは、腰の中点と向きを1本目にそろえる（`alignTo`）。既定の視点の範囲は、全員の腰の動きを含む。
- 「4秒回して計測」は、計測を始めた後の最初のフレームから数える（`FrameMeter`）。描画が止まっていた時間は含めない。

## 性能

確認ページの「4秒回して計測」で、カメラを1周させたときのフレーム間隔を測る。`npm run test:e2e` は同じ計測を `test-results/**/{pc,sp}-viz-perf.json` に書く。

GPUのないCI相当の環境（Chromium + SwiftShader、ソフトウェア描画）で、2026-12-06に測った値。spは390px・CPUを4倍遅くした条件。

| 部品 | 描画呼び出し | 三角形 | 初回描画 pc / sp | 回転中 pc / sp |
|---|---|---|---|---|
| 軌道100本 | 18 | 53,850 | 537 / 869 ms | 16 / 15 fps |
| サーブ4枠 | 62 | 12,260 | 184 / 488 ms | 32 / 38 fps |
| 位置（点と密度、2枠） | 34 | 4,920 | 179 / 704 ms | 47 / 40 fps |
| 骨格2人（COCO17） | 18 | 8,336 | 443 / 474 ms | 58 / 54 fps |

軌道100本の回転中、メインスレッドの処理は1フレーム2 ms未満で、残りはSwiftShaderのラスタライズ待ちだった（CPUプロファイル）。SwiftShaderの時間は描く画素の数でほぼ決まり、CPUを遅くする設定は効かないため、画面の小さいspがpcより速い部品もある。実機のスマートフォンでは、まだ測っていない。

## 確認ページ `/dev/viz`

デモ版のビルド（`TENNIS_WEB_DATA_SOURCE=demo`）だけで開き、`api` のビルドでは404を返す（`src/lib/data/dev-pages.ts`）。認証が必要な構成では、ほかのページと同じく承認済みのアカウントだけが開ける。`noindex` を付ける。

## 契約との対応

| 部品の型 | 元のデータ |
|---|---|
| `TrajectoryItem` | `ShotTrajectory`（#3590、PR #3626）。`adapters.ts` に型の写しがある |
| `ServeItem` | `ServeAnalysisRow`（#3610、PR #3632）の `serveSide`・`pointOutcome`・`serveNumber`・`landing`・`trajectory` |
| `PositionSample` | `PlayerPosition`（#3611、PR #3631）。局面のidは `PositionPhase` と同じ |
| `PoseSequence` | まだAPIがない。打球の姿勢の研究（#3612）の形に合わせる。関節はCOCO17（主）、時刻は打点を0とした秒、打点の時刻幅 `contactWindow`、品質の理由 `qualityNotes`（表示はそのまま）。SMPLの関節の並びは `src/utils/schema/player.py` の `SMPLH_BODY_JOINT_NAMES`（テストで固定） |
