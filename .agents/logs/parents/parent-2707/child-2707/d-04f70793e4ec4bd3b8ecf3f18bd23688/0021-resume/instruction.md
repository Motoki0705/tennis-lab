# #2707 primary: 正式レビューの major 2件への対処（PR #3291）

PR の作成をありがとう。正式レビュー（round 1、HEAD `7054a258`）の結果は major だった。レビュアーは、保存データから8条件の採点と bootstrap、標準追跡の ID 集計、速度の Pareto を再現した。そのうえで、次の2件を指摘した。親は両方とも採用する。

## major 1: 代表区間で Tennis Scene への接続を試していない

指摘の内容:
- Issue の C 節は「既存の実験用 adapter を再利用して、代表 clip で接続と可視化を試す」ことを求めている。
- `TENNIS_SCENE.md` は配線を説明しているだけで、`render_overlay.py` は保存済みの 2D 出力を描くだけ。時系列の出力を `person_detections` v2 や `person_tracks` v7 として既存の後段が受け付けた、という実行の証拠が無い。
- 参照先の `run-multiview-pose-meiji-20261124/replay.py` の import 先は、今の HEAD に存在しない。

**親の判断**: 4視点から 3D までは見送ったまま、**代表1視点の接続を実際に行う**（受入条件を変えて試行まで見送ることはしない）。範囲は次のとおり。
- **対象**:
  - clip・camera は `028/cam3`（#2636 の交差 f641 を含む）。時間があれば `004/cam3`（f282）も加える。
  - モデルは TAQ PT16 の標準 stride 1。時系列の中で最良なので選ぶ。MeMOTR は、全 query でも Recall@0.50 が 43% なので接続しないと書く。
  - 保存済みの stride 1 sidecar を入力にする。推論はやり直さない。
- **経路 (i) 検出だけを置き換える**: TAQ の decoder 行（公式閾値）を `person_detections` v2 に変換する。そこから、既存の ViTPose・CLIP の特徴計算、既存の CPU tracker（StrongSORT++[local path]）を通して、`person_tracks` v7 を得る。
- **経路 (ii) 検出と追跡を置き換える**: native ID を `person_tracks` v7 に変換する。`TrackEvidence` の pose と外観は、観測 box から計算する。
- **後段への接続**: 両経路の成果物を、既存の codec・契約の検査に通す。そのうえで、1視点で動く範囲の後段を通す。少なくとも、コート上の選手選別に保存済みの校正・設定を使う。
- **記録すること**:
  - 受け付けたかどうか
  - track 数と選別後に残った選手
  - f641 の前後で、独立 box と ID がどう変わったか
  - 標準経路（#2363 の同じ clip・camera）との比較 overlay
  - hash
- **adapter の置き場所と実装**: adapter は、この run のディレクトリ（または既存の実験用の置き場所）に置く。標準経路のコードと既定の recipe は変えない。今の HEAD に無い import に頼らず、今のモジュールを使う。古い run の `replay.py` は書き換えない。
- **GPU**: ViTPose・CLIP の特徴に GPU が必要なら、queue に短い job（`--resource half`、名前は `i2707-`、30分以内）で投入し、`PARENT_RESULT` の `wait` で宣言する。
- **adapter だけでは接続できない場合**: 標準経路のコードを変えないと接続できないと分かったら、そこで止める。止めた段・理由・必要な変更を記録し、「接続不可（理由）」として結論にする。
- **更新する記録**: `TENNIS_SCENE.md` と `RESULTS.md` を、実行の証拠で書き直す。PR 本文の「3D 置換の見送り」の節には、1視点の接続を実施したことを加える。

## major 2: 標準追跡の再採点に、外部 commit の取得が要る

指摘の内容: `score_standard_tracks.py` は、#2460 の commit `61fef16091952b5c0df06f89b32603656a29a745` にある `cpu-upstream.csv` を、`git show` で必須の入力として読んでいる。この commit は、main からも PR の HEAD からも辿れない。ブランチ `codex/parent-1739-issue-2460-primary` にしか無く、その PR #2471 は閉じられている。main と対象の PR だけを取得した環境では、採点の前に止まる。

**親の判断**: 必要な行を run に固定して持たせる。
- 共通6 clip・4 camera・4成分（96行）だけを、この run の CSV として保存する。元の blob の SHA-256、抽出の規則、元の commit とパスを記録する。
- `score_standard_tracks.py` は、この固定 CSV を明示的な入力として読むようにする。元の commit が取れる環境では、抽出の結果が一致することを確認するオプションを残してよい。
- README の手順を、main と PR だけで再採点できる形に直す。直した手順で再採点し、保存済みの JSON とバイト単位で一致することを確かめる。

## 共通

- 各指摘には、回帰テストか再現の確認を付ける。
- 対象テスト、pre-commit、push 前の規約検証を通し、commit・push する。
- PR 本文を更新する。

## 返すもの

- 各指摘への対処と、その証拠（commit、テスト、再採点の一致、接続の実行結果）
- HEAD と CI
- 未解決点

GPU job を投入した場合は、job ID を `wait` で宣言して終了してよい。
