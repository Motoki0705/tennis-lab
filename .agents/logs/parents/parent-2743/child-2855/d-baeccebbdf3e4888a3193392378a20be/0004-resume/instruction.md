# #2855 ターン3: 正式maskでの再採点と、採否規則のvalidationへの適用

ターン2の結果を受け取った。親が採否規則を下書きした（下の「採否規則」）。このターンでは、#2742 の正式な幾何参照（PR #2874）でvalidationを再採点し、規則をvalidationに適用する。**testは開かない**（testのclipを読まない・指標を見ない）。PRはまだ作らない。

## 1. PR #2874 のHEADで再採点する

- PR #2874 はまだmergeされていない。HEAD `84f671cdb7655c4dc895bd57c301296905057004` を、作業branchとは別の読み取り専用checkout（例: outputs配下へ `git worktree add --detach`、または `git archive`）に展開し、`src/tennis_scene/evaluation/body_placement/` をそこから使う。作業branchにmergeしない。列とmaskの仕様は commit `08bff9311183555ade7423b68dea5984672f63fe` で固定済みと #2742 の担当から聞いている。
- `validation_metrics.py` の `heading_reference()` を、`reference_heading_rad` と `heading_score_mask` へ差し替える（clip ID・raw player ID・元frame・timestamp・body segment IDで結合）。採点は `heading_score_mask`、強い参照は `reference_heading_strong`。腰・肩別、理由コード、品質、左右交換の列は診断と層別に使う。参考: #2742 の担当によると、validation 11 clip（36,380行）の採点対象は28,483行（78.29%）。
- ターンの抽出、135°・90°以上の差の集計、急変12件の分析、heading中央値・P95を、E0・E1・E2・E4・E5で再計算する。再投影・人工破損・禁止条件・補完の対照比較はheading参照に依存しないので、ターン1・2の結果を再利用してよい（再利用したものを明記する）。
- 各clipの `heading_score_mask` と `reference_heading_rad` の配列のSHA-256（dtype・shape・行順を固定した定義も）を記録する。#2874 のmerge後、親がmerge版と一致するかを照合する。
- E6（E2+E5の複合）も比較APIでvalidationに1回通し、動作と追加未来参照（上限0.268秒）を確認する。

## 2. 採否規則（親の下書き）

共通: 採点frame・採点点は全構成で共通に固定する。差とbootstrapはclip単位（区間単位の指標は区間単位）のペア付き1万回、95%区間。基準はE0。

**A（E1・E2）**
- 比較設定: A1 2 Hz・beta 0.7、A2 0.15秒・1×10⁻⁶ s⁴。
- 非劣性（全て満たす）: heading中央値の増分 ≤0.5°、P95の増分 ≤1°。固定点再投影P95の増分 ≤1 px。ターンのピーク絶対時刻差P95の増分 ≤1 native frame。振幅比P10の低下 ≤0.10。ターンの欠測・新たな逆向きターン・共通採点点の欠測の増分 0件。追加未来参照はA1 0秒、A2 ≤0.067秒。
- 主指標の改善（少なくとも1つ。95%区間が改善側にあり0を含まない）: 強い参照との差135°以上のframe数の減少、またはheading P95の減少。
- 角加速度・jerk、急変のピーク、人工スパイクの抑制は副指標として報告し、採否には使わない。
- E1とE2がともに満たす場合は、主指標の改善が大きい方。

**B（E3）**: testではE3を省略する。理由は、validationで「急変前に一致し、参照に反して135°以上の差が続く」例が0件だったこと（正式maskで再確認し、件数が変わったら報告する）。

**C（E4・E5）**
- 比較設定: 欠落上限 round(0.20×fps) frame、C2 片側3 frame・kernel 0.08秒。
- 禁止条件（全て0件）: 実データの補完区間でのv5誤ID・退出proxy・区間境界の違反、人工の禁止ケースの復元frame、上限を超える欠落の補完frame。
- coverage: mesh可用率の増分の95%区間の下限 >0。
- 同じframeでの非悪化: 補完した身体と棄却候補の身体のペア差（補完−棄却候補）で、胴体最大残差と固定点P95の両方とも、区間bootstrap 95%区間の上限 ≤ +1 px。棄却候補がないframe（関節支持不足）は件数を別に報告する。
- 補完以外のframeは変わらないこと（共通点での非劣性はAと同じ上限）。追加未来参照はC1 ≤0.201秒、C2 ≤0.251秒。
- C2とC1の選択: 人工の全状態欠落6・12 frameで、root P95がC1より各10%以上小さく、境界の速度変化P95の増分 ≤0.10 m/s ならC2、そうでなければC1。
- 補完frameの出所は `interpolated` とし、mesh gate相当の残差を根拠として記録する。表示してよいかは比較動画で人間が判断する。

**E6と2×2**: E0、E2、E5、E6（E2+E5）の4セル。Aが現行維持でも相互作用を見るためE6を評価する。

規則の数値や定義に、validationの結果から見て不合理な点（例: 分母が小さすぎて区間が意味を持たない）があれば、変更案と理由を返す。親が採否を判断する。

## 3. validation記録の更新

`validation-record-draft.json` を上の規則・設定・構成（E0、E1、E2、E4、E5、E6。E3は省略理由つき）・評価コードのSHA-256・#2874 HEADとmask契約・配列ハッシュに合わせて更新する。比較CLIのtest起動条件を満たす形にする（ただしtestは起動しない）。

## 返すもの

正式maskでのvalidation比較表（ターン1の表と同じ列。暫定maskとの差も）、規則を各構成に当てはめた結果（各条件の値と95%区間、合否）、更新したvalidation記録JSONのパスとSHA-256、配列ハッシュの一覧のパス、規則への変更案（あれば）、実行記録。
