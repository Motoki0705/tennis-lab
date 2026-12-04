# PR #3317 正式レビュー1回目の major 2件への修正指示

レビュー run `parent-3277-be61df20fc39485c8719a94fb52968e2`、対象HEAD `6946b618dd541cf940fef669bebeb6f0b979d8a1`。親は2件とも採用する。指摘の全文は `tl parent --parent 3277 merge-status --run-id parent-3277-be61df20fc39485c8719a94fb52968e2` の `review.result.major` にある。

## 1. 採否の基準を、公開 v6 SceneResult と同等な再生に限る

**指摘の要旨**
- `score` は、任意の `--baseline` 再生バンドルを比較の左辺に使える。
- 公開版との差は診断欄に出すだけで、判定には使われない。
- 合成入力では、基準の mesh mask が公開版と1行違うだけで `eligible=true` になった。

**親の方針（レビュー案とは方式が違う。理由を下に記す）**
- 比較の左辺は、引き続き同じ経路でのCPU再生バンドルにする。ただし `score` は、採点の前に基準バンドルが公開 SceneResult と同等であることを照合し、満たさなければ採点を拒否する（非0終了。レポートは書かない）。照合の内容は次のとおり。
  - root・heading・mesh の有効mask、および root の棄却理由コードの不一致がすべて0件。
  - root位置の差と heading の差（円周差）が許容幅以内。
    - 許容幅は、今回の実測（位置の最大 7.7e-5 m など）に余裕を持たせて決める。根拠を README とPR本文に書く。
    - heading 差の実測値もPR本文に出す。
  - 基準の receipt で、`source_dirty=false`、`placement_overrides` が空、入力のハッシュが公開物と一致していること。
- 候補バンドルにはこの照合を課さない。候補は公開版と違ってよい。
- レビュー案のように公開 SceneResult を直接左辺にしない理由: 公開版とCPU再生の間には浮動小数点の差がある（root位置で最大 7.7e-5 m）。これが heading P95 などに微小な差を生み、コードを変えない候補でも差が偶然一方向にそろうと「改善」と判定されうる。同等性を照合した再生を左辺にすれば、無変更の候補の差は厳密に0のまま保てる。PR本文にもこの理由を書く。

**テスト（人工データ）**
- 基準の mesh mask が公開版と1行違うと、`score` が拒否する。レビューの合成ケースを再現し、`eligible=true` にならないこと。
- 理由コードが1件違う場合、位置差か heading 差が許容幅を超える場合、基準に override か dirty がある場合も、それぞれ拒否する。
- 同等な基準なら採点が通る。

## 2. 最終testの事前登録に、候補の実効設定とcommitを結び付ける

**指摘の要旨**
- `_preregistration` は JSON の候補ID・候補SHA・採否規則・score引数を照合する。
- しかし、#3277 が求める `state.md` の事前登録commitとの対応や、候補の実効設定（override）との対応は確かめていない。
- 同じ事前登録で `temporal_weight` を変えた2回の呼び出しが、どちらも入力の読込まで進んだ。

**親の方針**
- **事前登録の置き場所**:
  - 研究記録 `knowledge/research/meiji-player-gap-heading/state.md` の見出し `## 最終testの事前登録` の下に、JSON のコードブロックを1つだけ置く。knowledge/research には Markdown しか置けないため。
  - test の操作は次の2つを受け取る。
    - `--preregistration-commit <完全SHA>`
    - `--preregistration-path <repo相対パス>`
  - 操作は、そのcommitでのファイルを `git show` で読み、JSONブロックを1つだけ取り出す。ブロックが0個または2個以上ならエラーにする。
  - 作業ツリーのファイルは使わない。未commitの事前登録は使えない。
- **JSON に必須の項目**:
  - `experiment_id`
  - 候補の完全な `commit`
  - 候補の実効 `placement_overrides`（空なら `{}`）
  - `decision_rule`
  - `evaluation_command`
- **`replay`（test）**:
  - 候補の checkout の HEAD が登録した commit と一致し、作業ツリーが clean であることを確かめる。
  - override は事前登録の値だけを使う。test で `--placement-overrides` を渡したら拒否する。
  - 基準の再生は、override 空かつ公開版と同等（上の1）。
- **`reference`（test）と `score`（test）**: 同じ事前登録（commit と内容のハッシュ）を要求する。
  - `score` は採点の前に、候補の receipt の commit・override・clean と、事前登録を照合する。
  - `score` は reference・baseline・candidate の各 receipt に記録された事前登録のハッシュが、すべて一致することも照合する。
  - 一致しなければ拒否する。
- 照合はすべて test の入力を開く前に行う。開いた後にしか確かめられない項目は、採点の結果を書き出す前に拒否する。
- 事前登録の JSON の書き方と、state.md への置き方を README に書く。

**テスト（人工データ）**
- 次の各場合に、入力を開く前（または結果を書く前）に拒否する。
  - override の差し替え（レビューの `temporal_weight` 0.05 と 0.5 のケース）
  - commit の不一致
  - 作業ツリーが dirty
  - 未commitの事前登録
  - JSONブロックが0個、または2個
  - receipt 間の事前登録ハッシュの不一致
- 正しい事前登録なら許可する。

## 共通
- 採点の定義・閾値・bootstrap は変えない。
- v6 validation で、修正後のHEADでも次を再確認し、PR本文の数値と根拠を更新する。
  - 基準と候補の差が厳密に0であること。
  - 基準が公開版との同等性の照合を通ること。
- 実データの test、GPU は使わない。
- 関連pytest、pre-commit、規約テスト（`scripts.ci_metrics.prepush`）を通してpushする。新しいHEADと検証結果を報告し、`state: "done"` で返す。
- 方針どおりに直せない点や、さらに判断が要る点があれば、`state: "needs_parent"` で返す。
