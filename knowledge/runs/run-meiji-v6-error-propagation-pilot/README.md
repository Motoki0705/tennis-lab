# 明治 V6 のボール・イベント誤差伝播の予備測定

[#3283](https://github.com/Motoki0705/tennis-lab/issues/3283) は、[C13 の事前登録案](https://github.com/Motoki0705/tennis-lab/blob/39745caf77da5e6307b5a8db482d3c60c51cda54/knowledge/runs/run-i3105-error-propagation-prereg/preregistration-draft.md)の介入経路を [C14 の V6 参照](../run-i3276-meiji-v6-analytics/README.md)へつなぐ。

## 無介入の照合

リポジトリのルートで、専用 PostgreSQL 17 DB の `DATABASE_URL` と owner team の `OWNER`、データルートの `DATA_ROOT` を指定する。共有環境で PostgreSQL 依存が不足する場合は `uv.lock` と同じ版を別ディレクトリへ展開し、`PYTHONPATH` に加える。

```bash
export OUT=outputs/meiji-v6-error-propagation/control
bash knowledge/runs/run-meiji-v6-error-propagation-pilot/verify.sh
```

V6 のマニフェストが指す `multiview_scene_inputs` のネイティブ画素・採用マスク・校正済みカメラを読み、等重みで再三角測量する。全69クリップのボール配列5種を公開版の NPY SHA-256 に照合する。再計算した軌道から全ルールイベントを再生成し、根拠と来歴を含めて同じ観測に対する既存のルール出力と比較する。その軌道とイベントを用いた2つの Auto DB スコープを、C14 と同じ GT・Hybrid の準備に渡し、比較 JSON 全体、入力監査、打者参照の SHA-256 を C14 と照合する。参照の一部だけが一致した場合は検証失敗とする。

## 予備測定

[事前に固定した条件と実行方法](conditions.md)を使う。B 軸は、V6 の採用済み2D観測や有効3Dを変え、V3 イベント検出を再実行する。元の2Dには外部注釈の推定・補間・候補支持も含まれる。2Dから3Dへの変化は固定校正への相対差である。E 軸は採用済みの注釈から時刻と粗分類だけを入力とし、移動先の球・人物観測からルールの根拠を計算する。注釈分布を使った E 対照を、V3 の検出イベントを使う C14 と区別して参照する。

PostgreSQL は介入ごとに異なる ingest と metric snapshot を保存する。C5 が使う指標・subject・filter・ビンのキーで照合し、共通セルの値、上下限、分母、固定した対照セルでの算出可能率、片側専用セルを集計する。

```bash
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
.venv/bin/python -B knowledge/runs/run-meiji-v6-error-propagation-pilot/summarize.py \
  --control "$CONTROL" --pilot "$OUT" --out "$OUT/decision-material.csv"
```

確認材料の CSV の V6 値と V5→V6 差は C14 の全69本。セルの値の範囲、分母の範囲、算出可能セル数と総数を載せる。各指標の非層別チームセルが存在するときは、A/B の値または上下限と分母を併記する。V5→V6 は同じセルで値があるものの差、分母の差、C14 の算出可能率の差を示す。率の参照値とリリース間のセル差は 0–1 の比率。予備測定の同セルの率差は百分率ポイント。

予備測定の各 JSON 配列には、セル間での値の最大絶対差、上下限の最大絶対差、分母の最大絶対差、値を比較できたセル数、対照セルを分母とする算出可能率の差（pp）、対照セル数、推定種別が変わったセル数、失われたキー数、増えたキー数を順に記す。各要素は seed 間の最小値・最大値。介入条件の最後の要素に同水準の seed 同士の値の最大絶対差を記す。比較可能な組が無い欄は `null`。許容誤差、必要 coverage、誤確定率の上限は人間との合意欄として空欄にする。幾何量と帰属の連続量・分類の許容値については、指標表とは別に C13 に記載された母集団ごとの採点可能性を確認する。
