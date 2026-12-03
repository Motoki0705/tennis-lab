# 明治 V6 のボール・イベント誤差伝播の予備測定

[#3283](https://github.com/Motoki0705/tennis-lab/issues/3283) は、[C13 の事前登録案](https://github.com/Motoki0705/tennis-lab/blob/39745caf77da5e6307b5a8db482d3c60c51cda54/knowledge/runs/run-i3105-error-propagation-prereg/preregistration-draft.md)の介入経路を [C14 の V6 参照](../run-i3276-meiji-v6-analytics/README.md)へつなぐ。

## 無介入の照合

リポジトリのルートで、専用 PostgreSQL 17 DB の `DATABASE_URL` と owner team の `OWNER`、データルートの `DATA_ROOT` を指定する。共有環境で PostgreSQL 依存が不足する場合は `uv.lock` と同じ版を別ディレクトリへ展開し、`PYTHONPATH` に加える。

```bash
export OUT=outputs/meiji-v6-error-propagation/control
bash knowledge/runs/run-meiji-v6-error-propagation-pilot/verify.sh
```

V6 のマニフェストが指す `multiview_scene_inputs` のネイティブ画素・採用マスク・校正済みカメラを読み、等重みで再三角測量する。全69クリップのボール配列5種を公開版の NPY SHA-256 に照合する。再計算した軌道から全ルールイベントを再生成し、根拠と来歴を含めて同じ観測に対する既存のルール出力と比較する。その軌道とイベントを用いた2つの Auto DB スコープを、C14 と同じ GT・Hybrid の準備に渡し、比較 JSON 全体、入力監査、打者参照の SHA-256 を C14 と照合する。参照の一部だけが一致した場合は検証失敗とする。
