# E001 の再現

V6 の全試合を推定し、train の47点を集計する。固定入力と評価条件は [baseline](../../../knowledge/research/match-sequence-confirmation/baseline.md) に従う。参照 v2 と C16 候補をパスで指定する。依存は同版を共有 venv の外へ展開し、`PYTHONPATH` から読み込む。

```bash
export PYTHONPATH="$PWD:$analytics_overlay"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0
out=outputs/e001
reference=data/tennis_multiview/processed/meiji_4cam/point_outcome_gt/terminal_cause_gt.v2.json

# 起点の 12d0555a8d5ba5331f6a9d0330149078a5346954 で実行する。
.venv/bin/python -m scripts.analysis.point_confirmation.baseline \
  --players "$c16_candidates" --reference "$reference" \
  --published-metrics "$published_metrics" --output "$out"

# 診断コードのコミットで実行する。
.venv/bin/python -m scripts.analysis.point_confirmation.run \
  --players "$c16_candidates" --reference "$reference" --output "$out"
.venv/bin/python -m scripts.analysis.point_confirmation.run \
  --players "$c16_candidates" --reference "$reference" --output "$out" --collect
```

起点での再計測には、このディレクトリを未コミットの状態で置く。 `published_metrics` は baseline の SHA-256 を持つ `metrics-1.json` または `metrics-2.json`。評価入口は固定版の `sequence.confirmation evaluate --split train`。評価器がプロセス間転送に使う一時データは専用の RAM ファイルシステムに置く。保存結果は train の投影だけとする。長時間の実行は CPU の独立ローカルジョブに投入する。

診断は条件とモードごとに別プロセスを使う。個別の計測は `--case` と `--terminal-mode` で選べる。 `--collect` は全条件の実行コミット・観測と C16 のハッシュ・DP の採点を確認し、評価入口の `compare` を呼ぶ。棄却付きマスクだけを再計測する場合は新しい出力先に `baseline-train.json` を置き、`--case B-control` で計測する。集計に `--inventory-report "$prior_diagnostics" --inventory-sha256 "$prior_digest"` を足すと、無介入の棚卸しが一致した場合に既存の劣化計測を読み込み、元の実行 SHA を条件別に残す。集計表は `E001-tables.md`、点・理由・候補・置き換え・計時は `diagnostics-train.json`、出力のハッシュは `sha256.txt`。

## 判定単位

- 局所は `_local_points` の結果を採り、スコアは試合の履歴を必要とする理由を記録する。DP は参照フレームに対応する全連結候補が同じ開始サーブと同じ値を持つ場合に確定とする。サーブ試行の比較は、元のイベント ID、番号、再試行番号、結果の列で行う。
- B5 は無編集、E4 は整列済み入力を対照とする。対照の DP 確定値ごとに、劣化入力で局所と DP のどちらが同じ値を保持したかを記録する。対照から局所で未確定だった項目と値の変化も記録する。
- 欠測関門は打球から着地の端点を測定済みとし、その間の全欠測数を数える。時刻窓は元の窓に合う候補がなく、外側の指定幅に同種の観測がちょうど1つの場合に限る。E4 では移動前に支持があり、移動先の支持で棄却された接触についても測る。緩めた関門の先で現行の点ルールが値を返した場合にだけ、マスクにその値を加える。試行した閾値は `local_evidence.POLICIES` に固定する。
- B5 の位置は対照の打球・着地点と点の境界で決める。単独削除での保留、単独復元での回復、記録した欠測関門をフレーム別に示す。

## 独立再生とマスク

1クリップ1得点の固定台帳を使う。 `clip_options` が返す棄却付き候補を含め、1つの得点遷移と前後のスキップで全区間を覆う。棄却数は現行の `joint._cost` の整数の棄却数に、スキップ分と衝突したロスター区間数を加える。ロスター区間キーはクリップ ID を含み、各クリップの得点遷移は1つなので、異なる区間をそれぞれ1回数える。サーブ端を外す条件では局所の端とその端から得たサーブ組、C16 のサーブ端を外して、A の開始エンドを両方に開く。選手・組・S3 ロスターの観測を使う。

`replay.py` は C12 の競技規則を用いて、得点、エンド、サーバー、サービスコート、終了を順に進める。全台帳の前後スコアとサーバーを照合し、ダブルフォルトの得点を検証する。探索の距離は参照から観測上の値を変えた点の数で、勝者エンドから派生したチームや得点後スコアは重複して数えない。参照自体が不明な項目は距離に課さない。

試合の再生履歴は、C12 の状態・開始エンド・残りの変更点数が同じものをまとめる。各候補について、その前後をつなぐ合法な再生が存在するかを調べ、全試合で厳密に値の集合を得る。棄却数の全試合最小値を先に求め、その値の世界と費用で絞らない世界を両方集計する。距離1〜3ではその範囲に収まる世界だけを使う。候補を裏付ける系列が空の場合は上限を欠損として記録する。参照の train 各点を再生できる棄却付き候補について、サーブと結ばれた返球のイベント ID・フレームも出力する。
