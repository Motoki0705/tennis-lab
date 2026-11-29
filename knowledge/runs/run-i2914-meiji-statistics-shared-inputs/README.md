# 明治69クリップの確認済みスコアと共有幾何の監査

multiview-v5 の manifest を固定し、69クリップのID・split・イベント・ボール・カメラ・clip.jsonの参照が、凍結V4と一致することを確認した。PostgreSQL 17.12 へV4と指定の `projects.json` を取り込み、S4を同じDBへ保存した。splitはtrain 47、val 11、test 11。集計の定義や閾値の選定にtestを使用していない。 [入力ハッシュと全列の可用性](coverage.json)

| 項目 | 件数 |
| --- | --- |
| 確認済み得点 | 69/69。A 32、B 37 |
| V4と確認済みスコアに基づくネット失点 | 17/69。17件すべて終端打球へ結合 |
| 手動UE/FE評価 | 0/69 |
| 打点高の測定値と確定ビン | 324/330と163/330 |
| 初回着地と確定ライン候補 | 226/330と199/330 |
| 着地レーン、深さ、コースのビン | 218/330、165/330、211/330 |

着地がなかった主な理由は、次の打球による遮断54件、ネット停止25件、追跡欠測8件。274件のネット面交差のうち2件はネット幅の外側だった。打点高の値が出ても、注釈の時間幅が高さビンの境界をまたぐ場合や有効観測が不足する場合にビンは保留される。 [理由別件数](coverage.json)

集計460セルの生成は初回4.206秒、再実行3.915秒。計数、ID、除外理由を含むJSONはバイト単位で一致した。Aの打点高2.5–3.0 mセルの分子と分母は6点と15点。分母を支えた16打球について、V4シーンと注釈出典を取得し、4カメラの元フレーム計64件を凍結 `clip.json` の開始時刻・同期オフセット・fpsから照合した。 [再生成SHA-256と元フレーム照合](coverage.json)

この実行の入力は、v5が共用するV4の注釈・ボールと確認済みスコア。S3 の選手・ペア・サーブ試行がそろった実データ集計と、multiview-v6 の確定集計は後続となる。再生成の一致はこの試合・この入力・この定義に対する証拠。 [S3](https://github.com/Motoki0705/tennis-lab/pull/2917) · [multiview-v6](https://github.com/Motoki0705/tennis-lab/issues/2882)

## 再現

Python 3.11.15、PostgreSQL 17.12、`uv.lock` のanalytics依存を使用した。新規監査用データベースの `DATABASE_URL` を設定し、実装版のcheckoutルートで実行する。`audit_script` はこの記録に同梱したスクリプトへの絶対パス。依存を別ディレクトリへ展開した場合は、その場所も `PYTHONPATH` に含める。 [実装版](https://github.com/Motoki0705/tennis-lab/commit/bf8058f3ce871914c5bb22db3adc3c9cfcfd852a) · [監査スクリプト](audit.py)

```bash
PYTHONPATH=".${PYTHONPATH:+:$PYTHONPATH}" \
  .venv/bin/python "$audit_script" --output outputs/point-statistics-audit
```
