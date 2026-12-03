# 明治 V6 の新旧方式で球・接触の誤差伝播を比較する

[#3449](https://github.com/Motoki0705/tennis-lab/issues/3449) の比較は、同じ劣化済みの球・詳細接触・選手観測を C15 と C18/C19 に渡す。C15 は S3 のロスターを使い、全試合 DP は C16 の手首から得る候補も使う。両方式の点・試行・候補は C21 の統計定義で集計する。 [事前計画](plan.md)

開発の推論でも全69本の観測を同じ条件で編集する。C22の開発では58本だけを再生した。C23では、全試合DPに同じ時系列を与え、観測を伏せた枠によるC15の停止を避けるため、C18〜C20と同じ観測の使い方を採る。水準の選定にはtrain・valの採点だけを使い、凍結後に保存済みの出力をtestで採点する。

## 測定前の照合

隔離したPostgreSQL 17のDBで、元のC15コードの観測のみの出力、保存済みのC18の事実投影、C21の固定セルを照合する。照合にはC16の固定 `match-default.json`、C21の `audit/c18-observed-facts.json` と `meiji/statistics.json` を使う。入力のハッシュは [C21の実行証拠](../run-i3392-match-sequence-analytics/receipts.json) に従う。

```bash
bash knowledge/runs/run-i3449-sequence-error-propagation/parity.sh \
  "$C23_OVERLAY" "$MEIJI_ROOT" "$C16_PLAYER" "$C21_REVIEW" "$OUT" "$POSTGRES_PROJECT"
```

`C23_OVERLAY` は共有venv外に置いた `uv.lock` 固定版のPython依存。 `POSTGRES_PROJECT` は新規の専用Composeプロジェクト、 `OUT` は新規出力ディレクトリを指定する。 `parity.json` に実行版、照合ハッシュ、DPの時間とRSS、DBの容量と空きを記録する。

初回ジョブ `20261203T170634Z_3bb73623a708_c23-unedited-control-parity` は終了値2。起動スクリプトが余分な `+` 4個を渡し、引数解析で停止した。照合は0件で、専用DBの公開スキーマにはテーブルがなかった。引数をBash配列で渡す形に修正し、空白を含むパスも含めた実際の引数列を回帰テストで確認した。

親が承認した1回の再投入は `20261203T174157Z_b486980d0da7_c23-unedited-control-parity`。修正 `7f09d5155` を使い、初回と同じ固定入力、専用DB、照合条件、予算で登録した。
