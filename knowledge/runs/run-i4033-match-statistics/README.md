# 試合再構成から統計までの実データ検証

2026-12-10に [#4033](https://github.com/Motoki0705/tennis-lab/issues/4033) の実装
`42a9d4ebb6d585837d5dd2634d38a3ea2cb24f56` を、Python 3.11.15 と Docker の PostgreSQL 17 で検証した。
実装は [#4126](https://github.com/Motoki0705/tennis-lab/pull/4126)。
元動画から公開までの前段は [#3989](https://github.com/Motoki0705/tennis-lab/pull/3989) の
`f312ea206473d4c8aaac9c60bd28cdd54940d5ae` で実行済みの3クリップを使った。

## 69クリップの対照

公開済みの `match_001`（人のレビューあり）を読み、候補と対照の分析コードを同じ版に固定した。
候補は既存の `facts audit` と `facts policy derive` で監査済み方針を導出した。
対照は `bcab635e12e22890027052c3a77a46418d8596e9` の `build-match.sh` に、同じ方針ファイルを渡した。
両DBとも方針付きの `reviewed_sequence` を1世代だけ生成した。

- `public` の全32表の行数が一致した。各DBは計10,198行で、差が出た表は0。
- 全3,412セルの値、保留状態、区間、来歴が一致した。不一致は0セル。候補が追加するヘッダー項目 `fact_policy_selection` を除いたJSON全体も一致した。
- 候補329.608秒、対照192.292秒。両方の専用コンテナ・ボリュームを削除し、元の目録とチェックサム一覧のハッシュが実行前と一致した。

各表と両方の成果物のSHA-256を保存した。 [表ごとの行数](evidence/table-counts.json) · [両実行の比較](evidence/reviewed-parity.json) · [セル照合](evidence/cells.json)

## 生成済み3クリップ

対象は `clip_000`、`clip_001`、`clip_033` で、3件とも `test`。終了原因の人手レビュー履歴は空だった。

| モード | 終了値 | 経過 |
|---|---:|---|
| `reviewed_sequence` | 3 | 目録照合、DB移行、取り込み、打者、幾何、選手IDを完了。終了原因の保存前に人手スコア待ち（113.149秒） |
| `annotated_sequence` と strict | 0 | 同じ分析段を完了し、明示したAIモードで統計JSONを生成（67.077秒）。同一コマンドで成果物・DB受領記録を再利用（5.631秒） |

既定モードは `clip_033: score chain or server order disagrees with the previous point` と表示した。
`clip_001` の次は第1ゲームのポイント 1–1 だが、選択範囲の次の `clip_033` の入力はゲーム 1–2、ポイント 3–3 から始まる。
再開案内は Human Annotation で間のポイントとスコア・サーバー順を確認し、修正した入力を別の試合として公開して新しい統計出力先を使う手順を示した。
過去の人手レビュー2件とポイントの鍵は一致した。レビュー対象の推定と注釈を固定するSHA-256が異なるため、今回の入力に対するレビューを待つ。

AIモードは打者14件、幾何14件、選手ID12件を保存し、3点を抽出した。勝者は1点で確定し、2点で保留となった。
統計は `input_policy.sources` に注釈、推定列、幾何などの来歴を記録し、`outcome_gt_policy` と `fact_policy_sha256` はともに `null`。
人手スコアの不連続は `ingest-audit.json` に残った。使用した方針は明示した strict。
同じ試合から方針を導出する経路は、独立比較用の `train` が必要なため、全クリップが `test` の場合は入力待ちになる。合成試験でこの条件を確認した。

| 統計セルの状態 | 件数 | 点推定値あり | 上下限あり |
|---|---:|---:|---:|
| `complete` | 183 | 163 | 20 |
| `partial` | 138 | 138 | 0 |
| `unavailable` | 2,771 | 0 | 160 |
| 合計 | 3,092 | 301 | 180 |

`partial` の主な理由はポイントの途中切れ（100セル）、打球の役割不明（18）、勝者不明（14）。
`unavailable` は有効な分母が0または欠けており、主な不確かさはポイントの途中切れ（455セル）、確定した得点アンカーの欠如（422）、ポイントに含まれる接触範囲の未確定（162）。
1セルに複数の理由を数える。 [分類の全件数と理由](evidence/cells.json) · [各段の状態・計時・SHA-256](evidence/generated.json)

`clip_033` の勝者が `multiple_candidates` になるのは、AIモードが使う観測列で末尾の着地 `e8` がライン際（`near_line`）で、勝者AとBの両方が最小コスト経路に残るため。
107フレームの開始アンカーを同じポイントと認識し、勝者候補だけが複数残った。
保存した打者候補から観測列を再計算し、`ingest.json` の推定結果のSHA-256と照合した。
AIモードでは得点順と勝者を観測列から推定するため、人手スコアの不連続による監査停止と別の判定である。 [候補と推定結果の照合](evidence/sequence.json)

## 再現手順

元動画からの入口は次の形で実行する。同期、区間、スコアは [Human Annotation](https://github.com/Motoki0705/tennis-lab/blob/42a9d4ebb6d585837d5dd2634d38a3ea2cb24f56/src/tennis_scene/human_annotation/README.md) で保存する。

```bash
.venv/bin/python -m src.tennis_scene.match_pipeline \
  data/tennis_multiview/matches/match_002 \
  --output outputs/reconstruction/match_002 --players-per-side 2 \
  --statistics-output outputs/statistics/match_002 --statistics-database cleanup --strict
```

進捗に人のレビュー待ちが出たら、生成した試合の `human_annotation/point_outcome_review.json` にレビューを保存して同じコマンドを再実行する。
合成映像の入口試験では、待機が終了値3、同じ引数でレビュー後の再開が終了値0となり、`manifest: reused` を出力した。
再構成のファイルを固定するハッシュは一致した。媒体を書き換えた試行は終了値1だった。
この入口試験は下流呼び出しを置換して接続と再開を確かめた。実DBでの各段と統計は下の実データ試行で確かめた。

実データは公開済みの3クリップを再利用した。動画側の保存済み進捗は前段を実行した別の実装版を固定している。
再構成の再開には同じ実装版が必要なので、今回の版では公開済みの目録を分析の入口に渡した。
次のコマンドは、実装 `42a9d4ebb6d585837d5dd2634d38a3ea2cb24f56` のチェックアウトのルートで実行する。
試合ルートを読み取り専用で使う。 `BUNDLE` はこの記録のディレクトリ、`RUN` は保管ディスク上の空の出力先を指定する。
`GENERATED_MATCH` は #3786 の `combined-full/match_001` を指定する。隣の `.match_001-build/progress.json` も参照する。
もう一方の入力は `data/tennis_multiview/matches/match_001`。
各試合の目録は同梱の比較結果と照合する。`.venv` に `uv.lock` の Alembic・SQLAlchemy・psycopg を用意する。

```bash
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p "$RUN"
timeout --kill-after=60s 23m .venv/bin/python "$BUNDLE/compare_reviewed.py" "$RUN/parity"
timeout --kill-after=60s 17m .venv/bin/python "$BUNDLE/check_generated.py" "$GENERATED_MATCH" "$RUN/generated"

annotated="$RUN/generated/statistics/annotated_sequence"
.venv/bin/python "$BUNDLE/explain_sequence.py" "$GENERATED_MATCH" "$annotated"
.venv/bin/python "$BUNDLE/summarize_cells.py" \
  "$RUN/parity/managed/reviewed_sequence/statistics.json" \
  "$RUN/parity/control/statistics.json" \
  "$annotated/statistics.json"
```

3クリップの実行では、まず `analytics match-build run "$GENERATED_MATCH" --output "$RUN/generated/statistics" --database cleanup --strict` でスコア待ちを確認した。
次に `--mode annotated_sequence --database keep --strict` で同じ出力ルートに集計し、同じ引数で再実行した。
再実行は統計の生成結果とDB受領記録に記録された同一の専用インスタンスを確認した。比較後は所有を照合して専用コンテナ・ボリュームを削除し、消えたことを確認した。
2試合の元のチェックサムは実行前後で一致した。
実行ログから終了値、所要時間、テスト結果を抽出して保存した。 [実行記録](evidence/execution.json)

先頭から連続する3クリップについて、元動画から同じ入口を実行した結果を [通し検証の記録](../run-i4033-continuous-match/README.md) に残した。
