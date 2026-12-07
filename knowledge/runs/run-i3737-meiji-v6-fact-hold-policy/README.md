# 明治 V6 事実台帳の保留採否

[先行監査](../run-i3718-meiji-v6-fact-hold-audit/README.md)と同じ `video_000` の69クリップを用いた。レビュー済み系列の `reviewed_sequence` と人手ラベルを入力に使わない `auto` を個別に評価した。両方の方針は train 47クリップの独立比較から導出し、val 11クリップで照合した。test 11クリップは件数のみ。閾値は比較10件以上で90%以上を `relax`、70%未満を `reject` とする暫定値。比較できた少数群と中間群は `estimate` とした。

## 採用数と誤り数

| 構成 | split | 厳格（採用／照合／誤り） | 教師（同） | 実用（同） |
| --- | --- | --- | --- | --- |
| reviewed_sequence | train | 2,780 / 768 / 2 | 2,954 / 932 / 2 | 2,978 / 949 / 4 |
| reviewed_sequence | val | 699 / 245 / 0 | 737 / 283 / 0 | 752 / 294 / 2 |
| auto | train | 1,845 / 787 / 5 | 2,368 / 1,141 / 9 | 2,371 / 1,143 / 10 |
| auto | val | 494 / 246 / 1 | 647 / 341 / 2 | 647 / 341 / 2 |

採用数は台帳の行数。照合数と誤り数は各読み出し内で同じ物理事実を1件として数えた。採用済みでも参照なし、同一出典、参照未確定の値は照合数に入らない。事実の種類別の全件は [採用数・照合数・誤り数](admitted-train-val.csv) にある。

train で独立に比較できた群を次に示す。方針ファイルは未測定群の判定を空欄で保存する。

| 構成 | 事実 | 保留理由 | 予測の出典 | 行数 | 正解／比較 | 判定 |
| --- | --- | --- | --- | --- | --- | --- |
| reviewed_sequence | landing_result | landing_uncertain | geometry_observed | 13 | 6/7（85.7%） | estimate |
| reviewed_sequence | landing_result | service_box_side_unknown | match_sequence | 2 | 1/1（100.0%） | estimate |
| reviewed_sequence | point_winner | multiple_candidates | match_sequence | 13 | 5/12（41.7%） | reject |
| reviewed_sequence | point_winner_pair | multiple_candidates | match_sequence | 11 | 4/10（40.0%） | reject |
| reviewed_sequence | point_winner_pair | point_or_value_unobserved | match_sequence | 2 | 2/2（100.0%） | estimate |
| reviewed_sequence | score_after | multiple_candidates | match_sequence | 17 | 9/16（56.2%） | reject |
| reviewed_sequence | score_before | multiple_candidates | match_sequence | 18 | 10/18（55.6%） | reject |
| reviewed_sequence | scoring_team | no_confirmed_scoring_anchor | match_sequence | 174 | 164/164（100.0%） | relax |
| reviewed_sequence | serve_result | near_line | geometry_observed | 3 | 2/3（66.7%） | estimate |
| reviewed_sequence | serve_result | serve_result_unobserved | geometry_observed | 4 | 4/4（100.0%） | estimate |
| auto | contact_kind | contact_probable | rule | 523 | 350/354（98.9%） | relax |
| auto | landing_result | landing_uncertain | geometry_observed | 2 | 1/1（100.0%） | estimate |
| auto | point_server_team | court_side_undecided | auto_score | 1 | 0/1（0.0%） | estimate |
| auto | point_winner | court_side_undecided | auto_score | 23 | 11/22（50.0%） | reject |
| auto | score_after | score_after_unresolved | auto_score | 32 | 3/31（9.7%） | reject |
| auto | score_before | score_before_unresolved | auto_score | 32 | 6/32（18.8%） | reject |

- [reviewed_sequence-policy.json](reviewed_sequence-policy.json)　`74a1cb77ba3fa445bd4349a80cde7fa33b536bc5310189cb56488e4cbd15b10c`
- [reviewed_sequence-comparison.json](reviewed_sequence-comparison.json)　`664bce82a1eefc773ee905f5a3909d35ae18cbcf47ce0ba28f37506597b0817a`
- [auto-policy.json](auto-policy.json)　`4ae98a39ba15801272470336c54ff1f384003b2b5e9492683136060606328d66`
- [auto-comparison.json](auto-comparison.json)　`c3bfb3d097cddbd720541387f2a1ee68cc2e4083b83c907a7834e7b7714322d5`

採用済みの上流だけをブロッカーに持つ Auto の接触細分類の保留は、教師・実用とも train 523件、val 153件だった。train 354件には独立参照があるため、細分類の予測を出せれば照合できる。レビュー済み構成の実用では、val のサーブ番号2件が該当した。比較 JSON の `downstream_with_adopted_blockers` に台帳 ID がある。

## 追加した保留予測

| split | 事実 | 出典 | 追加した行 | 正解／比較 |
| --- | --- | --- | --- | --- |
| train | landing_result | match_sequence | 2 | 1/1 |
| train | scoring_team | match_sequence | 174 | 164/164 |
| train | serve_number | match_sequence | 7 | 参照未確定 |
| train | serve_result | geometry_observed | 1 | 参照未確定 |
| train | serve_result | match_sequence | 2 | 参照未確定 |
| val | landing_result | match_sequence | 1 | 1/1 |
| val | scoring_team | match_sequence | 38 | 38/38 |
| val | serve_number | match_sequence | 1 | 参照未確定 |
| val | serve_result | geometry_observed | 1 | 参照未確定 |

サーブ番号の1/2が競合する試行は候補を残して保留した。サーブ結果では、系列の結果と着弾判定が競合する試行を保留した。追加できたサーブ GT の予測も、対応する GT 自体が未確定のため独立照合数は0件だった。サービスコートの補完には、系列のサービスコートと保存済み着弾座標を使った。Auto の対象 DB は当該系列の保存根拠を持たない。

## #3694 の4項目

[記録別の一覧](issue-3694-records.csv)には台帳 ID、元の判断、候補、予測の出典、方針の判定、採用された読み出しを載せた。

| 項目 | 台帳と方針 | 残る課題 |
| --- | --- | --- |
| 1. A/B 未割当 | 観測したペアと系列の first_server_a から train 174行・val 38行に予測。方針は relax。 | 統計と QA が台帳の読み出しを使う段階で採否を接続する。 |
| 2. ペア保留区間 | 4人同時有効かつネットから0.35 m以上の状態を0.25秒以上要求する。下表に区間数とフレーム数を示す。 | 短い遮蔽をまたぐ対応には観測の追加と検証が要る。 |
| 3. サーブ GT | 番号 train 7行・val 1行、結果 train 3行・val 1行に予測。独立参照は未確定。clip_039/e001 の番号は保留。clip_041/e011 は GT が第2サーブのフォルトを確定。系列の結果は near_line で予測は in。 | サーブ結果を裏付ける独立な参照と、相矛盾する結果の場面確認が要る。 |
| 4. 終了原因 QA | 過去の除外14件のうち現行 QA で8件を出題。clip_006 は人間確認の食い違いで保留。残る other は独立に採点できず、方針採用もない。 | 終了原因の語彙と、終端位置が空の設問の映像窓を、QA 接続時に評価する。 |

| split | ペアの保留理由 | 区間数 | 区間のフレーム数 |
| --- | --- | --- | --- |
| train | court_roster_incomplete | 92 | 412 |
| train | court_roster_not_stable | 27 | 82 |
| val | court_roster_incomplete | 15 | 38 |
| val | court_roster_not_stable | 2 | 7 |
| test | court_roster_incomplete | 23 | 219 |
| test | court_roster_not_stable | 6 | 30 |

ペアの区間は保存された半開区間を合算した。#3694 の予備集計では train の `court_roster_incomplete` が90区間・408フレームだった。今回の台帳では92区間・412フレームで、差の由来は未特定。

終了原因の14件は、元の調査で終了フレームが空だった11件と、旧語彙外として挙げた `clip_007`・`clip_046`・`clip_065`。現行の出題有無は先行監査が保存した `db_qa.v2` の train レコードを GT ラベルの DB ID で照合した。現行生成器は終了フレームが空の場合にクリップ末尾を使う。表の `current_qa_question_id` が出題を示す。

## 再現

[実行記録](receipts.json)の `head` で実装をチェックアウトする。[先行監査の手順](../run-i3718-meiji-v6-fact-hold-audit/README.md)でピンを照合した専用 DB と V6 の `DATA_ROOT` を用意する。実行時の `OUT` は `outputs/issue-3737/`。先行監査の固定 JSON と QA 出力を含む `review-fixes` を `BEFORE` に指定する。統計の比較元は先行記録の `*.after.json` で、SHA-256 は先行の [receipts.json](../run-i3718-meiji-v6-fact-hold-audit/receipts.json) を使う。

```bash
# 実装 checkout がカレントディレクトリ。RUN_DIR は記録のディレクトリ。
# V6 の専用 URL を REVIEWED_DATABASE_URL と COMPARISON_DATABASE_URL に設定する。
export OUT=outputs/issue-3737
export DATABASE_URL="$REVIEWED_DATABASE_URL" FACTS_REFERENCE_DATABASE_URL="$COMPARISON_DATABASE_URL"
export AUDIT_MODE=reviewed_sequence
bash "$RUN_DIR/repro.sh"

export DATABASE_URL="$COMPARISON_DATABASE_URL" AUDIT_MODE=auto
bash "$RUN_DIR/repro.sh"

export PYTHONPATH="$PWD"
export PGOPTIONS='-c default_transaction_read_only=on'
previous_run=knowledge/runs/run-i3718-meiji-v6-fact-hold-audit
for mode in reviewed_sequence annotated_sequence auto; do
  export DATABASE_URL="$REVIEWED_DATABASE_URL"
  if [[ $mode == auto ]]; then export DATABASE_URL="$COMPARISON_DATABASE_URL"; fi
  .venv/bin/python "$previous_run/statistics-cells.py" "$mode" 1 > "$OUT/$mode-statistics.json"
done
.venv/bin/python "$RUN_DIR/publish-tables.py" "$OUT" "$BEFORE" "$RUN_DIR" "$previous_run/receipts.json"
```

`repro.sh` は各方針を2回導出してバイト一致を検証し、方針付きの再監査で素の監査 JSON もバイト一致させる。`publish-tables.py` は全確定記録、統計セル、場面のキーと共通座標、test が件数のみであることを照合する。場面 JSON は各記録に `policy` を追加しており、台帳 ID と座標・時刻のキーを保つ。
