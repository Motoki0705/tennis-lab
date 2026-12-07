# #3815 の正式レビューへの対応

判定の修正は実装 HEAD `fcf2c0d4590659ee74b2a642206c72ff2a1abb13`。旧実装は `506a50bb04e4cde05be2ba161a226777a42b3f2c`。

| 指摘 | 回帰検査 |
| --- | --- |
| B1 | `test_single_bounce_does_not_hide_possible_tail_contact`。着弾窓から始まる除外打球と、30 fps の末尾直前に水平速度が +4 から −3 m/s に反転する入力を保留。連続する軌道は返球なし |
| B2 | `test_replay_cannot_discard_evidence_of_a_live_service`。合法な2バウンドと、欠測区間を挟んだ相手側の返球ラベルの各入力で、後続サーブへの置き換えを保留 |
| B3 | `test_first_serve_fault_explanation_needs_room_for_a_scored_retry`。被覆中の除外された再サーブ候補でフォールトの説明が残る。終端を観測できない最終フレームだけの候補は除外 |
| B4 | `test_equally_supported_paths_only_predict_where_they_agree` と `test_auto_held_candidates_follow_observation_support_not_storage`。順序を変えても同点の勝者を選ばず、観測で支持する場合に終了原因を台帳の候補と予測へ投影。`test_auto_score_persists_tied_weights_with_both_winners` は候補なしと同点の記録を検査 |
| B5 | `test_bounded_rule_does_not_restore_an_in_call_when_the_service_box_is_uncertain`。合法着弾に見える生サンプルを使っても、当てはめでサービスボックスが決まらない場合はサーブと勝者を保留 |
| B6 | 同一出典だった注釈ありの新規サーブ結果9件を保留。旧出力を修正版の集計に渡すと独立照合要件で失敗することも確認 |

対象単体と下流の444件が30.00秒で合格。対象には点・系列・Auto・台帳・統計の単体を含む。追加は18ケース。pre-commit の Ruff と mypy は合格。

## 当てはめとの組み合わせ

#3811 の HEAD `d159d67e3cf770faeab616c0b2be5364e74c3ba1` と実装 HEAD を一時的に組み合わせた tree は `668fb457c26ba6a60d68653a9669ba29608cb47a`。この checkout で関連7件と mypy を確認した。下の再現では、接触窓の生サンプルの X はすべて半径0.033 mより外で、従来の時刻サンプルではサービスボックスが決まる。当てはめの X は0.041992 m、誤差は0.010661 mで、誤差幅が打点側の境界をまたぐ。実測の当てはめを通した結果、サーブ結果と勝者が保留になった。

```bash
export PYTHONPATH="$PWD"
.venv/bin/python "$RUN_DIR/verify-fit-interaction.py"
```

## clip_002 の終了原因

終了原因 GT v2 では `ai_draft` のため参照対象外。val の当該点の cam0 原映像 f1457–1473 を見て、球が手前のベースラインを越え、その後方で接地して跳ねることを確認した。着地点は左右のダブルスサイドラインの延長間にある。判定は `out_long` で規則と一致。着弾位置の3D推定値や返球ラベルは映像確認に使わなかった。集計は原映像の SHA-256 と照合し、GT v2 の採否を保ったまま、この点の映像での一致を併記する。 [原映像のフレームとハッシュ](terminal-camera-review.json)

```bash
ffmpeg -v error -ss 24.307616667 -i "$CAM0" \
  -vf "select='not(mod(n,2))',scale=960:-2,tile=3x3" -frames:v 1 clip_002-terminal.jpg
```
