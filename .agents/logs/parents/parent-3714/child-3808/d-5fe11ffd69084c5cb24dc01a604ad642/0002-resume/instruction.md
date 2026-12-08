# #3808: 得点判定の着弾の接続を外して、測り直す

再計測の結果を受け取った。親が、接続の変更（得点判定の着弾を S4 の当てはめと水平誤差幅だけで決める）の直前の main（`f903242d` の規則で作った `tennis-lab-3714-3773-current-v6`、ポート32834）と、今回の head `5521b96c` を、同じ `compare.py` の `point_rows` で点ごとに比べた（train・val の58点）。

| 構成 | 改善前 | 接続の直前の main | 今回（接続あり） |
| --- | ---: | ---: | ---: |
| reviewed_sequence | 29 | 43 | 39 |
| auto | 30 | 31 | 30 |

- reviewed_sequence で、接続によって保留に戻った点: `clip_010`（`near_line`）、`clip_032`（`trajectory_residual_too_large`）、`clip_044`（`second_bounce_side_unresolved`）、`clip_055`（`trajectory_ground_contact_unresolved`）。4点とも、接続の直前は得点台帳と一致して決まっていた。接続で新しく決まった点は0。
- auto で保留に戻った点: `clip_029`（`second_bounce_side_unresolved`）、`clip_032`（`contact_side_unknown`）。新しく決まった点: `clip_044`。
- クリップ内で決まった勝者の誤りは、接続の前も後も0件。

接続は誤りを1件も減らさず、正しく決まっていた点を6点（延べ）保留に戻す。`clip_010` は約4 m 長い着弾で、着弾後の飛行の観測が少なく、当てはめの水平誤差幅が広がっているだけである（#3802 の既知の限界）。当てはめが決められない場合に、観測そのものが十分に外にあることを示していても保留にするのは、この親 issue が直そうとしている問題そのものなので、**接続は採用しない**。issue 本文の「1. 接続」は親の指示の誤りだった。

## やること

1. **接続を外す**: `point_outcome/`（`evidence.py`、`geometry.py`、`rules.py`、`whole_clip.py`、`auto_point.py`、`auto_score.py`、`evaluation.py`、`sequence/projection.py`、`sequence_settings.py`）と `analytics/geometry.py`、`facts/point_origins.py` の、接続のための変更を main の状態に戻す。接続のために足したテストも外す。次は残す: `scripts/prepare_meiji_v6_analytics.sh --complete`、QA が方針の構成に対応する台帳を選ぶ修正、`build-v6.sh` の変更、README の更新（README は「得点の判定は、時刻の窓の中の観測位置と飛行の範囲で着弾を判定する。統計の着弾は S4 の当てはめを使う。両者が食い違う場合がある」ことを、いまの実装のとおりに書く）。
   - 最初の V6 実行で出た「Auto の試行番号が未確定なフォールトの例外」が、接続を外しても main で起きるかを確かめる。起きるなら、その修正は残す。
2. **再生成と比較をやり直す**: 新しい専用コンテナ（所有者ラベル `parent-3714`）で3構成を再生成し、`before_after.json`、報告、scenes を作り直す。親の計測（reviewed_sequence 43、auto 31）と一致することを確かめる。一致しない場合は、点ごとの差を報告する。
3. **記録**: 記録 PR #3834 に、接続ありの計測（今回の結果）を「採用しなかった構成」として残す。3つの状態（改善前、接続なし、接続あり）の点ごとの表と、保留に戻った点の理由を入れる。次の案として、「当てはめが成立して誤差の範囲がラインをまたがない場合は当てはめを使い、それ以外は観測位置の範囲で判定し、両方が決めて食い違う場合は理由つきで保留する」方式を、未実装の提案として1段落で書く（実装はしない）。
4. `before_after.json` の形は今回と同じでよい。次を足す。
   - `points[]` に `intermediate`（接続ありの計測での `local_winner` と `local_hold`）は不要。代わりに、記録の表に入れる。
   - 改善前の台帳に存在しない事実の種類（`before` が0件で `after` だけがある種類）は、`facts[]` の行に `"before": null` と `"before_missing_reason"` を入れる（0件と区別する）。
5. clip_026 のサーブの着弾（当てはめは `out_long`、返球から導いた参照は `in`、GT v2 は `unknown`）は、いまのまま不一致の一覧に残す。親が最終報告に書く。

報告には、点ごとの前後（改善前と今回）、3構成の集計、通した検証、実装 PR と記録 PR の完全な HEAD を書く。test は件数だけ。
