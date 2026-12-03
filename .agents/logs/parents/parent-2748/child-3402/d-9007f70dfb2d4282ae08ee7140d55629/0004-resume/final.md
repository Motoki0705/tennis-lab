開発の先頭照合は、B 対照3条件の一致後、4条件目の `B1-5-s42` で停止しました。原因は C5 の根拠に含まれる `event_stream_ids` の採番差です。C17 では先に E 対照3条件を保存したため、ID が348ずれていました。 [#3402 の検証記録](https://github.com/Motoki0705/tennis-lab/issues/3402#issuecomment-7375129864)

両DBを読み取り専用で確認し、両境界の58本ずつで観測入力ハッシュ、coverage、来歴が一致しました。IDの参照先を対応づけると、C5 セルと比較結果はすべて一致しました。保存済みの点から採点した勝者・終了原因も C17 と一致しました。 [読取照合の詳細](https://github.com/Motoki0705/tennis-lab/blob/efe8096dcbee01b67d170c03a6b2fa733ff278f2/outputs/error-propagation/b-reference/overlap-stop-analysis.json)

親の判断をお願いします。比較器で採番IDを実際の参照先に対応づけ、保存済み4条件を再生せずに照合し直した上で、先頭照合の残り7条件へ進む案です。開発の後続条件は未投入です。

PARENT_RESULT {"schema_version":1,"state":"needs_parent","wait":null}