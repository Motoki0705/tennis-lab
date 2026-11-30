# v3のポイント単位の誤確定・保留

勝者または判定可能な原因の誤確定、勝者の保留、原因のみの保留を含む。各行はクリップ×入力モード。原因GTがunknownの点は原因の正誤を付けず、勝者側の正誤を判定できる。カテゴリは残った証拠から見た主な障害であり、別入力を与えた場合の因果効果は未検証。低確信は重複するタグとして集計した。

| 主な障害 | oracle_v4 | auto_events |
|---|---|---|
| 自動イベントの欠落・誤り | 0 | 28 |
| 着地・ライン | 4 | 1 |
| 規則の対応範囲・採点境界 | 6 | 4 |
| 終端・3D観測不足 | 17 | 2 |
| GT側の不確かさ | 3 | 4 |

合計69行・43クリップ。うちGT lowはoracle_v4で8行、auto_eventsで8行。誤確定はそれぞれ0件、1件。勝者保留は29件、37件。勝者だけが確定した原因保留は1件、1件。

GT根拠は決定打球/終端のV4 IDとフレーム。推定勝者に付けた括弧のA/BはB/P2の採点結果。同じ点のA停止はP0/P1/P2順で、全件が該当なし。

| クリップ | split | 入力 | GT原因 / 勝者 / 確信度 | GT根拠 | 推定原因 / 勝者側 | 保留理由・誤り | 推定根拠 | 主な障害 | 観測 | Aの停止 |
|---|---|---|---|---|---|---|---|---|---|---|
| clip_001 | train | oracle_v4 | unreturned / B -1Y / high | e010@f495 / — | unknown / 保留 | no_decisive_contact、cause_abstention | e010@f495 | 終端・3D観測不足 | V4に対応する第2バウンドがない。第1バウンドのみでは返球不成立を確定できない。 | — / — / — |
| clip_001 | train | auto_events | unreturned / B -1Y / high | e010@f495 / — | unknown / 保留 | no_decisive_contact、cause_abstention | rule:494:shot@f494 | 終端・3D観測不足 | V4に対応する第2バウンドがない。第1バウンドのみでは返球不成立を確定できない。 | — / — / — |
| clip_004 | test | auto_events | out_long / B -1Y / high | e009@f479 / e010@f573 | unknown / 保留 | contact_side_unknown、cause_abstention | rule:68:shot@f68 | 自動イベントの欠落・誤り | 自動打球f68の打球側が0（不明）。 | — / — / — |
| clip_006 | train | oracle_v4 | unknown / B +1Y / low | e015@f765 / — | unknown / 保留 | self_court_bounce | e015@f765 | GT側の不確かさ | ネット接触と同側への落下の区別がつかない。GTもunknown。 | — / — / — |
| clip_006 | train | auto_events | unknown / B +1Y / low | e015@f765 / — | unknown / 保留 | no_decisive_contact | rule:804:shot@f804 | GT側の不確かさ | f804の自動打球候補もあるが、GTはネット接触と同側着地を区別できない。 | — / — / — |
| clip_008 | train | oracle_v4 | out_long / A -1Y / high | e012@f526 / e013@f582 | unknown / 保留 | near_line、cause_abstention | e012@f526 | 着地・ライン | f582の線余裕−0.136 mは0.15 mの保留幅内。人間確認はロング。 | — / — / — |
| clip_008 | train | auto_events | out_long / A -1Y / high | e012@f526 / e013@f582 | unknown / 保留 | contact_side_unknown、cause_abstention | rule:403:shot@f403 | 自動イベントの欠落・誤り | 自動打球f403の打球側が0（不明）。 | — / — / — |
| clip_009 | train | oracle_v4 | unreturned / B +1Y / high | e018@f882 / — | unknown / 保留 | no_decisive_contact、cause_abstention | e018@f882 | 終端・3D観測不足 | V4に対応する第2バウンドがない。第1バウンドのみでは返球不成立を確定できない。 | — / — / — |
| clip_009 | train | auto_events | unreturned / B +1Y / high | e018@f882 / — | unknown / 保留 | same_side_or_unresolved_consecutive_contacts、cause_abstention | rule:521:shot@f521 | 自動イベントの欠落・誤り | 自動f521側+1と直前打球候補（f363側+1）の接続で停止。 | — / — / — |
| clip_011 | train | oracle_v4 | unknown / A -1Y / low | e026@f1026 / — | unknown / 保留 | serve_restart_tracking_gap | e001@f142、e002@f166、e014@f442 | 終端・3D観測不足 | 試行終端から再開サーブまでに測定欠測があり、同じポイント内と確定できない。 | — / — / — |
| clip_012 | val | auto_events | other / A -1Y / high | e018@f903 / e019@f928 | unknown / 保留 | terminal_landing_followed_by_contact、cause_abstention | rule:109:shot@f109、rule:153:bounce@f153、rule:185:bounce@f185、rule:197:shot@f197 | 規則の対応範囲・採点境界 | 成立した終端の後に採点内の打球候補があり、飛行と接触の順序が両立しない。 | — / — / — |
| clip_013 | train | auto_events | net_error / B +1Y / high | e005@f402 / e006@f426 | unknown / 保留 | contact_side_unknown、cause_abstention | rule:265:shot@f265 | 自動イベントの欠落・誤り | 自動打球f265の打球側が0（不明）。 | — / — / — |
| clip_015 | train | oracle_v4 | net_error / A -1Y / high | e019@f752 / e020@f782 | unknown / 保留 | legal_serve_followed_by_serve、cause_abstention | e001@f105 | 規則の対応範囲・採点境界 | f105のサービスを合法扱いした後にf570のサービス。GTでも先行試行はunknown。 | — / — / — |
| clip_015 | train | auto_events | net_error / A -1Y / high | e019@f752 / e020@f782 | unknown / 保留 | intercepted_before_bounce、cause_abstention | rule:105:shot@f105 | 自動イベントの欠落・誤り | サーブf105の後の自動列で接地前の接触を解消できない（f130 shot、f145 bounce、f187 bounce）。 | — / — / — |
| clip_016 | train | oracle_v4 | out_wide / A -1Y / high | e025@f1011 / e026@f1128 | unknown / 保留 | serve_restart_tracking_gap、cause_abstention | e001@f96、e002@f135、e019@f675 | 終端・3D観測不足 | 試行終端から再開サーブまでに測定欠測があり、同じポイント内と確定できない。 | — / — / — |
| clip_016 | train | auto_events | out_wide / A -1Y / high | e025@f1011 / e026@f1128 | unknown / 保留 | contact_side_unknown、cause_abstention | rule:853:shot@f853 | 自動イベントの欠落・誤り | 自動打球f853の打球側が0（不明）。 | — / — / — |
| clip_019 | test | oracle_v4 | unknown / A +1Y / low | e010@f487 / — | unknown / 保留 | serve_restart_unknown_contact | e001@f141、e002@f164、e003@f187、e007@f392 | 規則の対応範囲・採点境界 | 前試行と再開サーブの間に、デッドボールと確認できない接触または除外イベントがある。 | — / — / — |
| clip_019 | test | auto_events | unknown / A +1Y / low | e010@f487 / — | unknown / 保留 | contact_side_unknown | rule:469:shot@f469 | 自動イベントの欠落・誤り | 自動打球f469の打球側が0（不明）。 | — / — / — |
| clip_020 | train | auto_events | unreturned / B -1Y / low | e009@f547 / e011@f624 | unknown / 保留 | same_side_or_unresolved_consecutive_contacts、cause_abstention | rule:413:shot@f413 | 自動イベントの欠落・誤り | 自動f413側+1と直前打球候補（f407側+1）の接続で停止。 | — / — / — |
| clip_021 | train | auto_events | out_wide / B -1Y / high | e007@f424 / e008@f491 | unknown / 保留 | contact_side_unknown、cause_abstention | rule:422:shot@f422 | 自動イベントの欠落・誤り | 自動打球f422の打球側が0（不明）。 | — / — / — |
| clip_022 | val | oracle_v4 | net_error / A +1Y / high | e018@f988 / e019@f1015 | unknown / 保留 | serve_restart_unresolved、cause_abstention | e001@f155 | 規則の対応範囲・採点境界 | f155の初回試行の結果が定まらず、f598からの試行へ移れない。 | — / — / — |
| clip_022 | val | auto_events | net_error / A +1Y / high | e018@f988 / e019@f1015 | unknown / 保留 | contact_side_unknown、cause_abstention | rule:154:shot@f154 | 自動イベントの欠落・誤り | 自動打球f154の打球側が0（不明）。 | — / — / — |
| clip_023 | val | oracle_v4 | out_long / A +1Y / high | e032@f1587 / e033@f1660 | unknown / 保留 | serve_restart_tracking_gap、cause_abstention | e008@f395、e009@f428、e019@f916 | 終端・3D観測不足 | 試行終端から再開サーブまでに測定欠測があり、同じポイント内と確定できない。 | — / — / — |
| clip_023 | val | auto_events | out_long / A +1Y / high | e032@f1587 / e033@f1660 | unknown / 保留 | intercepted_before_bounce、cause_abstention | rule:127:shot@f127 | 自動イベントの欠落・誤り | サーブf127の後の自動列で接地前の接触を解消できない（f149 net、f226 shot、f396 shot）。 | — / — / — |
| clip_024 | val | oracle_v4 | unreturned / B -1Y / high | e001@f238 / — | unknown / 保留 | no_decisive_contact、cause_abstention | e001@f238 | 終端・3D観測不足 | V4に対応する第2バウンドがない。第1バウンドのみでは返球不成立を確定できない。 | — / — / — |
| clip_024 | val | auto_events | unreturned / B -1Y / high | e001@f238 / — | unknown / 保留 | contact_side_unknown、cause_abstention | rule:300:shot@f300 | 自動イベントの欠落・誤り | 自動打球f300の打球側が0（不明）。 | — / — / — |
| clip_026 | train | oracle_v4 | out_wide / A +1Y / high | e035@f1020 / e036@f1119 | unknown / 保留 | multiple_points_or_server_conflict、cause_abstention | e005@f253、e031@f852 | 規則の対応範囲・採点境界 | 先行ラリー中のe005と次のサーブe031にまたがり、採点区間を確定できない。 | — / — / — |
| clip_026 | train | auto_events | out_wide / A +1Y / high | e035@f1020 / e036@f1119 | unknown / 保留 | intercepted_before_bounce、cause_abstention | rule:99:shot@f99 | 自動イベントの欠落・誤り | サーブf99の後の自動列で接地前の接触を解消できない（f135 shot、f141 shot、f145 bounce）。 | — / — / — |
| clip_027 | test | oracle_v4 | out_long / B -1Y / high | e003@f149 / e004@f215 | unknown / -1Y (B) | out_direction_uncertain、cause_abstention | e001@f64、e002@f111、e003@f149、e004@f215 | 着地・ライン | 着地候補はすべてアウトだがf214とf215でロングと両方が分かれる。 | — / — / — |
| clip_027 | test | auto_events | out_long / B -1Y / high | e003@f149 / e004@f215 | unknown / -1Y (B) | out_direction_uncertain、cause_abstention | rule:65:shot@f65、rule:111:bounce@f111、rule:146:shot@f146、rule:215:bounce@f215 | 着地・ライン | バウンドf215付近でロングと両方に分かれ、得点側のみ確定。 | — / — / — |
| clip_028 | test | oracle_v4 | out_wide / A +1Y / high | e020@f1088 / e021@f1178 | unknown / 保留 | serve_restart_tracking_gap、cause_abstention | e001@f155、e002@f205、e008@f510 | 終端・3D観測不足 | 試行終端から再開サーブまでに測定欠測があり、同じポイント内と確定できない。 | — / — / — |
| clip_028 | test | auto_events | out_wide / A +1Y / high | e020@f1088 / e021@f1178 | unknown / 保留 | terminal_landing_followed_by_contact、cause_abstention | rule:1087:shot@f1087、rule:1181:bounce@f1181、rule:1189:shot@f1189 | 規則の対応範囲・採点境界 | 成立した終端の後に採点内の打球候補があり、飛行と接触の順序が両立しない。 | — / — / — |
| clip_029 | val | oracle_v4 | unreturned / B -1Y / high | e018@f899 / e020@f948 | unknown / 保留 | serve_restart_tracking_gap、cause_abstention | e001@f145、e002@f166、e008@f435 | 終端・3D観測不足 | 試行終端から再開サーブまでに測定欠測があり、同じポイント内と確定できない。 | — / — / — |
| clip_030 | train | oracle_v4 | unreturned / A +1Y / high | e006@f382 / — | unknown / 保留 | no_decisive_contact、cause_abstention | e006@f382 | 終端・3D観測不足 | V4に対応する第2バウンドがない。第1バウンドのみでは返球不成立を確定できない。 | — / — / — |
| clip_030 | train | auto_events | unreturned / A +1Y / high | e006@f382 / — | unknown / 保留 | contact_side_unknown、cause_abstention | rule:455:shot@f455 | 自動イベントの欠落・誤り | 自動打球f455の打球側が0（不明）。 | — / — / — |
| clip_033 | val | oracle_v4 | unreturned / A +1Y / high | e007@f338 / — | unknown / 保留 | near_line、cause_abstention | e007@f338 | 着地・ライン | 最初の接地f394で線余裕0.089 m。GTの第2バウンド注釈もない。 | — / — / — |
| clip_033 | val | auto_events | unreturned / A +1Y / high | e007@f338 / — | unknown / 保留 | same_side_or_unresolved_consecutive_contacts、cause_abstention | rule:336:shot@f336 | 自動イベントの欠落・誤り | 自動f336側+1と直前打球候補（f329側+1）の接続で停止。 | — / — / — |
| clip_035 | train | oracle_v4 | unknown / B -1Y / low | — / — | unknown / 保留 | same_side_or_unresolved_consecutive_contacts | e041@f2045 | GT側の不確かさ | f1946近傍の接触と採点区間が未確定。GTもunknown。 | — / — / — |
| clip_035 | train | auto_events | unknown / B -1Y / low | — / — | unknown / 保留 | multiple_points_or_server_conflict | rule:1106:shot@f1106、rule:1152:bounce@f1152 | GT側の不確かさ | f1106からの再サーブと採点範囲が不明。GTもunknown。 | — / — / — |
| clip_039 | train | oracle_v4 | unknown / B +1Y / low | — / — | unknown / 保留 | serve_contact_uncertain | e001@f0 | 終端・3D観測不足 | クリップ先頭のf0サービスに確実な接触証拠がない。 | — / — / — |
| clip_039 | train | auto_events | unknown / B +1Y / low | — / — | unknown / 保留 | serve_not_observed | rule:111:shot@f111 | 自動イベントの欠落・誤り | V4の先頭f0にサービス候補があるが、自動の最初の打球はf111。先頭接触自体はV4でも不確か。 | — / — / — |
| clip_040 | test | auto_events | unreturned / A -1Y / high | e006@f303 / e008@f404 | unknown / 保留 | contact_side_unknown、cause_abstention | rule:401:shot@f401 | 自動イベントの欠落・誤り | 自動打球f401の打球側が0（不明）。 | — / — / — |
| clip_041 | train | oracle_v4 | out_wide / A -1Y / low | e015@f703 / e016@f758 | unknown / 保留 | no_decisive_contact、cause_abstention | e015@f703 | GT側の不確かさ | f758のサイドライン際に後続接触の疑いが残る。GTはlowのワイド。 | — / — / — |
| clip_041 | train | auto_events | out_wide / A -1Y / low | e015@f703 / e016@f758 | unknown / 保留 | no_decisive_contact、cause_abstention | rule:701:shot@f701 | GT側の不確かさ | 着地f758は両モードにある。サイドライン際と後続接触の疑いが残るlowラベル。 | — / — / — |
| clip_043 | test | auto_events | out_wide / B +1Y / high | e012@f527 / e013@f640 | unknown / 保留 | intercepted_before_bounce、cause_abstention | rule:413:shot@f413 | 自動イベントの欠落・誤り | サーブf413の後の自動列で接地前の接触を解消できない（f528 shot、f639 bounce、f670 bounce）。 | — / — / — |
| clip_044 | train | auto_events | unreturned / B +1Y / high | e007@f389 / e009@f508 | unknown / 保留 | terminal_landing_followed_by_contact、cause_abstention | rule:388:shot@f388、rule:467:bounce@f467、rule:509:bounce@f509、rule:518:shot@f518 | 規則の対応範囲・採点境界 | 成立した終端の後に採点内の打球候補があり、飛行と接触の順序が両立しない。 | — / — / — |
| clip_046 | train | oracle_v4 | other / A -1Y / high | e006@f331 / e007@f370 | unknown / 保留 | uncertain_contact、cause_abstention | e005@f299、e006@f331 | 終端・3D観測不足 | f331のボレーはV4でprobable。直接裏付けがなく終端のf370へつながらない。 | — / — / — |
| clip_046 | train | auto_events | other / A -1Y / high | e006@f331 / e007@f370 | unreturned / -1Y (A) | wrong_terminal_cause | rule:91:shot@f91、rule:136:bounce@f136、rule:301:shot@f301、rule:371:bounce@f371、rule:419:bounce@f419 | 自動イベントの欠落・誤り | GTのf331ボレーに対応する自動打球がない。f301打球をf371/f419バウンドにつなぎ、unreturnedとした。 | — / — / — |
| clip_048 | test | oracle_v4 | out_long / B +1Y / high | e016@f690 / e017@f813 | unknown / 保留 | serve_restart_tracking_gap、cause_abstention | e001@f124、e002@f173、e012@f535 | 終端・3D観測不足 | 試行終端から再開サーブまでに測定欠測があり、同じポイント内と確定できない。 | — / — / — |
| clip_048 | test | auto_events | out_long / B +1Y / high | e016@f690 / e017@f813 | unknown / 保留 | intercepted_before_bounce、cause_abstention | rule:124:shot@f124 | 自動イベントの欠落・誤り | サーブf124の後の自動列で接地前の接触を解消できない（f185 shot、f243 bounce、f292 bounce）。 | — / — / — |
| clip_049 | train | oracle_v4 | net_error / B +1Y / high | e015@f1010 / e016@f1053 | unknown / 保留 | serve_restart_tracking_gap、cause_abstention | e001@f140、e002@f175、e011@f853 | 終端・3D観測不足 | 試行終端から再開サーブまでに測定欠測があり、同じポイント内と確定できない。 | — / — / — |
| clip_049 | train | auto_events | net_error / B +1Y / high | e015@f1010 / e016@f1053 | unknown / 保留 | serve_restart_tracking_gap、cause_abstention | rule:142:shot@f142、rule:176:bounce@f176、rule:855:shot@f855 | 終端・3D観測不足 | 試行終端から再開サーブまでに測定欠測があり、同じポイント内と確定できない。 | — / — / — |
| clip_051 | train | auto_events | out_long / A +1Y / high | e004@f211 / e005@f257 | unknown / 保留 | contact_side_unknown、cause_abstention | rule:252:shot@f252 | 自動イベントの欠落・誤り | 自動打球f252の打球側が0（不明）。 | — / — / — |
| clip_052 | train | oracle_v4 | unknown / A +1Y / low | e007@f296 / — | unknown / 保留 | near_line | e007@f296 | 着地・ライン | f376の &#124;y&#124;=0.031 mでネット面の近傍。着地側・内外ともGTはunknown。 | — / — / — |
| clip_052 | train | auto_events | unknown / A +1Y / low | e007@f296 / — | unknown / 保留 | self_court_bounce | rule:300:shot@f300 | GT側の不確かさ | GTが着地側を確定できず、自動も同側バウンドとして保留。 | — / — / — |
| clip_053 | test | auto_events | unreturned / B -1Y / high | e008@f405 / e010@f516 | unknown / 保留 | no_decisive_contact、cause_abstention | rule:406:shot@f406 | 自動イベントの欠落・誤り | GTの第2バウンドf516が自動列にない。最後の候補は第1バウンド側のf470。 | — / — / — |
| clip_054 | train | auto_events | unreturned / B -1Y / high | e013@f662 / e015@f747 | unknown / 保留 | contact_side_unknown、cause_abstention | rule:730:shot@f730 | 自動イベントの欠落・誤り | 自動打球f730の打球側が0（不明）。 | — / — / — |
| clip_055 | train | oracle_v4 | out_long / A +1Y / high | e014@f579 / e015@f635 | unknown / 保留 | serve_restart_tracking_gap、cause_abstention | e001@f70、e002@f122、e011@f440 | 終端・3D観測不足 | 試行終端から再開サーブまでに測定欠測があり、同じポイント内と確定できない。 | — / — / — |
| clip_055 | train | auto_events | out_long / A +1Y / high | e014@f579 / e015@f635 | unknown / 保留 | intercepted_before_bounce、cause_abstention | rule:443:shot@f443 | 自動イベントの欠落・誤り | サーブf443の後の自動列で接地前の接触を解消できない（f542 shot、f581 shot、f613 shot）。 | — / — / — |
| clip_056 | test | oracle_v4 | net_error / A +1Y / high | e010@f659 / e011@f681 | unknown / 保留 | serve_restart_unknown_contact、cause_abstention | e001@f115、e002@f197、e003@f221、e007@f488 | 規則の対応範囲・採点境界 | 前試行と再開サーブの間に、デッドボールと確認できない接触または除外イベントがある。 | — / — / — |
| clip_056 | test | auto_events | net_error / A +1Y / high | e010@f659 / e011@f681 | unknown / 保留 | intercepted_before_bounce、cause_abstention | rule:487:shot@f487 | 自動イベントの欠落・誤り | サーブf487の後の自動列で接地前の接触を解消できない（f604 shot、f659 shot、f681 net）。 | — / — / — |
| clip_058 | train | oracle_v4 | net_error / A +1Y / high | e021@f672 / e022@f707 | unknown / 保留 | unknown_contact、cause_abstention | e015@f479 | 規則の対応範囲・採点境界 | 再サーブe015直後の除外バウンドe016を境界と扱う。終端のe022は後段にある。 | — / — / — |
| clip_059 | train | auto_events | unreturned / B +1Y / high | e007@f380 / e009@f449 | unknown / 保留 | terminal_landing_followed_by_contact、cause_abstention | rule:33:shot@f33、rule:123:bounce@f123、rule:135:bounce@f135、rule:139:shot@f139 | 規則の対応範囲・採点境界 | 成立した終端の後に採点内の打球候補があり、飛行と接触の順序が両立しない。 | — / — / — |
| clip_062 | train | oracle_v4 | unreturned / B +1Y / high | e006@f318 / — | unknown / 保留 | no_decisive_contact、cause_abstention | e006@f318 | 終端・3D観測不足 | V4に対応する第2バウンドがない。第1バウンドのみでは返球不成立を確定できない。 | — / — / — |
| clip_064 | test | oracle_v4 | net_error / B -1Y / high | e013@f1159 / e014@f1181 | unknown / 保留 | tracking_gap、cause_abstention | e005@f399、e007@f685 | 終端・3D観測不足 | 先行打球から続行先までの測定または時系列が連続しない。 | — / — / — |
| clip_064 | test | auto_events | net_error / B -1Y / high | e013@f1159 / e014@f1181 | unknown / 保留 | contact_side_unknown、cause_abstention | rule:410:shot@f410 | 自動イベントの欠落・誤り | 自動打球f410の打球側が0（不明）。 | — / — / — |
| clip_067 | train | oracle_v4 | unknown / A -1Y / low | — / — | unknown / 保留 | uncertain_contact | e007@f388、e008@f421 | 終端・3D観測不足 | 続行先の接触を含む観測が確実でないため、後続の飛行から勝者を決めない。 | — / — / — |
| clip_067 | train | auto_events | unknown / A -1Y / low | — / — | unknown / 保留 | service_fault_followed_by_return | rule:87:shot@f87、rule:90:bounce@f90、rule:195:shot@f195 | 自動イベントの欠落・誤り | V4の第1バウンドf176が自動で欠け、f90候補を採った後のf195打球と矛盾。 | — / — / — |
| clip_068 | train | auto_events | out_long / B +1Y / high | e008@f360 / e009@f416 | unknown / 保留 | contact_side_unknown、cause_abstention | rule:406:shot@f406 | 自動イベントの欠落・誤り | 自動打球f406の打球側が0（不明）。 | — / — / — |

## 終端時刻が異なった組

GTと推定の両方に時刻があり、フレームが違う組。差は推定−GT。上の誤確定・保留との重複を含む。

| クリップ | split | 入力 | GT終端 | 推定終端 | 差 [frame] | 差 [秒] |
|---|---|---|---|---|---|---|
| clip_002 | val | auto_events | e032@f1465 | rule:1466:bounce@f1466 | +1 | +0.017 |
| clip_005 | train | auto_events | e004@f252 | rule:253:net@f253 | +1 | +0.017 |
| clip_007 | train | auto_events | e005@f315 | rule:316:bounce@f316 | +1 | +0.017 |
| clip_014 | train | auto_events | e008@f411 | rule:408:net@f408 | -3 | -0.050 |
| clip_017 | train | auto_events | e005@f337 | rule:336:bounce@f336 | -1 | -0.017 |
| clip_018 | train | auto_events | e005@f365 | rule:364:bounce@f364 | -1 | -0.017 |
| clip_029 | val | auto_events | e020@f948 | rule:939:bounce@f939 | -9 | -0.150 |
| clip_032 | val | auto_events | e006@f397 | rule:396:bounce@f396 | -1 | -0.017 |
| clip_034 | train | auto_events | e021@f1055 | rule:1056:net@f1056 | +1 | +0.017 |
| clip_036 | train | auto_events | e006@f367 | rule:369:bounce@f369 | +2 | +0.033 |
| clip_042 | train | auto_events | e008@f369 | rule:370:net@f370 | +1 | +0.017 |
| clip_045 | val | auto_events | e004@f293 | rule:294:bounce@f294 | +1 | +0.017 |
| clip_046 | train | auto_events | e007@f370 | rule:419:bounce@f419 | +49 | +0.817 |
| clip_047 | val | auto_events | e018@f812 | rule:810:bounce@f810 | -2 | -0.033 |
| clip_057 | train | auto_events | e004@f197 | rule:199:net@f199 | +2 | +0.033 |
| clip_061 | train | auto_events | e007@f392 | rule:394:net@f394 | +2 | +0.033 |
| clip_063 | val | auto_events | e004@f269 | rule:267:net@f267 | -2 | -0.033 |
| clip_065 | train | auto_events | e005@f282 | rule:283:bounce@f283 | +1 | +0.017 |
