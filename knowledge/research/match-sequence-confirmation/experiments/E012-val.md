# E012 の val 独立再現

事前登録した4条件のうち、M1〜M3 の無介入での確定を保持する条件が未達だった。`clip_002` の終了原因が保留になり、M3 は両モードとも4/11から3/11に低下した。残る3条件は満たした。公式 `compare` も val で `adopt: false` を返した。 [事前登録](https://github.com/Motoki0705/tennis-lab/blob/70ae41dbc64c36778e943f4785361b1d2bd99fbf/knowledge/research/match-sequence-confirmation/experiments/E012.md#L50)

- 対照は main `8f0a000cd6501c2bf23d1c41e8c3b03bb2a35676`。両モードの全28条件で、[baseline.md](../baseline.md) の元になった保存済みの val 採点と一致した。保存版の実行 HEAD は `16c73a5be1147fadb89fbd0ad02cc0a50c4f6904`、正規化出力の SHA-256 は `c99954ef2defe6f6d85f05a53b6920895d9eefe4c1e094d2009fc87cb09c6577`。
- 候補は `d181425fe286e4f97dfaca7537799ee08d66fa56` の全有効設定。軌道誤差 0.12 m、軌道残差加速度 800 m/s²、1クリップ1得点、着地判定余裕 0.12 m、接触探索 ±3 フレーム、バウンド後の鉛直減速度の上限 54.0 m/s²。
- 全69クリップで試合経路を推定し、採点・出力の範囲は val 11クリップ。両モードを同じバッチで計測した。採点記録では対照と候補それぞれにバッチが1件あり、各バッチの28条件すべてで val v2 の採点が1回完了した。

## 観測

### 事前登録の4条件

集計と点別の変化は `unconstrained` と `match_complete` で一致した。

| 条件 | 対照 → E012 | 判定 |
|---|---|---|
| 1. 新版の無介入の正しい確定を保持 | M1 5→5/11、M2 5→5/11、M3 4→3/11。終了原因の確定を1点失った | 未達 |
| 2. 無介入・全劣化条件の誤確定が増えない | 各モード6→0件。対照の内訳は E4 ±2フレームの seed 42・43・44 で2・1・3件。他条件は0件 | 達成 |
| 3. M4 の保持 | E4 は全6条件で0→5/5。B5 の3 seed平均は 0.1% で26.67→66.67%、0.25% で20→60% | 達成 |
| 4. スコア包含と正解経路 | 各モードの全14条件で包含11/11。経路がつながる条件は11/14→14/14。対照で経路がなかったのは E4 ±2フレームの3 seed | 達成 |

### M4 の各条件

列内は seed 42・43・44 の順。

| 条件 | 対照の保持 | E012 の保持 |
|---|---|---|
| B5 0.1% | 2/5・1/5・1/5 | 4/5・2/5・4/5 |
| B5 0.25% | 1/5・1/5・1/5 | 4/5・2/5・3/5 |
| E4 ±1フレーム | 0/5・0/5・0/5 | 5/5・5/5・5/5 |
| E4 ±2フレーム | 0/5・0/5・0/5 | 5/5・5/5・5/5 |

### E008 の適用

候補の全28条件で、E008 の狭い着地余裕を使った判定が `in` を返した val のサーブは0件だった。確認は本評価と同じ推定内の着地判定で行った。E008 の適用による誤確定も0件だった。

### 点別の差

両モードで共通の115行。1条件・1クリップ・1項目を1件として、各モードで新たに正しく確定した項目は643件、確定から保留に変わった項目は14件、候補の誤確定は0件。表は差があったクリップをすべて含む。`attempt[i]` は参照上の試行を0から数えた項目。

| 条件 | val クリップ | 新しく正しく確定 | 新しく保留 | 候補の誤確定 |
|---|---|---|---|---|
| `B-control` | `video_000/clip_002` | — | `attempt[1].result`, `point_end_within_window`, `terminal_cause`, `winner_side` | — |
| `B-control` | `video_000/clip_012` | — | `point_end_within_window` | — |
| `B-control` | `video_000/clip_032` | — | `point_end_within_window` | — |
| `B5-0.001-s42` | `video_000/clip_002` | `score_after`, `score_before`, `scored_transition`, `winner_team` | — | — |
| `B5-0.001-s42` | `video_000/clip_012` | `games_after`, `games_before`, `score_after`, `score_before`, `scored_transition`, `winner_side`, `winner_team` | — | — |
| `B5-0.001-s42` | `video_000/clip_022` | `games_after`, `games_before` | — | — |
| `B5-0.001-s42` | `video_000/clip_023` | `games_after`, `games_before` | — | — |
| `B5-0.001-s42` | `video_000/clip_024` | `games_after`, `games_before`, `score_after` | — | — |
| `B5-0.001-s42` | `video_000/clip_029` | `games_after`, `games_before`, `score_before` | — | — |
| `B5-0.001-s42` | `video_000/clip_032` | `games_after`, `games_before`, `score_after`, `score_before`, `scored_transition` | `point_end_within_window` | — |
| `B5-0.001-s42` | `video_000/clip_033` | `games_after`, `games_before`, `score_after`, `score_before`, `scored_transition` | — | — |
| `B5-0.001-s42` | `video_000/clip_045` | `games_after`, `games_before`, `score_before` | — | — |
| `B5-0.001-s42` | `video_000/clip_047` | `games_after`, `games_before` | — | — |
| `B5-0.001-s43` | `video_000/clip_012` | `games_after`, `score_after` | — | — |
| `B5-0.001-s43` | `video_000/clip_022` | `games_after`, `games_before` | — | — |
| `B5-0.001-s43` | `video_000/clip_023` | `games_after`, `games_before` | — | — |
| `B5-0.001-s43` | `video_000/clip_024` | `games_after`, `games_before`, `score_after` | — | — |
| `B5-0.001-s43` | `video_000/clip_029` | `games_after`, `games_before`, `score_before` | — | — |
| `B5-0.001-s43` | `video_000/clip_032` | `games_after`, `games_before`, `score_after`, `score_before`, `scored_transition` | `point_end_within_window` | — |
| `B5-0.001-s43` | `video_000/clip_033` | `games_after`, `games_before`, `score_after`, `score_before`, `scored_transition`, `winner_side`, `winner_team` | — | — |
| `B5-0.001-s43` | `video_000/clip_045` | `games_after`, `games_before`, `score_before` | — | — |
| `B5-0.001-s43` | `video_000/clip_047` | `games_after`, `games_before` | — | — |
| `B5-0.001-s44` | `video_000/clip_002` | `score_after`, `score_before`, `scored_transition`, `winner_team` | — | — |
| `B5-0.001-s44` | `video_000/clip_012` | `games_before` | — | — |
| `B5-0.001-s44` | `video_000/clip_032` | — | `point_end_within_window` | — |
| `B5-0.001-s44` | `video_000/clip_033` | `winner_side`, `winner_team` | — | — |
| `B5-0.001-s44` | `video_000/clip_045` | `games_after`, `games_before`, `score_before` | — | — |
| `B5-0.001-s44` | `video_000/clip_047` | `attempt[1].result`, `games_after`, `games_before`, `point_end_within_window`, `terminal_cause`, `winner_side`, `winner_team` | — | — |
| `B5-0.0025-s42` | `video_000/clip_002` | `score_after`, `score_before`, `scored_transition`, `winner_team` | — | — |
| `B5-0.0025-s42` | `video_000/clip_012` | `games_after`, `games_before`, `score_after`, `score_before`, `scored_transition`, `winner_side`, `winner_team` | — | — |
| `B5-0.0025-s42` | `video_000/clip_022` | `games_after`, `games_before` | — | — |
| `B5-0.0025-s42` | `video_000/clip_023` | `games_after`, `games_before` | — | — |
| `B5-0.0025-s42` | `video_000/clip_024` | `games_after`, `games_before`, `score_after` | — | — |
| `B5-0.0025-s42` | `video_000/clip_029` | `games_after`, `games_before`, `score_before` | — | — |
| `B5-0.0025-s42` | `video_000/clip_032` | `games_after`, `games_before`, `score_after`, `score_before`, `scored_transition` | `point_end_within_window` | — |
| `B5-0.0025-s42` | `video_000/clip_033` | `games_after`, `games_before`, `score_after`, `score_before`, `scored_transition`, `winner_side`, `winner_team` | — | — |
| `B5-0.0025-s42` | `video_000/clip_045` | `games_after`, `games_before`, `score_before` | — | — |
| `B5-0.0025-s42` | `video_000/clip_047` | `games_after`, `games_before` | — | — |
| `B5-0.0025-s43` | `video_000/clip_012` | `games_after`, `score_after` | — | — |
| `B5-0.0025-s43` | `video_000/clip_022` | `games_after`, `games_before` | — | — |
| `B5-0.0025-s43` | `video_000/clip_023` | `games_after`, `games_before` | — | — |
| `B5-0.0025-s43` | `video_000/clip_024` | `games_after`, `games_before`, `score_after` | — | — |
| `B5-0.0025-s43` | `video_000/clip_029` | `games_after`, `games_before`, `score_before` | — | — |
| `B5-0.0025-s43` | `video_000/clip_032` | `attempt[0].result`, `games_after`, `games_before`, `score_after`, `score_before`, `scored_transition`, `terminal_cause` | — | — |
| `B5-0.0025-s43` | `video_000/clip_033` | `games_after`, `games_before`, `score_after`, `score_before`, `scored_transition`, `winner_side`, `winner_team` | — | — |
| `B5-0.0025-s43` | `video_000/clip_045` | `games_after`, `games_before`, `score_before` | — | — |
| `B5-0.0025-s43` | `video_000/clip_047` | `games_after`, `games_before` | — | — |
| `B5-0.0025-s44` | `video_000/clip_002` | `score_after` | — | — |
| `B5-0.0025-s44` | `video_000/clip_012` | `games_before` | — | — |
| `B5-0.0025-s44` | `video_000/clip_032` | — | `point_end_within_window` | — |
| `B5-0.0025-s44` | `video_000/clip_033` | `winner_side`, `winner_team` | — | — |
| `B5-0.0025-s44` | `video_000/clip_045` | `games_after`, `games_before`, `score_before` | — | — |
| `B5-0.0025-s44` | `video_000/clip_047` | `attempt[1].result`, `games_after`, `games_before`, `point_end_within_window`, `terminal_cause`, `winner_side`, `winner_team` | — | — |
| `E-control` | `video_000/clip_002` | — | `attempt[1].result`, `winner_side` | — |
| `E-control` | `video_000/clip_032` | — | `point_end_within_window` | — |
| `E4-1-s42` | `video_000/clip_002` | `score_after`, `score_before`, `scored_transition`, `winner_team` | — | — |
| `E4-1-s42` | `video_000/clip_012` | `attempt[0].result`, `attempt[1].number`, `attempt[1].replay_index`, `attempt[1].result`, `games_after`, `games_before`, `point_end_within_window`, `score_after`, `score_before`, `scored_transition`, `terminal_cause`, `winner_side`, `winner_team` | — | — |
| `E4-1-s42` | `video_000/clip_022` | `games_after`, `games_before` | — | — |
| `E4-1-s42` | `video_000/clip_023` | `attempt[1].result`, `attempt[2].number`, `attempt[2].replay_index`, `games_after`, `games_before` | — | — |
| `E4-1-s42` | `video_000/clip_024` | `attempt[0].result`, `games_after`, `games_before`, `score_after` | — | — |
| `E4-1-s42` | `video_000/clip_029` | `attempt[0].fault_cause`, `attempt[0].result`, `attempt[1].number`, `attempt[1].replay_index`, `games_after`, `games_before`, `score_before` | — | — |
| `E4-1-s42` | `video_000/clip_032` | `attempt[0].result`, `games_after`, `games_before`, `point_end_within_window`, `score_after`, `score_before`, `scored_transition`, `terminal_cause`, `winner_side`, `winner_team` | — | — |
| `E4-1-s42` | `video_000/clip_033` | `attempt[0].result`, `games_after`, `games_before`, `score_after`, `score_before`, `scored_transition`, `winner_side`, `winner_team` | — | — |
| `E4-1-s42` | `video_000/clip_045` | `games_after`, `games_before`, `score_before` | — | — |
| `E4-1-s42` | `video_000/clip_047` | `attempt[1].result`, `games_after`, `games_before`, `point_end_within_window`, `terminal_cause`, `winner_side`, `winner_team` | — | — |
| `E4-1-s43` | `video_000/clip_002` | `attempt[1].result`, `point_end_within_window`, `score_after`, `score_before`, `scored_transition`, `terminal_cause`, `winner_side`, `winner_team` | — | — |
| `E4-1-s43` | `video_000/clip_012` | `attempt[0].result`, `attempt[1].number`, `attempt[1].replay_index`, `attempt[1].result`, `games_after`, `games_before`, `score_after`, `score_before`, `scored_transition`, `terminal_cause`, `winner_side`, `winner_team` | — | — |
| `E4-1-s43` | `video_000/clip_022` | `games_after`, `games_before` | — | — |
| `E4-1-s43` | `video_000/clip_023` | `attempt[0].fault_cause`, `attempt[0].result`, `attempt[1].number`, `attempt[1].replay_index`, `attempt[1].result`, `attempt[2].number`, `attempt[2].replay_index`, `games_after`, `games_before` | — | — |
| `E4-1-s43` | `video_000/clip_024` | `attempt[0].result`, `games_after`, `games_before`, `score_after` | — | — |
| `E4-1-s43` | `video_000/clip_029` | `attempt[0].fault_cause`, `attempt[0].result`, `attempt[1].number`, `attempt[1].replay_index`, `games_after`, `games_before`, `score_before` | — | — |
| `E4-1-s43` | `video_000/clip_032` | `attempt[0].result`, `games_after`, `games_before`, `point_end_within_window`, `score_after`, `score_before`, `scored_transition`, `terminal_cause`, `winner_side`, `winner_team` | — | — |
| `E4-1-s43` | `video_000/clip_033` | `attempt[0].result`, `games_after`, `games_before`, `score_after`, `score_before`, `scored_transition`, `winner_side`, `winner_team` | — | — |
| `E4-1-s43` | `video_000/clip_045` | `games_after`, `games_before`, `score_before` | — | — |
| `E4-1-s43` | `video_000/clip_047` | `attempt[1].result`, `games_after`, `games_before`, `point_end_within_window`, `terminal_cause`, `winner_side`, `winner_team` | — | — |
| `E4-1-s44` | `video_000/clip_002` | `score_after`, `score_before`, `scored_transition`, `winner_team` | — | — |
| `E4-1-s44` | `video_000/clip_012` | `attempt[0].result`, `attempt[1].number`, `attempt[1].replay_index`, `attempt[1].result`, `games_after`, `games_before`, `score_after`, `score_before`, `scored_transition`, `terminal_cause`, `winner_side`, `winner_team` | — | — |
| `E4-1-s44` | `video_000/clip_022` | `games_after`, `games_before` | — | — |
| `E4-1-s44` | `video_000/clip_023` | `attempt[0].fault_cause`, `attempt[0].result`, `attempt[1].number`, `attempt[1].replay_index`, `attempt[1].result`, `attempt[2].number`, `attempt[2].replay_index`, `games_after`, `games_before` | — | — |
| `E4-1-s44` | `video_000/clip_024` | `attempt[0].result`, `games_after`, `games_before`, `score_after` | — | — |
| `E4-1-s44` | `video_000/clip_029` | `attempt[0].fault_cause`, `attempt[0].result`, `attempt[1].number`, `attempt[1].replay_index`, `games_after`, `games_before`, `score_before` | — | — |
| `E4-1-s44` | `video_000/clip_032` | `attempt[0].result`, `games_after`, `games_before`, `score_after`, `score_before`, `scored_transition`, `terminal_cause`, `winner_side`, `winner_team` | — | — |
| `E4-1-s44` | `video_000/clip_033` | `attempt[0].result`, `games_after`, `games_before`, `score_after`, `score_before`, `scored_transition`, `winner_side`, `winner_team` | — | — |
| `E4-1-s44` | `video_000/clip_045` | `games_after`, `games_before`, `score_before` | — | — |
| `E4-1-s44` | `video_000/clip_047` | `attempt[1].result`, `games_after`, `games_before`, `point_end_within_window`, `terminal_cause`, `winner_side`, `winner_team` | — | — |
| `E4-2-s42` | `video_000/clip_002` | `attempt[1].result`, `point_end_within_window`, `score_after`, `score_before`, `scored_transition`, `terminal_cause`, `winner_side`, `winner_team` | — | — |
| `E4-2-s42` | `video_000/clip_012` | `attempt[0].result`, `attempt[1].number`, `attempt[1].replay_index`, `attempt[1].result`, `games_after`, `games_before`, `point_end_within_window`, `score_after`, `score_before`, `scored_transition`, `terminal_cause`, `winner_side`, `winner_team` | — | — |
| `E4-2-s42` | `video_000/clip_022` | `attempt[0].number`, `attempt[0].replay_index`, `attempt[0].server_side`, `game_boundary`, `games_after`, `games_before`, `point_start_within_window`, `server_team` | — | — |
| `E4-2-s42` | `video_000/clip_023` | `attempt[0].fault_cause`, `attempt[0].result`, `attempt[1].number`, `attempt[1].replay_index`, `attempt[1].result`, `attempt[1].server_side`, `attempt[2].number`, `attempt[2].replay_index`, `attempt[2].server_side`, `games_after`, `games_before`, `server_team` | — | — |
| `E4-2-s42` | `video_000/clip_024` | `attempt[0].number`, `attempt[0].replay_index`, `attempt[0].result`, `attempt[0].server_side`, `game_boundary`, `games_after`, `games_before`, `point_start_within_window`, `score_after`, `server_side`, `server_team`, `service_court` | — | — |
| `E4-2-s42` | `video_000/clip_029` | `attempt[0].fault_cause`, `attempt[0].number`, `attempt[0].replay_index`, `attempt[0].result`, `attempt[0].server_side`, `attempt[1].number`, `attempt[1].replay_index`, `games_after`, `games_before`, `point_start_within_window`, `score_before`, `server_team` | — | — |
| `E4-2-s42` | `video_000/clip_032` | `attempt[0].result`, `game_boundary`, `games_after`, `games_before`, `point_end_within_window`, `score_after`, `score_before`, `scored_transition`, `terminal_cause`, `winner_side`, `winner_team` | — | — |
| `E4-2-s42` | `video_000/clip_033` | `attempt[0].number`, `attempt[0].replay_index`, `attempt[0].result`, `attempt[0].server_side`, `game_boundary`, `games_after`, `games_before`, `point_start_within_window`, `score_after`, `score_before`, `scored_transition`, `server_side`, `server_team`, `service_court`, `winner_side`, `winner_team` | — | — |
| `E4-2-s42` | `video_000/clip_045` | `attempt[0].number`, `attempt[0].replay_index`, `attempt[0].server_side`, `game_boundary`, `games_after`, `games_before`, `point_start_within_window`, `score_before`, `server_side`, `server_team`, `service_court` | — | — |
| `E4-2-s42` | `video_000/clip_047` | `attempt[1].result`, `games_after`, `games_before`, `point_end_within_window`, `terminal_cause`, `winner_side`, `winner_team` | — | — |
| `E4-2-s43` | `video_000/clip_002` | `attempt[1].result`, `attempt[1].server_side`, `point_end_within_window`, `score_after`, `score_before`, `scored_transition`, `terminal_cause`, `winner_side`, `winner_team` | — | — |
| `E4-2-s43` | `video_000/clip_012` | `attempt[0].result`, `attempt[1].number`, `attempt[1].replay_index`, `attempt[1].result`, `attempt[1].server_side`, `games_after`, `games_before`, `score_after`, `score_before`, `scored_transition`, `terminal_cause`, `winner_side`, `winner_team` | — | — |
| `E4-2-s43` | `video_000/clip_022` | `attempt[1].server_side`, `games_after`, `games_before` | — | — |
| `E4-2-s43` | `video_000/clip_023` | `attempt[1].number`, `attempt[1].replay_index`, `attempt[1].result`, `attempt[1].server_side`, `attempt[2].replay_index`, `games_after`, `games_before` | — | — |
| `E4-2-s43` | `video_000/clip_024` | `attempt[0].number`, `attempt[0].replay_index`, `attempt[0].result`, `attempt[0].server_side`, `game_boundary`, `games_after`, `games_before`, `point_start_within_window`, `score_after`, `server_side`, `server_team`, `service_court` | — | — |
| `E4-2-s43` | `video_000/clip_029` | `attempt[0].fault_cause`, `attempt[0].result`, `attempt[1].number`, `attempt[1].replay_index`, `games_after`, `games_before`, `score_before` | — | — |
| `E4-2-s43` | `video_000/clip_032` | `attempt[0].result`, `games_after`, `games_before`, `point_end_within_window`, `score_after`, `score_before`, `scored_transition`, `terminal_cause`, `winner_side`, `winner_team` | — | — |
| `E4-2-s43` | `video_000/clip_033` | `attempt[0].result`, `games_after`, `games_before`, `score_after`, `score_before`, `scored_transition`, `winner_side`, `winner_team` | — | — |
| `E4-2-s43` | `video_000/clip_045` | `games_after`, `games_before`, `score_before` | — | — |
| `E4-2-s43` | `video_000/clip_047` | `attempt[1].result`, `games_after`, `games_before`, `point_end_within_window`, `terminal_cause`, `winner_side`, `winner_team` | — | — |
| `E4-2-s44` | `video_000/clip_002` | `attempt[1].result`, `point_end_within_window`, `score_after`, `score_before`, `scored_transition`, `terminal_cause`, `winner_side`, `winner_team` | — | — |
| `E4-2-s44` | `video_000/clip_012` | `attempt[0].number`, `attempt[0].replay_index`, `attempt[0].result`, `attempt[0].server_side`, `attempt[1].replay_index`, `attempt[1].result`, `games_after`, `games_before`, `point_start_within_window`, `score_after`, `score_before`, `scored_transition`, `winner_side`, `winner_team` | — | — |
| `E4-2-s44` | `video_000/clip_022` | `attempt[0].number`, `attempt[0].replay_index`, `attempt[0].server_side`, `games_after`, `games_before`, `point_start_within_window` | — | — |
| `E4-2-s44` | `video_000/clip_023` | `attempt[1].number`, `attempt[1].replay_index`, `attempt[1].result`, `attempt[1].server_side`, `attempt[2].number`, `attempt[2].replay_index`, `attempt[2].server_side`, `games_after`, `games_before` | — | — |
| `E4-2-s44` | `video_000/clip_024` | `attempt[0].number`, `attempt[0].replay_index`, `attempt[0].result`, `attempt[0].server_side`, `game_boundary`, `games_after`, `games_before`, `point_start_within_window`, `score_after`, `server_side`, `server_team`, `service_court` | — | — |
| `E4-2-s44` | `video_000/clip_029` | `attempt[0].fault_cause`, `attempt[0].result`, `attempt[1].number`, `attempt[1].replay_index`, `games_after`, `games_before`, `score_before` | — | — |
| `E4-2-s44` | `video_000/clip_032` | `attempt[0].result`, `games_after`, `games_before`, `score_after`, `score_before`, `scored_transition`, `terminal_cause`, `winner_side`, `winner_team` | — | — |
| `E4-2-s44` | `video_000/clip_033` | `attempt[0].result`, `games_after`, `games_before`, `score_after`, `score_before`, `scored_transition`, `winner_side`, `winner_team` | — | — |
| `E4-2-s44` | `video_000/clip_045` | `attempt[0].number`, `attempt[0].replay_index`, `attempt[0].server_side`, `game_boundary`, `games_after`, `games_before`, `point_start_within_window`, `score_before`, `server_side`, `server_team`, `service_court` | — | — |
| `E4-2-s44` | `video_000/clip_047` | `attempt[1].result`, `games_after`, `games_before`, `point_end_within_window`, `terminal_cause`, `winner_side`, `winner_team` | — | — |

### 実行証拠

ローカルジョブ `20261205T024416Z_da5c8db32e05_e012-val-once` は1,049.634秒、終了値0。固定の確認評価に `--terminal-mode unconstrained --terminal-mode match_complete --split val` を渡した。対照では `variable_points`、候補で `--clip-policy one_point_per_clip` と固定の E012 推定設定を使った。公式の `compare` は保存済みの2出力を比較した。

1条件の最大壁時計とピーク RSS は対照が20.65秒・1,040,028 KiB、候補が19.56秒・977,964 KiB。

| 保存出力のファイル名 | SHA-256 |
|---|---|
| `baseline.json` | `a62c1347ebd72910a0e6b48e1a51aebebad32ae8175842dba6fc7dbf4d3eafc7` |
| `e012.json` | `d883dee6978873d0c82696ba2214994e86c9215e6a7c876b86210bb7fa26da91` |
| `compare.json` | `abe438a4ad8ef0290dbb10707ac2f2a8cc51c1ffe18968936b2adba904380ed5` |
| `baseline-verification.json` | `14462938b29bf833a667f82243c9ae60a84fed844b9288f4fe0ebd6ad36ae0d2` |
| `judgment.json` | `278e6ba7880b2f2e24047c195faff37ae45a7105138cb9e02792a2cae7f8077a` |
| `point-changes.json` | `930f10ad53b4b819224051d3ec42f6b4040725be3370e92b153290c2b46734cf` |
| `baseline-phases.jsonl` | `d8a9947d765b422496ff2da7f6a13d62f03d2fddb7a656aba6f1f2db5ff0bbac` |
| `e012-phases.jsonl` | `7e8879f4c9de567d5335d8dc4475732f19b2bfbf88881c679c5f10098f29073d` |

## 解釈

勝者 A/B の保持と経路は改善したが、終了原因の確定を1点失ったので E012 の独立再現は未達。無介入の `clip_002` には `serve_restart_unresolved` と `unobserved_point_completion` が記録された。次の原因調査の対象は train のサーブ再開判定になる。
