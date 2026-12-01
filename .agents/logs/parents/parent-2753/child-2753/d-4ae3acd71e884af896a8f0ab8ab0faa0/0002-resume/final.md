train/valの旧保留77件を3Dで監査し、修正した規則v2を同じready PRへpushしました。HEADは `b91e832521a348585711d6f7d9cc351b1c695b5e` です。[PR #2827](https://github.com/Motoki0705/tennis-lab/pull/2827) · [CI起動記録](https://github.com/Motoki0705/tennis-lab/actions/runs/46225080629)

| 旧保留理由 | `oracle_v4` a/b/c | `auto_events` a/b/c |
|---|---:|---:|
| `serve_restart_unresolved` | 1/6/0 | — |
| `self_court_bounce` | 1/3/0 | 1/2/5 |
| `uncertain_contact` | 1/7/0 | — |
| `uncertain_landing` | 3/2/0 | — |
| `no_decisive_contact` | 3/0/0 | 3/0/0 |
| `same_side_or_unresolved_consecutive_contacts` | 1/0/0 | 4/0/0 |
| `tracking_gap` | 2/0/0 | — |
| `legal_serve_followed_by_serve` | 1/0/0 | — |
| `multiple_points_or_server_conflict` | 1/0/0 | — |
| `serve_contact_uncertain` | 1/0/0 | — |
| `contact_side_unknown` | — | 9/0/3 |
| `intercepted_before_bounce` | — | 3/0/0 |
| `serve_not_observed` | — | 1/0/2 |
| `service_fault_followed_by_return` | — | 1/9/1 |
| **計** | **15/18/0** | **22/11/11** |

- **a・根拠不足**　`clip_022` はサービス着地のマージンが−0.040 mで、0.15 mのラインガード内に残ります。
- **b・規則の抜け**　`clip_016` は3D反発前後に着地窓を絞るとロングを裏付けられ、第2サーブへ進めました。`clip_009` はテープ付近の減速と合法着地でレットを裏付け、同じサーブ番号で再開しました。`clip_007` は打者と初回バウンドがともに+Y側で、ネット面通過は着地後でした。
- **c・入力や座標条件の扱い**　`clip_038` などは、ネット直下の小さな±Yの揺れで停止を取りこぼしていました。ネット高と着地までの進行を使うよう修正しました。先に成立したアウトは、その後の打者側不明の候補より優先します。

各件のフレーム、3D座標、旧保留理由、再評価結果をPR本文とCSVに残しました。[77件の監査CSV](https://github.com/Motoki0705/tennis-lab/blob/b91e832521a348585711d6f7d9cc351b1c695b5e/outputs/point-outcome/audit/held-cases.csv)

| train/val 58点 | 勝者側coverage | 判定点の勝者一致 | 誤確定 |
|---|---:|---:|---:|
| `oracle_v4` | 25/58 → **39/58** | 25/25 → 39/39 | 0 → 0 |
| `auto_events` | 14/58 → **32/58** | 14/14 → 32/32 | 0 → 0 |

得点後スコアのP0・P1・P2完全一致件数は、(A)が **4・33・58**、(B) oracleが **1・7・25 → 1・7・39**、(B) 自動が **1・2・14 → 1・7・32** でした。全体の保留はoracleが33→19件、自動が44→26件です。[固定HEADの評価JSON](https://github.com/Motoki0705/tennis-lab/blob/b91e832521a348585711d6f7d9cc351b1c695b5e/outputs/point-outcome/development-v2.json)

回帰9件を追加し、PostgreSQL結合を含む238件が41.01秒で成功しました。pre-commitも通過しました。#2816は確認時点で未マージです。test split、終了原因GT、原因別F1と終端時刻誤差は次の評価に残しています。

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}