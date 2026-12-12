親からの補足（Issue にない事情）:

- 土台は #4506（PR #4533）。最善推定は `match-build run ... --best-estimate` で作り、出力は `<出力先>[local path]` に分かれる。両モードの保留は `python -m src.tennis_scene.analytics metrics compare-holds <strict の statistics.json> <最善推定の statistics.json>` で並べて数えられる。推定の記録は `EstimatedInput` を `Sample.with_estimates` で渡す。使い方は analytics README の「Best estimates and hold counts」にある。
- PR #4533 時点の match_001 69 クリップ・annotated_sequence の数え方: 全 3,304 セルのうち、保留理由を持つセルは strict で 2,777、最善推定で 2,722。理由ごとのセル数は PR #4533 本文の表にある。1 つのセルに複数の理由が付くことが多いので、理由を 1 つ消してもセルの保留はすぐには減らない。目標は親全体で 165 セル未満（5% 未満）。
- アクティブでないボールの区間（全カメラが `no_active_ball`）の扱いは #4506 で入った。ただし、match_001 の AI ボール注釈には `no_active_ball` の状態が 1 件もない。そのため、この試合の保留を減らす規則として当てにしない。
- #4508（幾何・当てはめ）、#4510（打者・選手・チーム）、#4511（得点・系列・統計）は並行して進み、同じファイル（`statistics.py`、`serve_analysis.py` など）に触れる。先にマージされたものがあれば main に追従し、strict の比較元もその時点の main にする。
- 実行環境: main の repo root で cpu 依存を入れた venv を使うと、1 回のビルドが約 20 分かかった。reviewed_sequence モードは 32 クリップに人の確認がなく入力待ちで止まるので使わない。`--database keep` の一時コンテナは、終わったら自分で消す。本番の Web DB には触れない。
- 公開 repo なので、選手名（match.json の sides の値など）を Issue・PR・コメントに書かない。AI 注釈の evidence の文（服装や外見の記述を含む）も PR に貼らない。

- #4506 で打点の保留が消えた結果、表にない保留理由が新たに現れた。この層で生じるため、次の規則で同じく埋める。親の判断（2026-12-13）で、表の 15 理由と同様にこの子で扱う。PR では表の理由と分けて件数を示す。

| 保留理由 | 最善推定（#4533 時点）のセル | 埋め方 |
|---|---:|---|
| `trajectory_coverage_gap` | 210 | 切れ目の前後の 3D で当てはめる（足りなければ補間する） |
| `net_stopped` | 18 | 着地のない打球として、着地に依存する値では対象外に回し、保留にしない |
| `serve_landing_course_boundary_spanned` | 12 | 中心値のコースに入れる |
| `serve_landing_outside_diagonal_half` | 12 | 中心値を対角の半面に寄せ、最も近いコースに入れる |

- 件数が増えた表の理由もある（`trajectory_time_unresolved` 350→490、`geometry_line_call_uncertain` 170→310、`contact_height_bin_unassigned` 149→175 など）。いずれもこれまで打点の保留に隠れていた分で、表の規則で埋める。
