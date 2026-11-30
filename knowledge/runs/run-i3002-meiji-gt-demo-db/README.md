# Meiji v5 のデモ用 GT 統計 DB

対象は `meiji_4cam/video_000` の multiview-v5 全69クリップ（train 47、val 11、test 11）。クリップ境界を既知とし、GT で確認済みスコアと注釈の選手連結を使った。実装の CLI は C5 と同じ取り込み・打者帰属・幾何・選手連結・終了原因ラベル取込を使用した。 [C5 #2939](https://github.com/Motoki0705/tennis-lab/issues/2939) · [C2 の再現](../run-i2935-v5-analytics-modes/README.md#再現)

## 成果物と確認

| 項目 | 実測 |
|---|---|
| ダンプ | 実装 worktree 相対 `outputs/c8-gt-max-demo-db/v1/meiji_4cam_video_000_gt.sql` |
| 形式・サイズ | PostgreSQL 17.12、Alembic `0008`、plain SQL、15,940,593 バイト |
| ダンプの SHA-256 | `a3369fc774e3aeb62fb21d3cb852b4712d515deb855e8f0228f67ec95bedf97d` |
| 統計 CSV の照合 | 全3,292行・全列・UTC・ID順、元 DB と `template0` から作った復元 DB でバイト一致。11,202,834 バイト、SHA-256 `d57f0d66984b638295f666e73c478572eadb37adaf647d8987667381372a4055` |
| 参照照合 | 方針・種別・出典が全3,292セルに存在。GT ラベル参照12,930件の ID・確信度・出典と、観測着地の S4 参照11,476件が一致 |
| 4視点 | 69本それぞれに4カメラのリリース相対パスと元動画のフレーム範囲。276ファイルが手元のリリースに存在 |
| デモ用 README | 実装 worktree 相対 `outputs/c8-gt-max-demo-db/v1/README.md`。復元先で試合・クリップ・ポイント、4視点、統計・出典の SQL 例を実行 |
| 実装 HEAD | `0235d47cabbe043bdea9f9d4b024af6cb7b143aa` |

同じ試合コンテキストに2世代を保存した。デモ用は `4fb87ffd6d05ba5bbda7fb95fbc85ce8042319d7ec23ecbdf758a3344760d0c9`、高確信の比較用は `fa4193ca201ed4534d979ca7b91515e53ec015285b374b3b4877ba2471d06c6f`。`metric_snapshots.filters->>'generation'` で選ぶ。復元先からも `metrics evidence` が元 DB と同じ JSON を返した（終了原因のセル2129、幾何候補のセル2933）。 [実装 PR #3007](https://github.com/Motoki0705/tennis-lab/pull/3007)

## 入力と方針

| ピン | SHA-256 |
|---|---|
| multiview-v5 `manifest.json` | `50851e22503254c75f3cff9d60450c4c21f03f26c9bb51e9e82f2259d0c830e7` |
| multiview-v5 `SHA256SUMS` | `d9a1d0ce37955b811ee4550d9f4839bd0007ae891faba60a6653df98a8fa6e0b` |
| Clip Studio `projects.json` | `950cf57ec383aec1899898c01b43f3fb549732c1becc0383441d24f7a73a94d0` |
| C2 の試合設定（照合用） | `278a0d9b7af3de4c5ea09272decfa12239a34cd4d4419390e2e3e951a1e56f79` |
| v5 の注釈選手連結 | `d9e06fe0fe2b0f8785b299e43bfbc57711d655375b08724c110fb3bb021f17fa` |
| `terminal_cause_gt.v1.json` | `6e95776e4fb5aefbc3faa105898d2a65d32497842e59e87beb099c15d8abca02` |
| `observations_v1/serves.tsv` | `95e39faefa2e6b18fde183207805982e4cede751216139303ddc4848dbb177b1` |

ソフトテニスの9ゲームマッチ、ダブルス、初期スコア `games=[0,0]`・`points=[0,0]`、初回サーバー A、開始時の A はコート `+Y`。GT では試合設定・スコアを `projects.json` の確認済み台帳から読む。終端とサーブ試行は v1 のケースを取り込み、両世代が `ai_draft`、`human_reviewed`、`human_corrected` を許可する。固定ラベルの内訳は確信度 high 58件・medium 0件・low 11件、出典は AI 下書き68件・人間の修正1件。最大化世代の `low` は全確信度を許可し、中・低確信が分母や結果を支えたスカラーを `reference` とする。 [C1 のラベル](../run-i2753-terminal-cause-gt/README.md) · [試合設定](../run-i2935-v5-analytics-modes/match-settings.json)

S4 の決定的な幾何判定は `conditional.landing_geometry_out_rate` に参考推定284セルとして入った。確認済み着地を対象とする `conditional.landing_out_rate` では、結果依存の証拠は区間に入る。全セルの集計は `estimate_kind` で行い、出典は `source_ids` と `filters.confirmation_evidence` で監査した。最大化世代で中・低確信を分母の証拠として使った確定スカラーは0件。セル単位のラベル一覧には、実際の分子・分母に入らなかった候補の出典も含まれる。 [集計と保留理由の件数](metrics.json)

## 指標ごとのセル数

各欄は **確定／参考推定／上下限／算出不可** の順です。両方で同じ32指標・1,646セルを比較しています。C5 の3モード共通セルの集計は、比較対象の取り方が異なります。

| 指標 | high のみ | 最大化 |
|---|---:|---:|
| `conditional.landing_geometry_out_rate` | 0/284/0/4 | 0/284/0/4 |
| `conditional.landing_out_rate` | 0/0/284/4 | 0/0/284/4 |
| `conditional.landing_point_win_rate` | 71/0/0/1 | 62/9/0/1 |
| `conditional.point_win_rate` | 121/0/0/23 | 110/11/0/23 |
| `conditional.shot_error_rate` | 0/0/181/299 | 0/0/183/297 |
| `game.return_win_rate` | 3/0/0/1 | 3/0/0/1 |
| `game.service_win_rate` | 3/0/0/1 | 3/0/0/1 |
| `point.forced_error_count` | 0/0/0/4 | 0/0/0/4 |
| `point.played_count` | 4/0/0/0 | 4/0/0/0 |
| `point.terminal_cause_count` | 28/0/0/0 | 0/28/0/0 |
| `point.unforced_error_count` | 0/0/0/4 | 0/0/0/4 |
| `point.win_rate` | 4/0/0/0 | 4/0/0/0 |
| `rally.completed_shot_count` | 32/0/0/37 | 32/2/0/35 |
| `rally.contact_count` | 32/0/0/37 | 32/2/0/35 |
| `return.in_play_rate` | 0/0/4/4 | 0/0/4/4 |
| `return.point_win_rate` | 4/0/0/4 | 4/0/0/4 |
| `score.break_point_conversion_rate` | 4/0/0/0 | 4/0/0/0 |
| `score.break_point_saved_rate` | 4/0/0/0 | 4/0/0/0 |
| `score.game_point_conversion_rate` | 4/0/0/0 | 4/0/0/0 |
| `score.match_point_conversion_rate` | 2/0/0/2 | 2/0/0/2 |
| `serve.ace_count` | 8/0/0/0 | 2/6/0/0 |
| `serve.ace_rate` | 2/0/6/0 | 2/0/6/0 |
| `serve.double_fault_count` | 8/0/0/0 | 2/6/0/0 |
| `serve.double_fault_rate` | 2/0/6/0 | 2/0/6/0 |
| `serve.first_in_rate` | 0/0/8/0 | 0/0/8/0 |
| `serve.first_point_win_rate` | 0/0/8/0 | 0/0/8/0 |
| `serve.point_win_rate` | 8/0/0/0 | 8/0/0/0 |
| `serve.second_point_win_rate` | 4/0/0/4 | 1/3/0/4 |
| `shot.count` | 8/0/0/0 | 4/4/0/0 |
| `shot.terminal_error_rate` | 0/0/8/0 | 0/0/8/0 |
| `shot.type_share` | 64/0/0/0 | 32/32/0/0 |
| `shot.unreturned_point_count` | 8/0/0/0 | 0/8/0/0 |
| **合計** | **428/284/505/429** | **321/395/507/423** |

高確信のみで空欄だった6セルのうち、ラリーの4セルは参考推定、打球エラー率の2セルは上下限になりました。107セルは確定から参考推定へ移りました。終了原因を読める点は58から62、打球数を読める点は32から34に増えました。

## 今後、注釈またはモデルで埋める項目

最大化世代で空欄を含む全15指標です。一つのセルに複数の保留理由が付く場合があります。

| 指標 | 空欄 | 必要な証拠／対象機会 |
|---|---:|---|
| `conditional.landing_geometry_out_rate` | 4 | 最初の着地順序、ゾーン境界をまたぐ観測、追跡欠損。着地フレームと位置の注釈、または着地とその誤差を推定するモデル。 |
| `conditional.landing_out_rate` | 4 | 同じ着地・ゾーンの欠損に加え、率のスカラーに必要な両側のライン判定。対象着地を一律に判定した注釈。 |
| `conditional.landing_point_win_rate` | 1 | 着地の対象ゾーンまたはポイント所属が保留。着地とポイント境界・打球列の注釈。 |
| `conditional.point_win_rate` | 23 | 打点高のビン、打球の確実性、ポイント境界または選手・ペア帰属。打球時刻・打点・境界・帰属の注釈や推定。 |
| `conditional.shot_error_rate` | 297 | 打球役割、打点高、接触と結果、試行番号、選手・ペア帰属。対象の打球を結果にかかわらず確認する注釈や推定。110セルは対象単位のない条件。 |
| `game.return_win_rate` | 1 | 対象ペアとゲームの A/B 対応が未解決。ゲーム内の選手・ペア割当の確認。 |
| `game.service_win_rate` | 1 | 対象ペアとゲームの A/B 対応が未解決。ゲーム内の選手・ペア割当の確認。 |
| `point.forced_error_count` | 4 | ポイントごとの強制・非強制ミスの評価。対象ペアにはポイント参加の確認も必要。 |
| `point.unforced_error_count` | 4 | ポイントごとの強制・非強制ミスの評価。対象ペアにはポイント参加の確認も必要。 |
| `rally.completed_shot_count` | 35 | 合法サーブから点の終端までの連続した打球列が不足。点の終端フレーム・打球時刻と順序・各打球の成立を注釈または推定する。 |
| `rally.contact_count` | 35 | 合法サーブから点の終端までの連続した打球列が不足。点の終端フレーム・打球時刻と順序を注釈または推定する。 |
| `return.in_play_rate` | 4 | ダブルスの選手別レシーブ担当が未指定。各点の担当者と、合法サーブに対する返球結果を確認する。 |
| `return.point_win_rate` | 4 | ダブルスの選手別レシーブ担当が未指定。各点の担当者を確認する。 |
| `score.match_point_conversion_rate` | 2 | 対象ペアのポイント参加が未解決の1セル。別の1セルは対象マッチポイントの機会がない。 |
| `serve.second_point_win_rate` | 4 | 2番目のサーブ機会、サーバー選手またはペア参加が保留。結果に先立って試行番号を確認できるサーブ順序と帰属の証拠。 |

クリップ境界は全69本にあります。点の終了フレームが台帳で未指定のため、ラリーは GT の終端根拠と連続した打球列がそろった34点で出力されました。点単位で強制・非強制を確認したラベルがないため、該当件数は空欄です。

## 再現

PostgreSQL 17 の専用コンテナを起動し、空の取り込み先 DB を作る。復元先の名前も別に指定する。実装 HEAD をチェックアウトした repo ルートで、`DATABASE_URL` を取り込み先に設定する。 `DATA_ROOT` は `tennis_multiview/processed/meiji_4cam` を持つデータルート、`RUN_DIR` はこの再現バンドルの場所とする。依存は実装 HEAD の lock を使用する。

```bash
export DATA_ROOT=... RUN_DIR=...
export OUT=outputs/c8-gt-max-demo-db/repro-work
export VERSION_DIR=outputs/c8-gt-max-demo-db/repro-v1
export PG_CONTAINER=... PGDATABASE=... PGUSER=... RESTORE_DB=...
export DATABASE_URL=...
bash "$RUN_DIR/repro.sh"
```

`repro.sh` は Alembic head を適用し、所有チームを作成してから `prepare.sh`、`generate.sh`、`dump_and_verify.sh` を実行する。世代の件数と保留理由は `OUT/metrics.json`、参照の照合は `OUT/audit.txt`、ダンプとそのハッシュは `VERSION_DIR` に出る。`pg_dump` のエクスポート時に SQL のガード値が変わり、初回取り込み時に DB のタイムスタンプが付く。配布ファイルの同一性は配布 SHA-256 で、再現時の内容は `metrics.json` とその再現内での元 DB・復元 DB の一致で確認する。

## 実行証拠

- 配布 DB は空から C5 の GT 取り込みを開始し、統計生成前に `0008` へ進めた。実装 HEAD で Alembic の差分0件を確認し、高確信のみの生成20.50秒、最大化21.07秒。ダンプ、復元、CSV の全バイト照合を含む生成ジョブは終了値0、57.41秒。上記を個別の工程として実行し、バンドルはその順をまとめた。
- C2 の高確信の全セルの件数を再現した。最大化で終了原因を得た点は58から62、打球数を得た点は32から34。高確信のみで算出不可だった6セルが、参考推定4・上下限2に移った。107セルは中・低確信を使い、確定から参考推定に移った。2世代でセルキー1,646件がすべて対応した。
- analytics の単体・PostgreSQL 結合482件が成功（87.80秒）。追加は単体1件・実 DB 結合1件。固定 v1 に存在しない medium はテスト用ラベルの保存と CLI の evidence 取得で確かめた。Ruff・mypy のコミット時検査は通過した。

## v2 の率に S4 の判定を使う

同じ試合・69クリップで、配布済み v1 を SHA-256 照合後に別の空の PostgreSQL 17.12 へ復元した。high と v1 最大化を新しい実装で再実行すると、前回の全出力 JSON とそれぞれバイト一致した。v2 最大化は `--geometry-line-call-reference` を加えた。v2 の世代は `2b502e2fa0f362f43e8aaf752de3c3efe8e2a3bbf2eb4c753b116a7217e27483`。

着地アウト率、1番サーブ成功率、1番サーブ時得点率、打球終了エラー率、条件別打球エラー率に、観測着地から決定的な幾何判定を採用する。サーブは対角サービスボックスと、自身の結果から独立した試行番号を要する。独立レビューが優先され、決定的な S4 判定は片側の経路より先に選ばれる。着地だけではエースの受け手の打球有無、ダブルフォルトに必要な両試行、合法サーブに対する返球の有無、2番サーブの発生を確定できない。これらの率には既存の経路を使う。着地のないネットミスはネット面通過だけでは追跡欠損などと区別できず、既存の経路から判定する。

各欄は **確定／参考推定／上下限／算出不可**。いずれも同じ32指標・1,646セル。v1 の上下限158セルが v2 で参考推定になった。S4 を採用した326セルには片側の証拠が残ったため、その採用数を用いた上下限を保存した。算出不可は引き続き423セルで、必要な注釈・モデルは上の一覧に記載した。

| 指標 | high のみ | v1 最大化 | v2 最大化 |
|---|---:|---:|---:|
| `conditional.landing_geometry_out_rate` | 0/284/0/4 | 0/284/0/4 | 0/284/0/4 |
| `conditional.landing_out_rate` | 0/0/284/4 | 0/0/284/4 | 0/108/176/4 |
| `conditional.landing_point_win_rate` | 71/0/0/1 | 62/9/0/1 | 62/9/0/1 |
| `conditional.point_win_rate` | 121/0/0/23 | 110/11/0/23 | 110/11/0/23 |
| `conditional.shot_error_rate` | 0/0/181/299 | 0/0/183/297 | 0/48/135/297 |
| `game.return_win_rate` | 3/0/0/1 | 3/0/0/1 | 3/0/0/1 |
| `game.service_win_rate` | 3/0/0/1 | 3/0/0/1 | 3/0/0/1 |
| `point.forced_error_count` | 0/0/0/4 | 0/0/0/4 | 0/0/0/4 |
| `point.played_count` | 4/0/0/0 | 4/0/0/0 | 4/0/0/0 |
| `point.terminal_cause_count` | 28/0/0/0 | 0/28/0/0 | 0/28/0/0 |
| `point.unforced_error_count` | 0/0/0/4 | 0/0/0/4 | 0/0/0/4 |
| `point.win_rate` | 4/0/0/0 | 4/0/0/0 | 4/0/0/0 |
| `rally.completed_shot_count` | 32/0/0/37 | 32/2/0/35 | 32/2/0/35 |
| `rally.contact_count` | 32/0/0/37 | 32/2/0/35 | 32/2/0/35 |
| `return.in_play_rate` | 0/0/4/4 | 0/0/4/4 | 0/0/4/4 |
| `return.point_win_rate` | 4/0/0/4 | 4/0/0/4 | 4/0/0/4 |
| `score.break_point_conversion_rate` | 4/0/0/0 | 4/0/0/0 | 4/0/0/0 |
| `score.break_point_saved_rate` | 4/0/0/0 | 4/0/0/0 | 4/0/0/0 |
| `score.game_point_conversion_rate` | 4/0/0/0 | 4/0/0/0 | 4/0/0/0 |
| `score.match_point_conversion_rate` | 2/0/0/2 | 2/0/0/2 | 2/0/0/2 |
| `serve.ace_count` | 8/0/0/0 | 2/6/0/0 | 2/6/0/0 |
| `serve.ace_rate` | 2/0/6/0 | 2/0/6/0 | 2/0/6/0 |
| `serve.double_fault_count` | 8/0/0/0 | 2/6/0/0 | 2/6/0/0 |
| `serve.double_fault_rate` | 2/0/6/0 | 2/0/6/0 | 2/0/6/0 |
| `serve.first_in_rate` | 0/0/8/0 | 0/0/8/0 | 0/1/7/0 |
| `serve.first_point_win_rate` | 0/0/8/0 | 0/0/8/0 | 0/1/7/0 |
| `serve.point_win_rate` | 8/0/0/0 | 8/0/0/0 | 8/0/0/0 |
| `serve.second_point_win_rate` | 4/0/0/4 | 1/3/0/4 | 1/3/0/4 |
| `shot.count` | 8/0/0/0 | 4/4/0/0 | 4/4/0/0 |
| `shot.terminal_error_rate` | 0/0/8/0 | 0/0/8/0 | 0/0/8/0 |
| `shot.type_share` | 64/0/0/0 | 32/32/0/0 | 32/32/0/0 |
| `shot.unreturned_point_count` | 8/0/0/0 | 0/8/0/0 | 0/8/0/0 |
| **合計** | 428/284/505/429 | 321/395/507/423 | 321/553/349/423 |

### S4 と GT・レビュー

比較単位は、採用方針で読める両方の決定的な判定を持つ物理打球と出典。一致はアウトの細分類まで含む。

| 出典 | 一致 | 不一致 | イン／アウト不一致 |
|---|---:|---:|---:|
| Outcome GT | 86 | 1 | 1 |
| 手動レビュー | 0 | 0 | 0 |

唯一の不一致は `video_000/clip_041`、フレーム703の `e015`。S4 行211 は `in`、GT ラベル42は低確信の AI 下書きで `out_wide` だった。比較と不一致一覧は JSON に含む。 [3世代の集計と不一致一覧](metrics-v2.json)

### v2 配布と実行証拠

| 項目 | 実測 |
|---|---|
| ダンプ | 実装 worktree 相対 `outputs/c8-gt-max-demo-db/v2/meiji_4cam_video_000_gt.sql` |
| 形式・サイズ | PostgreSQL 17.12、Alembic `0008`、plain SQL、20,821,991 バイト |
| ダンプの SHA-256 | `ed2f05e939b0e44a25f9984f3c9f250185a2086f111b3e98f9f7512bbbe57047` |
| 復元 | `template0` から作った空の DB で `metric_snapshots` の全4,938行・全列が元 DB とバイト一致。CSV は16,549,034バイト、SHA-256 `1e5051fcf4801af040084663935183574efc18c590829c80f532b016491fed4d` |
| 出典 | 復元 DB で `confirmation_evidence` の S4 参照7,479件が同じ観測着地と判定を示し、全件が対応する `source_ids` に存在。セル4291の `metrics evidence` は元 DB と復元先でバイト一致 |
| 実装 HEAD | `256f03598d50f820917fb6268cbbb038792851b8` |

v2 の再現には v1 配布ダンプと PostgreSQL 17 を使う。上の再現節と同様に独立したコンテナを起動し、`PGDATABASE` と `RESTORE_DB` を異なる名前にして、取り込み先 `PGDATABASE` だけ空で用意する。`DATABASE_URL` をその DB への接続先とする。

```bash
export RUN_DIR=...
export V1_DUMP=outputs/c8-gt-max-demo-db/v1/meiji_4cam_video_000_gt.sql
export OUT=outputs/c8-gt-max-demo-db/repro-v2-work
export VERSION_DIR=outputs/c8-gt-max-demo-db/repro-v2
export PG_CONTAINER=... PGDATABASE=... PGUSER=... RESTORE_DB=...
export DATABASE_URL=...
bash "$RUN_DIR/repro-v2.sh"
```

上記コマンドを実装 HEAD で実行し、終了値0、72.34秒。high、v1、v2 の生成は順に17.66秒、18.07秒、21.01秒。配布先にダンプと SHA-256、比較用 JSON を出力し、別 DB に復元した。復元先で配布 README の SQL 例を実行した。analytics 単体・PostgreSQL 結合488件が通過（95.94秒）。v1 から追加は単体5件・実 DB 結合1件。Ruff・mypy のコミット時検査も通過した。

## v3 の結果依存の欠測と出典

実装 HEAD `415cde01d89c306202d0f640df4d3499626ca02c` で、v2 と同じ試合・oracle 境界の69クリップを3世代で再集計した。幾何ありをデモの既定とする。幾何の観測着地を得られなかった適格打球は、既存の経路でも判定できなければサーブ成功率・サーブ時得点率・打球エラー率の上下限に含める。着地アウト率の母集団は観測着地。対象の指標と必要な他の証拠は上の v2 節を参照。

各欄は **確定／参考推定／上下限／算出不可**。全32指標、各世代1,646セル。

| 指標 | high のみ | 幾何なしの最大化 | 幾何ありの最大化（デモ） |
|---|---:|---:|---:|
| `conditional.landing_geometry_out_rate` | 0/284/0/4 | 0/284/0/4 | 0/284/0/4 |
| `conditional.landing_out_rate` | 0/0/284/4 | 0/0/284/4 | 0/108/176/4 |
| `conditional.landing_point_win_rate` | 71/0/0/1 | 62/9/0/1 | 62/9/0/1 |
| `conditional.point_win_rate` | 121/0/0/23 | 110/11/0/23 | 110/11/0/23 |
| `conditional.shot_error_rate` | 0/0/181/299 | 0/0/183/297 | 0/30/169/281 |
| `game.return_win_rate` | 3/0/0/1 | 3/0/0/1 | 3/0/0/1 |
| `game.service_win_rate` | 3/0/0/1 | 3/0/0/1 | 3/0/0/1 |
| `point.forced_error_count` | 0/0/0/4 | 0/0/0/4 | 0/0/0/4 |
| `point.played_count` | 4/0/0/0 | 4/0/0/0 | 4/0/0/0 |
| `point.terminal_cause_count` | 28/0/0/0 | 0/28/0/0 | 0/28/0/0 |
| `point.unforced_error_count` | 0/0/0/4 | 0/0/0/4 | 0/0/0/4 |
| `point.win_rate` | 4/0/0/0 | 4/0/0/0 | 4/0/0/0 |
| `rally.completed_shot_count` | 32/0/0/37 | 32/2/0/35 | 32/2/0/35 |
| `rally.contact_count` | 32/0/0/37 | 32/2/0/35 | 32/2/0/35 |
| `return.in_play_rate` | 0/0/4/4 | 0/0/4/4 | 0/0/4/4 |
| `return.point_win_rate` | 4/0/0/4 | 4/0/0/4 | 4/0/0/4 |
| `score.break_point_conversion_rate` | 4/0/0/0 | 4/0/0/0 | 4/0/0/0 |
| `score.break_point_saved_rate` | 4/0/0/0 | 4/0/0/0 | 4/0/0/0 |
| `score.game_point_conversion_rate` | 4/0/0/0 | 4/0/0/0 | 4/0/0/0 |
| `score.match_point_conversion_rate` | 2/0/0/2 | 2/0/0/2 | 2/0/0/2 |
| `serve.ace_count` | 8/0/0/0 | 2/6/0/0 | 2/6/0/0 |
| `serve.ace_rate` | 2/0/6/0 | 2/0/6/0 | 2/0/6/0 |
| `serve.double_fault_count` | 8/0/0/0 | 2/6/0/0 | 2/6/0/0 |
| `serve.double_fault_rate` | 2/0/6/0 | 2/0/6/0 | 2/0/6/0 |
| `serve.first_in_rate` | 0/0/8/0 | 0/0/8/0 | 0/1/7/0 |
| `serve.first_point_win_rate` | 0/0/8/0 | 0/0/8/0 | 0/1/7/0 |
| `serve.point_win_rate` | 8/0/0/0 | 8/0/0/0 | 8/0/0/0 |
| `serve.second_point_win_rate` | 4/0/0/4 | 1/3/0/4 | 1/3/0/4 |
| `shot.count` | 8/0/0/0 | 4/4/0/0 | 4/4/0/0 |
| `shot.terminal_error_rate` | 0/0/8/0 | 0/0/8/0 | 0/0/8/0 |
| `shot.type_share` | 64/0/0/0 | 32/32/0/0 | 32/32/0/0 |
| `shot.unreturned_point_count` | 8/0/0/0 | 0/8/0/0 | 0/8/0/0 |
| **合計** | 428/284/505/429 | 321/395/507/423 | 321/535/383/407 |

| 指摘 | v2 からの計測差分 |
|---|---|
| M0 着地観測による選択 | 幾何ありの98セルに結果依存の欠測を反映。条件別打球エラー率90セルのうち参考推定18セルと算出不可16セルが上下限へ移った。打球終了エラー率8セルは上下限のまま、欠測の根拠と幅が更新された。 |
| M1 サーブ時得点率の試行重複 | 確認済みの2番サーブと矛盾する1番サーブの S4 インは保留。該当0セル、矛盾0打球。 |
| M2 合法サーブの根拠 | 合法サーブを成立させたラベルの出典をラリーとサーブに帰属する未返球点に引き継ぐ。high／幾何なし／幾何ありの該当は0／0／0セル。 |
| M3 物理打球の重複 | 出典区分ごとに同じ物理打球を1回数える。同じ区分でラベルが食い違う打球は別に数える。統計セルの変化0。 |
| M4 スキーマの整合 | 幾何方針の有効なスナップショットがある場合は Alembic 0007 へのダウングレードを拒否。統計セルの変化0。 |

全列の生成 JSON を照合し、high と幾何なしの最大化はそれぞれ v2 の出力とバイト一致した。幾何ありの有効な S4 参照は7,479件あり、復元先で採用行と `source_ids` が全件対応した。

v3 の S4 と Outcome GT は一致86、不一致1、ラベルの食い違い0。手動レビューとの比較は該当0件。一致・不一致の実数は v2 と同じ。ラベルの食い違いは v3 から集計する。`video_000/clip_041` の `e015`（フレーム703）は S4 行211の `in` と Outcome GT ID42の `out_wide` が異なった。GT は低確信の AI 下書き。 [v3 の指標別集計と不一致一覧](metrics-v3.json)

算出不可の指標は上の一覧と同じ15指標で、条件別打球エラー率の空欄は297から281セルになった。強制・非強制ミスの分類、点の終端までの連続した打球列、ダブルスの選手別レシーブ担当には引き続き注釈またはモデルが必要。

### v3 配布と実行証拠

| 項目 | 実測 |
|---|---|
| ダンプ | 実装 worktree 相対 `outputs/c8-gt-max-demo-db/v3/meiji_4cam_video_000_gt.sql` |
| 形式・サイズ | PostgreSQL 17.12、Alembic `0008`、plain SQL、20,863,083バイト |
| ダンプの SHA-256 | `42ec05737a4908e57df8f7dfcb31f9f7c4e7988ba641b0ff47b724aea95a1fac` |
| 配布時の比較 JSON | `outputs/c8-gt-max-demo-db/v3/geometry-line-call-comparison.json` |
| 復元 | `template0` で作った空の DB に復元し、`metric_snapshots` の全4,938行・全列が元 DB とバイト一致。CSV は16,593,558バイト、SHA-256 `42785c0148f8d2ce555abff87be5858c6a17fd1a5bbc33c9123b33368b4cee00`。 |
| 問い合わせ | 復元先で配布 README の SQL 例を実行。69本の4視点対応と、`partial` セルの分母・未判定数を読み出した。 |
| 実装 HEAD | `415cde01d89c306202d0f640df4d3499626ca02c` |

PR #3007 の main マージ時点 `7f3804c1c6181aefdf246848435b51163963c938` と実行時の実装 HEAD で、`src/` と `uv.lock` は一致した。記録 PR の検証では、この節に示した v3 作成時の実行結果を使った。

v3 の再現には v2 の配布ダンプと PostgreSQL 17 を使う。実装 HEAD のチェックアウトで依存を用意し、`PGDATABASE` を `template0` から空で作る。別の未作成 DB 名を `RESTORE_DB` に指定する。`DATABASE_URL` は `PGDATABASE` への接続設定。`OUT` と `VERSION_DIR` は再現用の新しいディレクトリを指定する。スクリプトは v2 の配布 SHA-256 を照合してから取り込み済みの入力を復元し、派生したスナップショットを3世代分生成し直す。

```bash
export RUN_DIR=...
export V2_DUMP=outputs/c8-gt-max-demo-db/v2/meiji_4cam_video_000_gt.sql
export OUT=outputs/c8-gt-max-demo-db/repro-v3-work
export VERSION_DIR=outputs/c8-gt-max-demo-db/repro-v3
export PG_CONTAINER=... PGDATABASE=... PGUSER=... RESTORE_DB=...
export DATABASE_URL=...
bash "$RUN_DIR/repro-v3.sh"
```

上の再現コマンドは終了値0、87.44秒。high、幾何なし、幾何ありの生成は順に21.46秒、23.39秒、25.04秒。ダンプを別の空の DB に復元し、統計 CSV の全列を比較してから、ダンプ・ハッシュ・不一致一覧を出力した。再現内の統計は `OUT/metrics-v3.json` と元 DB・復元先 DB の CSV を使って照合できる。analytics 単体・実 PostgreSQL 結合493件が成功（79.51秒）。単体5ケースを追加し、既存の実 DB 結合1件を拡張した。コミット時の Ruff と mypy が通過した。
