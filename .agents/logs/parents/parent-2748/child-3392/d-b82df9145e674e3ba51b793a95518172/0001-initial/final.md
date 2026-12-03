#3392 は、**専用モード `annotated_sequence`、追加マイグレーション `0009`、修正後の C18 固定版を使う全件照合**で進める案です。

C18 主条件の保存 JSON は記録済み SHA-256 と一致しました。69クリップで勝者エンドは46件確定し、絶対 A/B の勝者とサーバーチームの確定は各0件でした。得点後の候補は延べ197件、1クリップ最大8件です。事前基準の val 2件には1件で届かず、人間の例外採用を受けて統合します。 [Phase 3 の §6.4・§7](https://github.com/Motoki0705/tennis-lab/issues/2748#issuecomment-7304719437) · [C18 の修正後結果](knowledge/runs/run-i3353-match-sequence/README.md) · [採用判断](https://github.com/Motoki0705/tennis-lab/issues/2755#issuecomment-7368669411)

### 保存と入力方針

現行 Alembic `0008` の後に、既存の `ingest_runs`・`match_contexts`・`clips` に属する次の表を追加します。新しい条件は専用の ingest に保存し、C3/C4 の既存行、出典、統計世代をそのまま読み出せる形にします。

| 追加する表 | 保存する内容 |
|---|---|
| `match_sequence_runs` | 結果契約の版、`connected_dp`、実行 HEAD、`jsta-2021.v1`、試合設定、境界・開始・ID 条件、V6 と C16 の入力ハッシュ、結果ハッシュ |
| `match_sequence_points` | クリップと開始サーブのイベント・フレームを鍵に、項目ごとの確定値、候補集合、スコアの上下限、保留理由。試行番号・レット再試行番号・結果もイベント単位で保持 |
| `match_sequence_options` | 点の分割・結合、サーブ・終端イベント、欠測区間の候補と、その支持・棄却理由。観測の衝突はイベントまたはロスター区間を根拠に記録 |
| `match_sequence_transitions` | 完全経路に残った辺の前後の C12 状態、時間層、点候補への参照。得点前後、勝者、サービス順、ゲーム終了の組を保ったまま照会できる形 |

確定には、**最小棄却で試合末尾まで到達する全経路が、同じ開始サーブと同じ項目値を持つこと**を要求します。値が単一でも点の対応が割れる場合は保留です。最良経路と周辺重みは診断専用です。共通の `points`・`serve_attempts` には対応が確定した行と項目だけを投影し、欠測中の潜在得点は遷移候補として残します。保存は所有チーム・試合・クリップを照合した一トランザクションで行い、同じ入力の再投入では既存内容を照合します。 [C18 の確定条件](src/tennis_scene/analytics/point_outcome/sequence/joint_evaluation.py:86) · [C3](https://github.com/Motoki0705/tennis-lab/issues/2937) · [C4](https://github.com/Motoki0705/tennis-lab/issues/2938)

`annotated_sequence` は V6 詳細注釈、球・人物3D、指定した ID と C16 の観測候補を受け取ります。主条件は `observed`、0–0 で初回サーバー・エンド・個人順が不明、`auto_link` の `match_default`。修正後の固定設定は選手係数0.5、境界修復コスト2.0です。`gt_id` は明示指定した別 ingest とし、ID の出典・ハッシュを照合します。`projects.json`、手動補足、終了原因 GT、目視サーブ TSV、確認済みアンカーの指定は新モードの入口で拒否します。C16 の A/B 表記は開幕エンドに対するペアの呼称として使います。絶対 A/B は保留し、ペア別集計は安定ロスターと全経路で帰属が一致する単位を使います。 [入力方針の実装](src/tennis_scene/analytics/input_policy.py:49) · [C16 の読み出し](src/tennis_scene/analytics/point_outcome/sequence/player_evidence.py:113) · [C18 固定設定](knowledge/runs/run-i3353-match-sequence/selection-after-review.json)

### 統計の再生成

既存の S2・S3・S4 と指標辞書を使い、1つの統計世代から **C5 の31指標と、`conditional.landing_geometry_out_rate` を含む C8 の32指標**を出します。率の分子・分母には、単位・帰属・結果が一致し、既存の指標別ルールで独立と認められた根拠だけを入れます。結果依存の勝者確定や試行番号は、単一候補でも上下限の対象です。対応の割れた候補は点として重複計上せず、対象数自体が不明なら理由付きで保留します。ゲーム・得点機会は接続した遷移から評価し、候補の上下限を組み合わせて状態を作りません。条件別得点率の点単位の重複排除と、着地指標の観測着地に限る分母を維持します。 [確認経路と分母の契約](src/tennis_scene/analytics/README.md:33) · [C4 の候補率](src/tennis_scene/analytics/statistics_score_candidates.py:155)

C14 の `comparison.json` は固定ハッシュと一致し、C8 の既存 V6 ダンプも公開記録のハッシュと一致しました。C5 は GT・Hybrid・Auto の全セルを比較し、詳細注釈と自動 ID を共有する Hybrid を主な説明対象にします。C8 は既存ダンプの32指標と比較します。指標・定義版・対象・フィルタ・bin 版で突き合わせ、追加・消失セルも含めて値、上下限、分子・分母、算出可能率、出典と理由を記録します。点はイベントと元時刻で対応付け、対応不能な点や絶対 A/B は理由を残します。C14 の observed Auto は固定比較 JSON に全セルが入っていないため、保存済みの境界・スコア診断を参照します。C8 の受入には既存デモで足り、新しいデモ世代の作成・公開は不要と考えます。 [C14 の V6 参照](knowledge/runs/run-i3276-meiji-v6-analytics/README.md:26) · [既存ダンプの記録](knowledge/runs/run-i3276-meiji-v6-analytics/demo-publication.json)

### 独立監査と検証

C18 の保存 JSON は、採点後に点ごとの `facts` と `attempts` を落とすため、**保存 JSON だけでは確定値と候補の実値を照合できません**。修正後の実行版 `78d885b9c7b4e7dddd285b1484d1919fca21004d` と固定入力から、DB writer を通さず、元の C18 の投影で実値を出す監査手順を提案します。別の SQL 読み出しをクリップ・イベント・フレームの鍵で突き合わせ、全69クリップについて確定値・候補集合・上下限・保留・試行・遷移の欠落、余分、値違いを検査します。保存 JSON とも候補数、上下限、確定・保留の集計を照合します。評価参照を開くのは推論と DB 出力を固定した後とし、test の採点はそこで1回に限ります。 [C18 の保存処理](src/tennis_scene/analytics/point_outcome/sequence/joint_evaluation.py:501) · [修正後のハッシュ台帳](knowledge/runs/run-i3353-match-sequence/receipts-after-review.json)

`metrics evidence` は、セルの分子・分母・保留の根拠から、点、試行、遷移、観測イベント、元カメラのフレームまでたどれるようにします。代表監査は `clip_011` の得点後2候補と勝者保留、`clip_039` の開始候補2件、後続観測で勝者エンドを確定した `clip_033` を候補とします。セル側では、独立分母を持つ例、結果依存で上下限になった例、観測着地が欠けた例を各1件選びます。差表・全件照合・根拠照会・実行ハッシュを `knowledge/runs/` に残します。 [既存の根拠照会](src/tennis_scene/analytics/db/statistics.py:972) · [C18 の点別記録](knowledge/runs/run-i3353-match-sequence/review/points.csv)

- PostgreSQL 17 では既存の migration・根拠照会テストを再利用し、`0008` の既存スコープを載せた upgrade、同一入力の再投入、異なる所有チームや矛盾した候補の拒否、セルから元フレームへの照会を検証します。新規データを失う downgrade は原子的に拒否します。依存は `uv.lock` と同じ版を別ディレクトリに展開し、`PYTHONPATH` と `CI_REQUIRE_POSTGRES=1` を指定します。 [PostgreSQL のテスト手順](src/tennis_scene/analytics/README.md:455)
- C18 の既存回帰を使い、同じ値でも点の対応が割れる場合、冒頭欠測、同じクリップ内の潜在得点、観測の群単位の棄却を DB 越しにも確認します。モード間の入力取り違え、`auto_link` と `gt_id` のハッシュ不一致、推論時の評価参照ファイルへのアクセスを拒否するテストを加えます。 [C18 の回帰テスト](tests/unit/tennis_scene/analytics/point_outcome/sequence/test_baseline.py:274) · [参照隔離テスト](tests/integration/tennis_scene/test_annotated_sequence.py:227)

### 順序と見積もり

C19・C20 と共有する変更は、`joint_evaluation.py` の参照不要な投影の切り出しと、棄却根拠を返す `joint.py` の変更です。C17 の [PR #3371](https://github.com/Motoki0705/tennis-lab/pull/3371) は確認時点で open で、`point_outcome/inputs.py`、ID・幾何の来歴検証、DB の統計読み出しが接点です。C21 の書き込みは専用入口とし、共有部分は C17 の修正確定後に合わせる案です。

実装・検証・記録は **3〜5作業日**、固定データがローカルにある場合の主条件の再生成と監査は **CPU で10〜16分**、新規 PostgreSQL 領域は **1条件20〜60 MiB** の見積もりです。C18 主条件の既存実測は27.42秒・ピーク約1.45 GiBで、生成した4,634,520辺のうち保存対象の完全経路に残る辺は364本でした。C14 の既存32指標生成は約15秒で、所要の大半は取り込み・打者・幾何・ID の前処理です。DB 容量と新経路の所要は実装後に計測します。 [C18 の計算量](knowledge/runs/run-i3353-match-sequence/README.md:68) · [C14 の再現所要](knowledge/runs/run-i3276-meiji-v6-analytics/README.md:60)

親に確認をお願いするのは、**追加スキーマ、`annotated_sequence` の定義、固定 C18 から実値を復元する監査方法、共有部分の取り込み順**です。このターンの確認は既存成果物の読み取り・ハッシュ照合・規模の試算までです。`codex/parent-2748-issue-3392-primary` の HEAD は `37e755192019c16bf479971b1978bcfcf92f9b39` で、作業ツリーはクリーンです。

PARENT_RESULT {"schema_version":1,"state":"needs_parent","wait":null}