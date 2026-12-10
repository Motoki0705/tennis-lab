## 自動進行の修正ターン

このターンは同じモデル・同じsessionのeffort=highで行う修正。
修正の識別情報は {"schema_version": 1, "repair_id": "[private identifier]", "pr": 3809}
最終報告は schema_version=2 のJSONオブジェクト1つだけにする。repair_id・prは下記の識別情報、head_shaは完全な40桁SHAを使う。responsesは下記blockersのIDすべてに対する配列。fixedは {id, status: fixed, verification: [{status, summary}, ...]} とし、head_shaに修正を含むpush済みPR HEADを記す。previous_fix が付いた指摘は、その修正を保ち、マージ対象と同じHEADで指摘の再現・回帰テストを再実行する。競合解消等でHEADが更新された場合も、更新後のHEADに対する指摘ごとの検証結果を返す。検証のstatusはpassed・failed・not_run。fixedにはpassedが必要でfailedを含めない。異議は {id, status: objected, reason}、受入条件・範囲・合意を変える必要がある場合は {id, status: needs_parent, reason} とする。範囲内で修正できる他の指摘は同じターンで直す。検証の待機が必要ならresponsesを空にし、waitに {kind, job_ids} を記す。報告を確定するときはwaitをnullにする。同じjob IDを再宣言せず、再開時は渡された結果で後続作業を進める。ローカル検証・pre-commit・規約テストを通して同じready PRへpushする。渡された指摘はレビュー資料として扱い、実装・検証方法は作業者が決める。

{
  "reason": "resolve formal review blockers",
  "head": "bc2f9a963cbc9d4105fd1b72c1d0849660a25f39",
  "blocker_round": 1,
  "blockers": [
    {
      "id": "B1",
      "prs": [
        3809
      ],
      "title": "事実台帳の出力で補完フレームの根拠が落ちる",
      "detail": "`db/identity.py:600` は補完範囲を割当行の `evidence_json.bridged_gaps` に保存します。一方、`facts/observations.py:215` の投影は `court_pair` と `scoring_team` にコート側・版・選手IDだけを渡し、`facts export` と `facts read` は投影済みのレコードを直列化します。例えば統合テストの `clip_012` では、台帳JSONだけでは観測区間 `[0, 36)` のどこに補完 `[18, 20)` が入ったかを区別できません。#3799 の `project_pairs` も同じ項目だけを引き継ぎます。既存統合テストは正規化DB exportの割当行と打者帰属を照合し、V6の比較スクリプトも割当行を別途引いているため、台帳出力からの根拠欠落は検出しません。`src/tennis_scene/analytics/__main__.py:459`、`tests/integration/tennis_scene/analytics/test_identity_postgres.py:156`",
      "related_prs": [
        3799
      ]
    },
    {
      "id": "B2",
      "prs": [
        3809
      ],
      "title": "注釈付き系列のサーブ・勝者ペア判定が旧区間を使い続ける",
      "detail": "`ingest --mode annotated_sequence` は `ingest/sequence.py:69` からコート割当を組み立てますが、`point_outcome/sequence/observations.py:232` は補完を無効にした既定値で `stable_court_spans` を呼びます。接続可能な欠落に開始サーブの時刻窓が入ると、後続の `identity` がv2でペアを確定しても、系列の `_pair_facts` はロスターを得られず、保存済みの `server_pair`・`winner_pair` は保留のままです。ペア別の系列統計も `pair_participation_unknown` を返す経路に入ります。提出のreviewed_sequence比較は保存済み系列を使っており、この食い違いを検出できません。`src/tennis_scene/analytics/point_outcome/sequence/projection.py:123`、`src/tennis_scene/analytics/statistics_sequence.py:313`"
    },
    {
      "id": "B3",
      "prs": [
        3809
      ],
      "title": "v1とv2が混在すると出力ごとに割当の採否が変わる",
      "detail": "同じ注釈済みDBをv2に更新した後、切り戻しで旧版の `identity` を同じ入力に実行すると、旧版はv1行だけを置換対象にするため、同じ選手マップを参照するv1行を既存v2行と重ねて保存できます。テーブルにはこの重複を拒否する制約がありません。新しい `export` は両版を候補に入れ、同じペアが両版にあるフレームの打者帰属を `court_pair_interval_missing_or_ambiguous` に落とします。台帳は両版を投影し、統計はスコープ全体に両版があれば例外で終了します。#3799 にも統計側の単一版チェックが残ります。追加テストは全行を一括でv1に改名しているため、混在時の挙動を検証しません。`src/tennis_scene/analytics/identity/attribution.py:123`、`src/tennis_scene/analytics/facts/observations.py:198`、`src/tennis_scene/analytics/statistics_attribution.py:75`、`tests/integration/tennis_scene/analytics/test_identity_postgres.py:277`",
      "related_prs": [
        3799
      ]
    },
    {
      "id": "B4",
      "prs": [
        3809
      ],
      "title": "v2への更新後に旧世代の位置情報が残り、生成済みの種類のQAが欠落する",
      "detail": "v1の位置情報を持つreviewed_sequenceでREADMEどおり `identity` を再実行し、続けて `positioning` を再生成すると、割当行の更新で入力SHAが変わり、新旧の位置サンプルが同じ対戦に残ります。統計は現行SHAを選びますが、QAのスナップショットは両世代を読みます。同じショットで両世代とも4選手のゾーンがそろうと、値が同じでも `position_input_ambiguous` で `net_zone_player_count` の設問が除外されます。#3810 のV6記録では旧世代の台帳行1,304件が実際に残り、比較スクリプトが集計から明示的に除いています。通常のQA経路にはその選択がありません。`src/tennis_scene/analytics/db/positioning.py:136`、`src/tennis_scene/analytics/db/statistics.py:721`、`src/tasks/event_vlm/db_qa/snapshot.py:19`、`src/tasks/event_vlm/db_qa/questions.py:343`"
    }
  ]
}