## 自動進行の修正ターン

このターンは同じモデル・同じsessionのeffort=highで行う修正。
修正の識別情報は {"schema_version": 1, "repair_id": "[private identifier]", "pr": 3749}
最終報告は schema_version=2 のJSONオブジェクト1つだけにする。repair_id・prは下記の識別情報、head_shaは完全な40桁SHAを使う。responsesは下記blockersのIDすべてに対する配列。fixedは {id, status: fixed, verification: [{status, summary}, ...]} とし、head_shaに修正を含むpush済みPR HEADを記す。previous_fix が付いた指摘は、その修正を保ち、マージ対象と同じHEADで指摘の再現・回帰テストを再実行する。競合解消等でHEADが更新された場合も、更新後のHEADに対する指摘ごとの検証結果を返す。検証のstatusはpassed・failed・not_run。fixedにはpassedが必要でfailedを含めない。異議は {id, status: objected, reason}、受入条件・範囲・合意を変える必要がある場合は {id, status: needs_parent, reason} とする。範囲内で修正できる他の指摘は同じターンで直す。検証の待機が必要ならresponsesを空にし、waitに {kind, job_ids} を記す。報告を確定するときはwaitをnullにする。同じjob IDを再宣言せず、再開時は渡された結果で後続作業を進める。ローカル検証・pre-commit・規約テストを通して同じready PRへpushする。渡された指摘はレビュー資料として扱い、実装・検証方法は作業者が決める。

{
  "reason": "resolve formal review blockers",
  "head": "b6328478df76c38d2ff50c685550233e587c33ab",
  "blocker_round": 1,
  "blockers": [
    {
      "id": "B1",
      "prs": [
        3749
      ],
      "title": "同じ冒頭サーブに依存する A/B の照合を独立比較に数える",
      "detail": "保存済みの202件はすべて、`clip_000/e001`（132フレーム）に対応する `match_sequence_points/1/facts/server_team/confirmed` を予測出典としていました。参照 DB の ID・manifest・注釈 ID・得点台帳のハッシュを監査と照合したところ、GT 側も同じ `e001` を最初の得点アンカーに使っていました。系列はこのサーブの V4 側から A のエンドを決め、GT 側も同じ V4 側でサーバーのペアを選び、得点側へ結びます。`facts/references.py:315` は参照行のアンカーを照合に渡さず、同:532–581 は `MATCH_SEQUENCE` を独立扱いに落とします。現在の train 164/164 を `relax` の根拠にするには、共有アンカーを同一出典として除くか、そのアンカーを使わずに成立する参照で再集計する必要があります。`point_outcome/sequence/opening.py:31–64`、`db/identity.py:288–359`、`identity/pairs.py:288–303`。",
      "related_prs": [
        3750
      ]
    },
    {
      "id": "B2",
      "prs": [
        3749
      ],
      "title": "A/B の train 採点が val・test の得点アンカーに依存する",
      "detail": "参照 DB の保存済み S3 出力には、train 50件、val 18件、test 13件の得点アンカーがありました。`db/identity.py:891–904` は全クリップのアンカーを先に集約し、`identity/pairs.py:318–329` は1件でも反対の割当があれば試合全体の割当を保留します。この結果が train の参照行にも保存されるため、val または test のアンカーだけが競合すると train の独立比較が消え、導出される方針が変わります。`facts/audit_cli.py:264–277` の split フィルターは集約後で、`test_policy.py:81–111` は集約済みの val 行を導出器が無視することだけを検証しています。現行の保存出力に test の正誤欄がないことでは、この依存を検出できません。",
      "related_prs": [
        3750
      ]
    },
    {
      "id": "B3",
      "prs": [
        3749
      ],
      "title": "初回サーバーが B の得点台帳で A/B の正誤が反転する",
      "detail": "`saved_predictions.py:72–75, 100–110` の予測は初回サーバーを A と呼びます。一方、`facts/references.py:304–321` は A/B の参照に得点台帳側の `scoring_team` をそのまま使います。得点台帳の初回サーバーが B なら、正しく同じペアを指しても予測 A と参照 B が誤りに数えられます。勝者・サーバー・スコアの照合には既存の座標変換がありますが、この経路には適用されません。固定 V6 は初回サーバーが A で、追加の投影テストも得点台帳の B 始まりを通りません。`facts/references.py:340–364`、`sequence_outcomes.py:37–54`、`tests/unit/tennis_scene/analytics/facts/test_projection.py:477–514`。"
    },
    {
      "id": "B4",
      "prs": [
        3749
      ],
      "title": "既存の紐付けが拒否した GT サーブにも系列の予測を付ける",
      "detail": "GT の開始接触が系列の開始接触と異なると、`sequence_outcomes.py:71–85` は `point_id` を残したまま `sequence_opening_contact_mismatch` を返します。`db/outcome_gt.py:232–259` はその紐付けを保存しますが、`saved_predictions.py:248–253, 280–315` は別のイベント索引を作り、`point_id` と試行の `same_point` が一致すれば保留理由を見ずに通します。たとえば系列では2本目の `e2` を GT が開始接触として扱っている場合、系列の1本目 `e1` と GT の開始が一致していなくても、`e2` の番号や結果が GT の保留予測に入ります。既存の系列候補を再利用している一方、紐付けの拒否条件は共有されていません。追加テストは候補値の競合と同一イベントの二重紐付けを検証しており、保存済みの開始接触不一致を通しません。`test_projection.py:541–625`。"
    },
    {
      "id": "B5",
      "prs": [
        3749
      ],
      "title": "サービスコートが一意でも着弾候補が割れると予測を出す",
      "detail": "サービスコートが1候補でも、バウンド時刻の許容範囲でボールがラインの内外にまたがれば、着弾結果は一意に決まりません。既存の `geometry.py:796–805` は着弾窓内の位置をすべて判定し、結果が割れれば `uncertain` にします。側が分からない経路では同:774–793 で先に戻るため、`line_call_candidates` はまだありません。`saved_predictions.py:174–226` は側を補った後、保存された代表座標1個だけで結果を作り、窓の競合や欠測を見ずに予測を付けます。追加テストは右・左・側の競合を比較していますが、側が一意で着弾窓の判定が割れるケースを検証していません。`test_projection.py:628–661`。"
    },
    {
      "id": "B6",
      "prs": [
        3749
      ],
      "title": "状態ディレクトリが変わると同じ test を再採点できる",
      "detail": "`facts/test_scoring.py:40–59` の排他は、呼び出し時の `XDG_STATE_HOME` またはホーム配下のファイルに限られます。初回の記録を残したまま別の状態ディレクトリを使う実行環境から同じ DB・方針・SHA-256 を指定すると、新しい予約が成立して同じ test を採点できます。別方針も同じ経路を通れます。README:186–188 の同じディレクトリを使う手順で一回性を運用していますが、CLI はその一致を検査しません。既存の CLI テストは `XDG_STATE_HOME` を固定しているため、実行場所が変わったときの再採点を検出できません。`tests/unit/tennis_scene/analytics/facts/test_audit_cli.py:166, 246–262`。"
    },
    {
      "id": "B7",
      "prs": [
        3749
      ],
      "title": "同じ ingest mode の別構成に測定済み方針を適用できる",
      "detail": "`facts/readings.py:67–95` は `input_mode` の文字列だけで互換性を判断します。reviewed_sequence と Auto の相互適用は拒否しますが、標準手順にある系列の `match_default` と `gt_id` は、ID の出典が `auto_link` と `annotation` に分かれていても、どちらも `annotated_sequence` です。両方で `scoring_team / no_confirmed_scoring_anchor / match_sequence` が出ると、`match_default` で測った `relax` が `gt_id` の読み出しにも適用され、別の出典構成の A/B が教師に入ります。`ingest/sequence_store.py:399–413` は識別に使える構成を保存していますが、`facts/reader.py:52–55` は読み出しへ渡しません。既存テストは mode の文字列が異なる場合だけを通します。`analytics/README.md:395–408`、`tests/unit/tennis_scene/analytics/facts/test_policy.py:224–229`。"
    }
  ],
  "wait_result": {
    "kind": "local",
    "jobs": [
      {
        "job_id": "20261207T122106Z_96ed2f4784ba_issue-3737-review-v6",
        "name": "issue-3737-review-v6",
        "state": "done",
        "exit_code": 0,
        "duration_seconds": 458.194,
        "log": "[local path]",
        "log_excerpt": "sha256=09d1f1732b415909e9de67f72d22f787082d6568b8d235b1a426dcb64f2c5339\nsha256=d9b18cc7035d8768f54b71c6eaadd0166e64bd02f48e02f23e88886f5afc3ae6\nsha256=b1815032327fbc2c3ddccb33c6ac560b3c605b0394cdb7d7a5d43b9b59243576\nsha256=3cfbc5acc059dddfb22a2ac51add23e9d984ae30e3948b663533f1136dab6571\nsha256=3cfbc5acc059dddfb22a2ac51add23e9d984ae30e3948b663533f1136dab6571\ncomparison_sha256=497be7528c7b18f0d9aca01bf7a1852b4aba56ceca09e6981f1ec237b100f8d5\nscenes_sha256=a9c92245a5754bf1359098b080f9ec9b8bd2b910dd599f66bc236d43226eb75e\nsha256=b1815032327fbc2c3ddccb33c6ac560b3c605b0394cdb7d7a5d43b9b59243576\nsha256=338a3d3a35df69ce6bce17355f17d8096da9efdfc366a09b38a5ed360c5fd6ed\nsha256=a9039a0aa1d185e47f81f7a876e558c816e3b3a9c7f3e046fbb4a975ab5540af\nsha256=963d13e9fbf7d28868e98eeb55a2011353e8601784dc5917b83596c6a54efbee\nsha256=5d9a2408668a947ad9449099848af81bdddea7e2c45ff22ce8974da6368fc3eb"
      },
      {
        "job_id": "20261207T122106Z_6bf7903fec59_issue-3737-review-regression-prepush",
        "name": "issue-3737-review-regression-prepush",
        "state": "failed",
        "exit_code": 1,
        "duration_seconds": 174.953,
        "log": "[local path]",
        "log_excerpt": "=================================== FAILURES ===================================\nE           AssertionError: assert {'ball_events...st_runs', ...} == {'ball_events...ht_arcs', ...}\ntests/integration/tennis_scene/analytics/test_postgres.py:543: AssertionError\nFAILED tests/integration/tennis_scene/analytics/test_postgres.py::test_postgres_crud_and_visibility_for_every_table\n============ 1 failed, 864 passed, 9 warnings in 164.11s (0:02:44) ============="
      }
    ]
  }
}