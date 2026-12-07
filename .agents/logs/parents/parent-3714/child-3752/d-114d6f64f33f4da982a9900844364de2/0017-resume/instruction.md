## 自動進行の修正ターン

このターンは同じモデル・同じsessionのeffort=highで行う修正。
修正の識別情報は {"schema_version": 1, "repair_id": "[private identifier]", "pr": 3799}
最終報告は schema_version=2 のJSONオブジェクト1つだけにする。repair_id・prは下記の識別情報、head_shaは完全な40桁SHAを使う。responsesは下記blockersのIDすべてに対する配列。fixedは {id, status: fixed, verification: [{status, summary}, ...]} とし、head_shaに修正を含むpush済みPR HEADを記す。previous_fix が付いた指摘は、その修正を保ち、マージ対象と同じHEADで指摘の再現・回帰テストを再実行する。競合解消等でHEADが更新された場合も、更新後のHEADに対する指摘ごとの検証結果を返す。検証のstatusはpassed・failed・not_run。fixedにはpassedが必要でfailedを含めない。異議は {id, status: objected, reason}、受入条件・範囲・合意を変える必要がある場合は {id, status: needs_parent, reason} とする。範囲内で修正できる他の指摘は同じターンで直す。検証の待機が必要ならresponsesを空にし、waitに {kind, job_ids} を記す。報告を確定するときはwaitをnullにする。同じjob IDを再宣言せず、再開時は渡された結果で後続作業を進める。ローカル検証・pre-commit・規約テストを通して同じready PRへpushする。渡された指摘はレビュー資料として扱い、実装・検証方法は作業者が決める。

{
  "reason": "resolve formal review blockers",
  "head": "8b525692c65b1ea6876b38386db9062ef0e0cfa3",
  "blocker_round": 1,
  "blockers": [
    {
      "id": "B5",
      "detail": "#3752 は、変わったセルを事実の種類・保留理由・出典・方針判定ごとの原因別に示すことを求めています。#3800 の `measure.py:65–84` は解決済みサンプルだけを記録し、`compare.py:166–195, 238–258, 368–408` は同じ点・打球・ゲームに属する事実を集め、`reject` が1件あれば消失を `reject` 由来と数えます。その事実を除いたことが、当該セルの分子・分母や機会判定を変えたかは追跡しません。実際に Auto の値変更9セルのうち8セルに、予測を持たない `contact_subtype` が原因群として記録されています。656・436・9セルの差分件数と消失26セルの関連は確認できますが、別の資格条件でサンプルが落ちた場合も同じ分類になるため、提出証拠では原因別の受入条件を満たせません。",
      "prs": [
        3799
      ],
      "related_prs": [
        3800
      ],
      "title": "実用値の差分集計が関連する事実を原因として数える",
      "parent_reason": "B5 の内容（変わったセルを分子・分母の追加・除外で説明する）は受け取った。続行する。残っているのは最新の main との統合なので、次を行う。(1) 最新の main（#3809 ペアの欠落、#3815 得点の判定、#3811 打点と着弾点の当てはめ、それぞれの記録を含む）を取り込み、7ファイルの衝突を解消する。判定の規則は main 側（マージ済みの3つの子）を優先し、この PR は読み出しの経路だけを変える。(2) 統合後の HEAD で、厳格統計の一致を取り直す。比較の基準は、取り込んだ main そのもの（この PR を含まない）で生成した明治 V6 の3構成の厳格統計にする。判定の規則が変わったので、改善前の main で作った基準とは一致しない。台帳を通す経路と main の経路で、全セルが一致することを示す。一致しないセルがあれば、全件の一覧と原因を報告する。(3) 実用統計の前後の差分（原因別）も、同じ基準で取り直す。値が消えたセルの内訳は、今回の報告（Auto 18セル、annotated_sequence 8セル）と前回の報告（24セルと2セル）で説明が違う。統合後の数字で、どのセルが何によって消えたかを1つの表にまとめる。(4) 標準の V6 構築で使う方針（deployment README が指す reviewed_sequence の方針）は、統合後の台帳の監査から作り直す。古い台帳で作った方針を黙って使わない。(5) 記録 PR #3800 は main を取り込み、ノード番号を main の最新（210）の次に振り直す。統合後の HEAD で再現と `kg_validate.py`・`kg_repro_paths.py` を通す。PR 本文の実行証拠の文言に「未検証」「未確認」「未実施」などの語を使わない（検査が拒否する。0件の場合は「検証不能0件」のように書く）。(6) 統合後の HEAD で、B1〜B9 の対象の検証、回帰、push 前の規約検査、frontend の検査を通し、指摘ごとに報告する。"
    },
    {
      "id": "B1",
      "detail": "文書どおり `build-v6.sh` を起動すると、142–143行の `metrics generate` に `--fact-policy` が渡りません。`statistics_inputs.py:960–967` は確定事実だけに切り替え、`backend/matches.py:535–549` はその世代を現行として扱います。#3800 の reviewed_sequence 比較で実用に採用された継続プレーの保留予測などが、標準構築では集計と明細から落ちます。存在しないパスを明示した場合は CLI が失敗しますが、省略時は方針の適用を確認する検査がなく構築が成功します。提出された方針指定付き比較は、この構築入口を通っていません。",
      "prs": [
        3799
      ],
      "related_prs": [
        3800
      ],
      "title": "標準の V6 構築が方針なしの実用統計を現行世代として公開する",
      "previous_fix": {
        "commit": "8b525692c65b1ea6876b38386db9062ef0e0cfa3",
        "source": "worker",
        "status": "fixed",
        "verification": [
          {
            "status": "passed",
            "summary": "公開HEADの専用DB検証で通常構築は方針省略を拒否した。--prepare はスナップショット0件で完了し、同じ入力を監査して導出した方針で通常構築に成功した。方針SHA-256と統計3,412セル・ショット236件・サーブ94件の同一世代を照合した。"
          }
        ]
      }
    },
    {
      "id": "B2",
      "detail": "`facts/readings.py:72–85` は方針と台帳の ingest 情報だけを照合します。実際に #3800 の2方針を比較すると `training.scope` と `training.inputs.ingest` は一致しますが、方針群は異なります。たとえば annotated_sequence の `shot_outcome / outcome_dependent_confirmation / match_sequence` は13件の未検証群で、reviewed_sequence の方針にはこの群がありません。後者を `metrics generate --mode annotated_sequence` に渡すと入力検査を通過し、当該予測を `unknown_group` として落とした値が、指定された方針の SHA-256 付きで保存されます。Web の世代照合もその SHA-256 を採用します。",
      "prs": [
        3799
      ],
      "related_prs": [
        3800
      ],
      "title": "reviewed_sequence と annotated_sequence の方針を取り違えても通る",
      "previous_fix": {
        "commit": "8b525692c65b1ea6876b38386db9062ef0e0cfa3",
        "source": "worker",
        "status": "fixed",
        "verification": [
          {
            "status": "passed",
            "summary": "公開HEADの metrics generate で、モードなしの旧方針を両系列で拒否した。同じ ingest の reviewed_sequence 方針を annotated_sequence に渡した場合も、モード不一致で終了値1となった。"
          }
        ]
      }
    },
    {
      "id": "B3",
      "detail": "`backend/matches.py:577–601` は `[local path]` に実用側だけの行も `strictCandidate: false` で返しますが、`coverage` は厳格側だけを数えます。たとえば S3 試行に未接続の `probable` なサーブ接触で、方針が接触種別を採用して細分類を保留する場合、厳格側は旧サーブ分類で分析から外し、実用側は細分類なしのショットとして返します。`statistics_reading.py:140–152` と `statistics_inputs.py:207–211` がこの分岐を作ります。`shot-analysis.ts:245–259, 276–278` は全返却行数を厳格の `analyzedShots` と比較するため例外になります。ページ結合テストと新しい実用行選択テストは、この両方を通る入力を検査していません。",
      "prs": [
        3799
      ],
      "title": "実用側にだけ入るショットが1件でもあると画面の読込が止まる",
      "previous_fix": {
        "commit": "8b525692c65b1ea6876b38386db9062ef0e0cfa3",
        "source": "worker",
        "status": "fixed",
        "verification": [
          {
            "status": "passed",
            "summary": "公開HEADで実用のみの行を含む被覆検査の回帰が合格した。frontend 183件、OpenAPI生成物照合、型検査、デモのショット・サーブ画面2件が通過した。"
          }
        ]
      }
    },
    {
      "id": "B4",
      "detail": "README が案内する `analytics.comparison` は `comparison/__main__.py:126–135, 240–253` から台帳を渡さず `aggregate_statistics` を呼びます。`statistics.py:1862–1889` と `statistics_inputs.py:727–750, 824–829` により、この入口では勝者などの確定値を保存行から直接使います。台帳内の勝者を保留に差し替える既存の回帰テストでは、台帳を渡した呼び出しの得点率が `1.0` から欠測になりますが、比較 CLI 側にはその判断が届きません。#3800 の10,060セル比較は台帳を明示して呼ぶため、この旧経路の残存を検出できません。",
      "prs": [
        3799
      ],
      "title": "明治の比較 CLI に台帳を通さない統計経路が残る",
      "previous_fix": {
        "commit": "8b525692c65b1ea6876b38386db9062ef0e0cfa3",
        "source": "worker",
        "status": "fixed",
        "verification": [
          {
            "status": "passed",
            "summary": "公開HEADの回帰で、台帳の勝者を保留にすると比較CLIの得点率が欠測になることを確認した。新旧のペア割当が混在する場合も、現行割当を台帳と統計が共に使うテストが合格した。"
          }
        ]
      }
    },
    {
      "id": "B6",
      "detail": "同じ bounded sequence に GT v1 と v2 を保存すると、両版のラベルに系列との紐付けが入ります。main の `db_qa generate --gt-release-sha256` はこの状態で版を選べますが、`db_qa/__main__.py:140–167` は指定を渡す前に `project_facts(tables, scope)` を呼びます。今回追加した `facts/reader.py:73–78` と `facts/reviewed_teams.py:36–54` は同一クリップの複数版を見つけると例外を出すため、有効な SHA-256 を指定しても QA を生成できません。保存時に各版へ紐付ける処理は `db/outcome_gt.py:421–458` で確認しました。",
      "prs": [
        3799
      ],
      "title": "複数の GT 版がある試合で DB QA の明示的な版指定が効かない",
      "previous_fix": {
        "commit": "8b525692c65b1ea6876b38386db9062ef0e0cfa3",
        "source": "worker",
        "status": "fixed",
        "verification": [
          {
            "status": "passed",
            "summary": "公開HEADのDB QA回帰で、同じ試合に結び付いた複数のGT版から明示指定した版を選び、台帳とQA生成に渡せることを確認した。"
          }
        ]
      }
    },
    {
      "id": "B7",
      "detail": "README どおり #3737 の固定済み reviewed_sequence 方針で `facts audit --score-test` を実行すると、`facts/audit_cli.py:232–247` が今回追加した `shot_outcome`、計測事実、レビュー済み A/B を含む台帳を生成します。`facts/test_scoring.py:26–40` の互換処理は QA の空間事実だけを除くため、元の台帳 SHA-256 を復元できず、63–66行の入力照合で採点前に拒否されます。既存の PostgreSQL 回帰は `test_fact_audit_postgres.py:192–214` の分類事実だけの fixture で旧版を模擬しており、今回増えた事実を含む固定台帳ではこの拒否を検出できません。",
      "prs": [
        3799
      ],
      "title": "#3737 の固定済み方針を同じ入力で一度だけ採点する経路が壊れる",
      "previous_fix": {
        "commit": "8b525692c65b1ea6876b38386db9062ef0e0cfa3",
        "source": "worker",
        "status": "fixed",
        "verification": [
          {
            "status": "passed",
            "summary": "公開HEADで固定方針の同率経路を保存順から復元した。明治V6の reviewed_sequence は 83c20a84…、Auto は 338a3d3a… に一致し、両方とも読み取り専用で予約開始直前に到達した。予約・test採点は0件。"
          }
        ]
      }
    },
    {
      "id": "B8",
      "detail": "入力が変わっていない v18 の `shot.miss_rate` に対する `metrics evidence --id` は、`db/statistics.py:270–291, 1340–1357` で旧世代として照合を通過します。その後は1097–1101行と1143–1148行で、方針なしの v19 台帳から明細を再計算します。たとえば継続プレーを旧実用で `legal` と数え、その打球を厳格の除外根拠に記録したセルでは、保存済み `practical.v1` の件数を返す一方、同じ打球の実用結果は新版の確定事実だけで計算され、独立した着弾根拠がなければ `null` になります。同一の根拠照会でセルと明細の採用判断が食い違います。",
      "prs": [
        3799
      ],
      "title": "旧世代の根拠照会が保存値に新版の明細を混ぜる",
      "previous_fix": {
        "commit": "8b525692c65b1ea6876b38386db9062ef0e0cfa3",
        "source": "worker",
        "status": "fixed",
        "verification": [
          {
            "status": "passed",
            "summary": "公開HEADのPostgreSQL回帰で、同じ入力の旧世代セルへの根拠照会が previous generation で拒否され、現世代の根拠を照会できることを確認した。"
          }
        ]
      }
    },
    {
      "id": "B9",
      "detail": "方針が途中の得点前後スコアを採用し、それで初めてゲームが連続する場合、`statistics_scoring.py:58–81, 116–166` はそのゲームと得点機会を実用の母集団に入れます。`statistics.py:1999–2005` のゲーム分岐は出典を付けず、2026–2044行の得点機会も現在点の勝者・サーバーなどだけを見て、機会の成立に使った前後スコアと他の点を数えません。採用した予測が分母の成立に必要でも `estimated_count: 0` と空の `by_source` を保存でき、#3752 の採用根拠の契約に反します。追加の採否テストは単独の勝者を差し替えるため、ゲームをまたぐ根拠を検査していません。",
      "prs": [
        3799
      ],
      "title": "スコア予測で成立したゲームや機会の出典が集計から落ちる",
      "previous_fix": {
        "commit": "8b525692c65b1ea6876b38386db9062ef0e0cfa3",
        "source": "worker",
        "status": "fixed",
        "verification": [
          {
            "status": "passed",
            "summary": "公開HEADの回帰で、スコア予測がゲームや得点機会の成立に必要な場合に、その予測出典が集計に含まれることを確認した。実装のローカル回帰1,088件とpush前規約425件が合格した。"
          }
        ]
      }
    }
  ]
}