## 自動進行の修正ターン

このターンは同じモデル・同じsessionのeffort=highで行う修正。
修正の識別情報は {"schema_version": 1, "repair_id": "[private identifier]", "pr": 3965}
最終報告は schema_version=2 のJSONオブジェクト1つだけにする。repair_id・prは下記の識別情報、head_shaは完全な40桁SHAを使う。responsesは下記blockersのIDすべてに対する配列。fixedは {id, status: fixed, verification: [{status, summary}, ...]} とし、head_shaに修正を含むpush済みPR HEADを記す。previous_fix が付いた指摘は、その修正を保ち、マージ対象と同じHEADで指摘の再現・回帰テストを再実行する。競合解消等でHEADが更新された場合も、更新後のHEADに対する指摘ごとの検証結果を返す。検証のstatusはpassed・failed・not_run。fixedにはpassedが必要でfailedを含めない。異議は {id, status: objected, reason}、受入条件・範囲・合意を変える必要がある場合は {id, status: needs_parent, reason} とする。範囲内で修正できる他の指摘は同じターンで直す。検証の待機が必要ならresponsesを空にし、waitに {kind, job_ids} を記す。報告を確定するときはwaitをnullにする。同じjob IDを再宣言せず、再開時は渡された結果で後続作業を進める。ローカル検証・pre-commit・規約テストを通して同じready PRへpushする。渡された指摘はレビュー資料として扱い、実装・検証方法は作業者が決める。

{
  "reason": "resolve formal review blockers",
  "head": "e629c8a0df2e6fde4e9fab95b67449097f4a433c",
  "blocker_round": 1,
  "blockers": [
    {
      "id": "B4",
      "detail": "基準版の `db_qa/schema.py:197` にあった必須フィールドを、現行の `schema.py:198–207,223–240` は両形式の共通モデルで変更している。形式番号は同じで、`extra=\"forbid\"` が適用される。`db_qa/__main__.py:108–112,328–336` は保存行をそのまま検証し、`db_qa/README.md:62` は旧版と新版の両方を読めると案内している。対象外の固定成果物を従来の形式として読み取り、新規出力に改名後のフィールドを使える形で形式の境界を明示する必要がある。",
      "failure": "`match_manifest_sha256` が欠け、保存済みの `v4_manifest_sha256` が余分なフィールドとして拒否される。採点は入力読取で停止する。固定成果物は無傷で、作成時のコードなら読み取れるが、現行READMEが案内する採点入口では使えない。",
      "prs": [
        3965
      ],
      "title": "保存済み動画QAを同じ形式番号のまま読み取れなくなる",
      "trigger": "改名前に生成した `event_vlm.db_qa_record.v2` または `.v3` のJSONLを、更新後の `python -m src.tasks.event_vlm.db_qa score` に渡す。追加条件は不要。",
      "parent_reason": "動画QAの保存記録（event_vlm.db_qa_record の v2・v3）の項目名は改名の対象から外す。親 #2750 が比較と評価に使っている固定の成果物がこの項目名を持ち、変換すると採点の入口で読めなくなる。子 #3944 の対象外に「src/tasks/event_vlm の固定の成果物（親 #2750 の管理物）」を定めている。旧形式と新形式の両方を読む互換の読み取りや、新しい形式番号の採番は行わない。修正内容: (1) src/tasks/event_vlm/db_qa の保存記録の項目名を改名前に戻す。(2) 分析DBの改名後の列を読む箇所では、DBの列名（改名後）とQA記録の項目名（保存時の名前）の対応を、読み取りの境界に明示的に書く。(3) 改名前に生成した保存済みのQA記録を score で読めることを、既存の保存記録または同じ形のテストデータで確かめる。(4) この例外と解除の条件（親 #2750 の比較が完了し、固定の成果物を作り直すとき）を db_qa のREADMEに1〜2文で書く。(5) origin/feat/issue-3696-m2-mixed-sft（親 #2750 の作業中のブランチ）が db_qa を変更しているので、このPRの db_qa への変更は最小限にし、同じ箇所に触れる場合は内容を報告する。"
    },
    {
      "id": "B1",
      "detail": "初期の取り込み `521bc7a76` の `ingest/store.py:105–133` は `v4_point_eligibility` を保存し、後のバックフィルに必要な出典ピンを行に保存していない。`0005_event_streams_and_estimates.py:141–149,260–267` はピンが揃った行だけを補完し、残りを `NOT VALID` の制約付きで保持する。PostgreSQLはこの制約を更新行には適用する。`0017_annotation_names.py:48–52,100–108,164–172` は該当行を更新する際、スナップショットの制約だけを一時解除する。既存の移行テストは現行スキーマで有効な行を作ってから `0016` へ戻すため、この履歴行を生成できない。旧リビジョンで行を作り、連続upgrade後に行の保持と新規不正行の拒否を確認するケースが必要。",
      "failure": "`ball_events.provenance_json` の更新が `ck_ball_events_stream_eligibility` に拒否される。エラーが表示され、トランザクションはロールバックされるため、行は旧版のまま残る。バックアップの復元や旧アプリの再開は可能だが、同じDBに同じ移行を再試行しても進まない。",
      "prs": [
        3965
      ],
      "title": "履歴から引き継いだ注釈行があると0017への更新が止まる",
      "trigger": "初期の取り込みで作成した `v4_point_eligibility` 付きの `ball_events` を保持し、`0005` 以降を経て `0016` まで進めたDBに `db upgrade` を実行する。追加の障害や競合は不要。",
      "previous_fix": {
        "commit": "e629c8a0df2e6fde4e9fab95b67449097f4a433c",
        "source": "worker",
        "status": "fixed",
        "verification": [
          {
            "status": "passed",
            "summary": "PostgreSQLで0004に作成した出典ピンなしの注釈行を0016経由で0017に移行した。行IDと注釈の保持、新規の不正行をCHECK制約が拒否すること、downgrade後の行の復元を確認した。"
          }
        ]
      }
    },
    {
      "id": "B2",
      "detail": "基準版の `statistics_inputs.py:177–183` は、重複ビューの除外理由が一致しない場合にすでに `excluded_annotation` を返す。`statistics.py:1310–1318` はこれを集計理由に渡す。`0017_annotation_names.py:22,72–84,137–139` は別の理由を同じ値に写し、逆変換では既存値も一律に改名する。読み取り専用の確認で既存値の往復変換と `statistics-ja.json:111–112` のキー重複を確認した。別々の理由を識別できる改名先を選び、旧DBに両方の理由があるケースで検証する必要がある。",
      "failure": "両方のキーが同じJSONにある場合は、キーの衝突エラーで移行がロールバックされる。既存の `excluded_annotation` だけを持つ行は、往復後に `excluded_in_v4` へ静かに書き換わり、元の理由コードを復元できない。更新前のバックアップからは復旧できる。フロントエンドでも同じJSONキーが重複し、後ろの文言が元の文言を上書きする。",
      "prs": [
        3965
      ],
      "title": "除外理由の改名先が既存コードと衝突する",
      "trigger": "改名前から使われていた `excluded_annotation` を持つ統計スナップショットのある `0016` のDBを更新し、`0016` へ戻す。同じ `excluded_by_reason` に `excluded_in_v4` も入っている場合は、最初の更新で発生する。追加の障害や競合は不要。",
      "previous_fix": {
        "commit": "e629c8a0df2e6fde4e9fab95b67449097f4a433c",
        "source": "worker",
        "status": "fixed",
        "verification": [
          {
            "status": "passed",
            "summary": "両方の除外理由を含む統計を移行し、excluded_by_annotationと既存のexcluded_annotationの件数がそれぞれ保たれ、downgradeで元のキーに戻ることを確認した。日本語ラベルは対照と一致し、キーの重複は0件。フロントエンド183件が合格した。"
          }
        ]
      }
    },
    {
      "id": "B3",
      "detail": "`facts/policy.py:192–219` は入力バイト列のSHA-256を方針の識別子にし、`db/statistics.py:339–345,377–385` は原文を保存して読取時に照合する。`0017_annotation_names.py:112–134` はupgradeとdowngradeの両方で原文を整形し直す。読み取り専用の計算で、コンパクトなJSONの往復後に値が一致し、SHA-256が変わることを確認した。`test_postgres.py:509–537` は最初から同じ整形規則で作った文書だけを使うため、原本の消失を検出できない。",
      "failure": "方針のJSON値は戻っても、保存したバイト列とSHA-256は戻らない。処理は成功として終了する。元の方針ファイルやバックアップがあれば原本を復元できるが、移行後のDBから元のバイト列を得ることはできない。",
      "prs": [
        3965
      ],
      "title": "移行の往復で保存済み採否方針の原本とSHA-256が変わる",
      "trigger": "改名対象の語を含む有効な採否方針を、インデントや末尾改行が標準出力と異なるJSONで `metrics generate --fact-policy` に渡して保存する。そのDBを `0017` に更新し、`0016` へ戻す。外部障害や特定のタイミングは不要。",
      "previous_fix": {
        "commit": "e629c8a0df2e6fde4e9fab95b67449097f4a433c",
        "source": "worker",
        "status": "fixed",
        "verification": [
          {
            "status": "passed",
            "summary": "BOM、空白、Unicodeのエスケープ表現が異なる採否方針を移行し、downgradeで各原本のバイト列と参照行のSHA-256が復元されることを確認した。"
          }
        ]
      }
    },
    {
      "id": "B5",
      "detail": "`deployment/build-match.sh:107–123` は `ingest_runs` が存在すれば改名後の列で試合を照合し、その後で初めて移行する。`psql` は `ON_ERROR_STOP`、シェルは `set -e` を使用する。`deployment/README.md:28–36` はスクリプト内での移行とボリュームの再利用を案内している。空DBを使った提出済みの構築は既存表の分岐を通らない。対象DBと試合を照合する保護を維持したうえで、列の参照と移行の順序を検証する必要がある。",
      "failure": "PostgreSQLが `match_manifest_sha256` を未定義の列として拒否し、スクリプトは自身の `db upgrade` に到達しない。DBの行は維持される。他の移行阻害条件がなければ、管理URLで先に `db upgrade` を実行してから再試行できる。",
      "prs": [
        3965
      ],
      "title": "再利用したWeb開発DBで構築スクリプトが移行前に停止する",
      "trigger": "同じ試合を保存した専用の `0016` DBボリュームを再起動し、新しい `build-match.sh` を実行する。通常構築と `--prepare` の両方で発生し、追加の障害や競合は不要。",
      "previous_fix": {
        "commit": "e629c8a0df2e6fde4e9fab95b67449097f4a433c",
        "source": "worker",
        "status": "fixed",
        "verification": [
          {
            "status": "passed",
            "summary": "実試合から作った専用の0016 DBで、異なる試合のピンは移行前に拒否され、同じ試合は行IDを保って0017に更新された。空DBからの構築も通過し、対照との比較で全40表の行数、29表の行ID、統計3,412セル、Web API 162応答が一致した。"
          },
          {
            "status": "passed",
            "summary": "修正コミットのpre-commitと、push済みHEADでの規約テスト370件が合格した。規約テストの所要は259.68秒。検証結果をreadyのPR #3965とIssue #3944に掲載し、検証専用のコンテナとボリュームを削除した。"
          }
        ]
      }
    }
  ],
  "wait_result": {
    "kind": "local",
    "jobs": [
      {
        "job_id": "20261208T082903Z_36b9dbd89fbf_i3944-qa-contract",
        "name": "i3944-qa-contract",
        "state": "done",
        "exit_code": 0,
        "duration_seconds": 716.43,
        "log": "[local path]",
        "log_excerpt": "ℹ fail 0"
      }
    ]
  }
}