## 自動進行の修正ターン

このターンは同じモデル・同じsessionのeffort=highで行う修正。
修正の識別情報は {"schema_version": 1, "repair_id": "[private identifier]", "pr": 4126}
最終報告は schema_version=2 のJSONオブジェクト1つだけにする。repair_id・prは下記の識別情報、head_shaは完全な40桁SHAを使う。responsesは下記blockersのIDすべてに対する配列。fixedは {id, status: fixed, verification: [{status, summary}, ...]} とし、head_shaに修正を含むpush済みPR HEADを記す。previous_fix が付いた指摘は、その修正を保ち、マージ対象と同じHEADで指摘の再現・回帰テストを再実行する。競合解消等でHEADが更新された場合も、更新後のHEADに対する指摘ごとの検証結果を返す。検証のstatusはpassed・failed・not_run。fixedにはpassedが必要でfailedを含めない。異議は {id, status: objected, reason}、受入条件・範囲・合意を変える必要がある場合は {id, status: needs_parent, reason} とする。範囲内で修正できる他の指摘は同じターンで直す。検証の待機が必要ならresponsesを空にし、waitに {kind, job_ids} を記す。報告を確定するときはwaitをnullにする。同じjob IDを再宣言せず、再開時は渡された結果で後続作業を進める。ローカル検証・pre-commit・規約テストを通して同じready PRへpushする。渡された指摘はレビュー資料として扱い、実装・検証方法は作業者が決める。

{
  "reason": "resolve formal review blockers",
  "head": "96146ed06e8388f3c3e789048edf0c54ccdd429c",
  "blocker_round": 1,
  "blockers": [
    {
      "id": "B1",
      "prs": [
        4126
      ],
      "title": "選手数を変更しても別設定の再構成と統計を再利用する",
      "trigger": "`--players-per-side 2` で試合を公開した後、同じ入力・出力先・実装で `--players-per-side 1` に変えて再実行する。追加の障害や競合は不要。",
      "failure": "設定変更が拒否されず、`manifest: reused` と表示して4選手の公開シーンを返す。統計も指定した場合は4選手のシーンを使い、既存の統計があればそのまま再利用する。指定との不一致は利用者に通知されない。既存成果物は残り、別の再構成・統計出力先を選べば復旧できる。",
      "detail": "`src/tennis_scene/match_pipeline/__main__.py:227` の進捗識別に選手数がなく、同ファイルの253行で完了済み目録を返す。選手数は313、331、356行で追跡・Codex注釈・シーン組立に渡る。main は選手数を再構成設定に含めていた。既存入口テストの設定変更は `--export-crf` を変えるため、この退行を検出できない。`tests/integration/tennis_scene/test_match_pipeline.py:875`"
    },
    {
      "id": "B2",
      "prs": [
        4126
      ],
      "title": "シングルスの試合は公開後に分析取り込みで停止する",
      "trigger": "README が案内する `--players-per-side 1` と統計出力を指定し、2選手のシーンが正常に公開される。既定のレビュー済みモードと明示したAIモードの両方で起きる。追加の障害は不要。",
      "failure": "統計の前提となる取り込みが `invalid body-placement mask` で失敗する。入口は終了値1を返し、レビュー待ちにも統計出力にも進まない。公開済み目録は残り、専用DBは片付けられる。同一コマンドや目録からの分析を再実行しても、同じ2選手のシーンでは復旧できない。",
      "detail": "`src/tennis_scene/README.md:14` はシングルスを案内する。`src/tennis_scene/analytics/match_build/build.py:315` は両モードで `annotated_sequence` を取り込み、`src/tennis_scene/analytics/ingest/sequence.py:55` から選手観測を構築する。`src/tennis_scene/analytics/player_observations/inputs.py:157` は4選手分のマスクを必須とする。合成入口テストは `--players-per-side 1` を使うが、902行で分析全体を代替しているため、実際の接続で起きる停止を検出しない。"
    },
    {
      "id": "B3",
      "prs": [
        4126
      ],
      "title": "レビュー後に再開した統計に旧チェックサムの取り込み監査が残る",
      "trigger": "人手スコアが連続する試合を既定モードでレビュー待ちまで進め、有効な終了原因レビューを保存して同じコマンドを再実行する。追加の障害や競合は不要。",
      "failure": "再開は成功するが、出力に含まれる `ingest-audit.json` はレビュー前の `SHA256SUMS` を指し、進捗と再構築したDBはレビュー後の版を指す。取り込み監査を最終成果物の来歴として照合すると不一致になる。警告は出ず、同じ出力先での再実行でも監査は更新されない。レビュー登録済みの試合を新しい統計出力先で構築すれば、同じ版の監査を生成できる。",
      "detail": "`src/tennis_scene/analytics/match_build/build.py:620` はレビュー登録後のチェックサムを進捗に保存する一方、732〜748行は完了済み監査を入力の版に関係なく再利用する。`src/tennis_scene/analytics/ingest/audit.py:315` は監査に一覧全体のSHA-256を記録する。#4127 の `reviewed-resume.json` にも一覧の変更と監査の再利用が記録されている。`tests/unit/tennis_scene/analytics/test_match_build.py:200` は監査の呼び出し回数のみを確認している。"
    },
    {
      "id": "B4",
      "prs": [
        4126
      ],
      "title": "公開済み目録からの初回AI集計で変更済みの同期映像を見逃す",
      "trigger": "公開後に同期クリップのMP4を同名で置き換え、目録と `SHA256SUMS` を維持したまま、新しい出力先で `analytics match-build run --mode annotated_sequence --strict` を実行する。レビューは未編集でよく、競合や中断は不要。",
      "failure": "初回は変更済み映像のファイル情報を基準として保存し、以前の映像に基づくシーンと注釈から統計を生成する。映像の来歴は旧SHA-256のままで、利用者に差し替わりを知らせない。同じ出力先で再実行してもこの変更は検出されない。`match_manifest verify` で不一致箇所を確認し、元のMP4を戻すか、変更後の映像から再構成して新しい出力先を使えば復旧できる。",
      "detail": "`src/tennis_scene/analytics/match_build/build.py:620` は前回のファイル情報がある場合にのみ差分を比較して全体を検証する。同ファイルの669行で、このAI経路は映像実体を照合する終了原因保存を省く。`src/tennis_scene/analytics/ingest/match_reader.py:127` は目録とシーンの参照を照合するが、MP4の内容はハッシュしない。既存の媒体改変テストは公開後の動画入口を再実行するため、目録を直接渡す初回の抜けを検出しない。"
    }
  ],
  "wait_result": {
    "kind": "local",
    "jobs": [
      {
        "job_id": "20261210T041849Z_d7bfe9c07f44_issue-4033-review-blockers",
        "name": "issue-4033-review-blockers",
        "state": "failed",
        "exit_code": 1,
        "duration_seconds": 195.064,
        "log": "[local path]",
        "log_excerpt": "2.17s call     tests/integration/tennis_scene/test_match_pipeline.py::test_stage_deadline_records_timed_out_worker\n2.01s call     tests/integration/tennis_scene/test_match_pipeline.py::test_annotation_attempt_cleans_up_its_child[deadline]\n1.81s call     tests/unit/tennis_scene/test_match_manifest.py::test_manifest_rejects_missing_retained_multiview_inputs[retained_descriptor]\n1.37s call     tests/unit/tennis_scene/test_match_manifest.py::test_manifest_rejects_missing_retained_multiview_inputs[upstream_array]\n1.34s setup    tests/unit/tennis_scene/test_match_manifest.py::test_manifest_rejects_missing_retained_multiview_inputs[retained_descriptor]\n======================== 94 passed in 153.81s (0:02:33) ========================\nAffected pytest exit=0 seconds=159\nsingles-annotated exit=1 seconds=32\n<path> SAWarning: Can't validate argument 'dialect_options'; can't locate any SQLAlchemy dialect named 'dialect'\n  context.run_migrations()\nanalytics: Joint inference requires a doubles game match\nanalytics: Analytics stage ingest exited with status 1"
      }
    ]
  }
}