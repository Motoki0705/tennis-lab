## 自動進行の修正ターン

このターンは同じモデル・同じsessionのeffort=highで行う修正。
修正の識別情報は {"schema_version": 1, "repair_id": "[private identifier]", "pr": 3989}
最終報告は schema_version=2 のJSONオブジェクト1つだけにする。repair_id・prは下記の識別情報、head_shaは完全な40桁SHAを使う。responsesは下記blockersのIDすべてに対する配列。fixedは {id, status: fixed, verification: [{status, summary}, ...]} とし、head_shaに修正を含むpush済みPR HEADを記す。previous_fix が付いた指摘は、その修正を保ち、マージ対象と同じHEADで指摘の再現・回帰テストを再実行する。競合解消等でHEADが更新された場合も、更新後のHEADに対する指摘ごとの検証結果を返す。検証のstatusはpassed・failed・not_run。fixedにはpassedが必要でfailedを含めない。異議は {id, status: objected, reason}、受入条件・範囲・合意を変える必要がある場合は {id, status: needs_parent, reason} とする。範囲内で修正できる他の指摘は同じターンで直す。検証の待機が必要ならresponsesを空にし、waitに {kind, job_ids} を記す。報告を確定するときはwaitをnullにする。同じjob IDを再宣言せず、再開時は渡された結果で後続作業を進める。ローカル検証・pre-commit・規約テストを通して同じready PRへpushする。渡された指摘はレビュー資料として扱い、実装・検証方法は作業者が決める。

{
  "reason": "resolve formal review blockers",
  "head": "f312ea206473d4c8aaac9c60bd28cdd54940d5ae",
  "blocker_round": 1,
  "blockers": [
    {
      "id": "B1",
      "prs": [
        3989
      ],
      "title": "生成された試合のファイル構成が合意済みの `match_001` と異なる",
      "trigger": "固定HEADで `match_001` の `clip_000`、`clip_001`、`clip_033` を別の出力先へ生成し、同じクリップの既存配置と比較します。追加の障害やタイミングは不要です。",
      "failure": "#3786 の「同じファイル構成・スキーマ」という受入条件を満たしていません。生成側には索引が参照する558ファイルが加わり、ファイル名の型で198種類の追加があります。目録検証と既存リーダーは成功するため、通常の成功表示からこの差は分かりません。同じ入力で再実行しても保存対象は同じです。構成を揃えるか、許容する差を受入条件として確定する必要があります。",
      "detail": "`src/tennis_scene/match_pipeline/publication.py:107` は各クリップの索引から保存対象を集めます。#4101 の比較記録 `knowledge/runs/run-i3786-combined-full/README.md` では `ball_detection` 180件、`ball_points` 300件、追加の `scene_assembly` 78件を確認しています。独立評価ラベル2種類の欠落や検出数に応じる配列shapeの差も記録されています。親の照合記録では、追加部品による69クリップ換算の増分を約55 GiBと見積もり、差の許容は人間の判断待ちです。 [親の照合記録](https://github.com/Motoki0705/tennis-lab/issues/3781#issuecomment-7557539281) · [実データ検証 #4101](https://github.com/Motoki0705/tennis-lab/pull/4101)",
      "related_prs": [
        4101
      ]
    },
    {
      "id": "B2",
      "prs": [
        3989
      ],
      "title": "注釈で許容する勝者の欠測をWeb取り込みが拒否する",
      "trigger": "人の勝者が未確定のクリップ、または人の勝者は確定済みでCodexが勝者のコート側を `null` としたクリップを含む試合を生成し、READMEのWeb取り込みを実行します。どちらも生成側が許容する状態で、追加の障害やタイミングは不要です。",
      "failure": "試合生成と目録検証は成功しますが、`build-match.sh` の `outcome-gt store` が該当クリップを理由付きで拒否し、後続処理が止まります。勝者チームと勝者のコート側は終了原因レビューの編集対象外です。目録の更新や同じコマンドの再実行では解消しません。",
      "detail": "`src/tennis_scene/match_pipeline/ai_annotation.py:126` は `winner_end` の `null` を許容し、同384・462–467行は未確定の `winner_team` と未判定の `winner_side` をそのまま保存します。`src/tennis_web/deployment/build-match.sh:156` から到達する `src/tennis_scene/analytics/point_outcome/ground_truth.py:315–335` の判定を読み取り専用で抽出して実行し、スコアとの照合を無効にしても、チーム欠測とコート側欠測がそれぞれ拒否されることを確認しました。`src/tennis_scene/point_outcomes.py:27–32` は両フィールドのレビュー変更を許可しません。合成入口テストもチームの `null` を確認しますが、`outcome-gt store` には到達しません。"
    },
    {
      "id": "B3",
      "prs": [
        3989
      ],
      "title": "入口が受け付ける5視点の試合を終了原因レビューで開けない",
      "trigger": "5視点の試合をREADMEの手順で生成し、完成した試合を同じ手順の終了原因レビューに渡します。追加の障害やタイミングは不要です。",
      "failure": "レビューCLIが `A review video can show up to four cameras` で停止し、レビュー画面を生成できません。完成済み試合は残りますが、レビュー対象クリップの変更や同じコマンドの再実行では、各クリップが5視点のままなので復旧できません。",
      "detail": "`src/tennis_scene/match_pipeline/inputs.py:38–42` および `src/tennis_scene/README.md:20–34` は5視点を許容し、生成後にレビューへ案内します。既存の `src/tennis_scene/human_annotation/point_outcome_review/__init__.py:34–41,67–70` は4枠固定で、5視点を映像生成前に拒否します。提出された実データ検証は4視点、合成入口テストは3視点です。"
    },
    {
      "id": "B4",
      "prs": [
        3989
      ],
      "title": "人手注釈の複製後に中断すると同じコマンドで再開できない",
      "trigger": "初回実行の `match_inputs` で作業側の人手注釈4ファイルが保存された後、段の `complete` が `progress.json` に記録される前に中断し、同じコマンドを再実行します。この区間には複製した元動画の全件ハッシュ計算が含まれます。別の障害や他プロセスによる編集は不要です。",
      "failure": "再実行は既存の元動画をハッシュ照合した後、同一内容の人手注釈を一般の編集競合と判定し、`StaleAnnotationError` で停止します。入力元と複製済みファイルは残ります。作業側の `match.json` と `human_annotation/{sync,clips,score}.json` の4ファイルを退避すれば元動画の複製を再利用できますが、READMEが案内する同じコマンドだけの再開は失敗します。",
      "detail": "`src/tennis_scene/match_pipeline/inputs.py:74–100` は動画の再利用を照合した後、`expected_digest` を渡さずに `save_annotation` を呼びます。`src/tennis_scene/human_annotation/storage.py:259–270` は既存ファイルのダイジェストと既定値 `None` を比べ、同一内容かを調べる前に拒否します。`src/tennis_scene/match_pipeline/progress.py:72–98` は未完了段を再実行し、成果物のハッシュ計算後に完了を記録します。合成入口テストの中断箇所はAI注釈と選手ID段で、この保存境界は検証していません。"
    }
  ],
  "wait_result": {
    "kind": "local",
    "jobs": [
      {
        "job_id": "20261209T163647Z_475c3f386160_i3786-review1-prepush",
        "name": "i3786-review1-prepush",
        "state": "done",
        "exit_code": 0,
        "duration_seconds": 253.826,
        "log": "[local path]",
        "log_excerpt": "tests/e2e/development/test_sync_github_labels.py ....................... [ 76%]\n..................                                                       [ 81%]\ntests/e2e/skills/test_knowledge_repro_paths.py .                         [ 81%]\ntests/e2e/development/test_precommit.py ...                              [ 82%]\ntests/e2e/agents_ops/test_runtime_generation.py .                        [ 82%]\ntests/e2e/development/test_license_documents.py ........................ [ 89%]\n.......                                                                  [ 91%]\ntests/e2e/development/test_readme_layout.py ............................ [ 98%]\n.....                                                                    [100%]\n\n======================= 370 passed in 248.88s (0:04:08) ========================\nPre-push pytest exited 0 in 253.63s"
      },
      {
        "job_id": "20261209T163647Z_5a483fc428e9_i3786-review1-regressions",
        "name": "i3786-review1-regressions",
        "state": "done",
        "exit_code": 0,
        "duration_seconds": 142.191,
        "log": "[local path]",
        "log_excerpt": "tests/unit/tennis_scene/human_annotation/test_web_exporting.py::test_failed_directory_exchange_keeps_existing_clip \n[gw0] [ 70%] PASSED tests/unit/tennis_scene/human_annotation/test_web_exporting.py::test_failed_directory_exchange_keeps_existing_clip \ntests/unit/tennis_scene/human_annotation/test_web.py::test_failed_save_keeps_project_and_history \n[gw2] [ 89%] PASSED tests/unit/tennis_scene/human_annotation/test_web.py::test_failed_save_keeps_project_and_history "
      }
    ]
  }
}