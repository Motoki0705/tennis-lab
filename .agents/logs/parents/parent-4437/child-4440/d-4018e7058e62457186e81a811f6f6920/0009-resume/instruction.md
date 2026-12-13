## 自動進行の修正ターン

このターンは同じモデル・同じsessionのeffort=highで行う修正。
修正の識別情報は {"schema_version": 1, "repair_id": "[private identifier]", "pr": 4475}
最終報告は schema_version=2 のJSONオブジェクト1つだけにする。repair_id・prは下記の識別情報、head_shaは完全な40桁SHAを使う。responsesは下記blockersのIDすべてに対する配列。fixedは {id, status: fixed, verification: [{status, summary}, ...]} とし、head_shaに修正を含むpush済みPR HEADを記す。previous_fix が付いた指摘は、その修正を保ち、マージ対象と同じHEADで指摘の再現・回帰テストを再実行する。競合解消等でHEADが更新された場合も、更新後のHEADに対する指摘ごとの検証結果を返す。検証のstatusはpassed・failed・not_run。fixedにはpassedが必要でfailedを含めない。異議は {id, status: objected, reason}、受入条件・範囲・合意を変える必要がある場合は {id, status: needs_parent, reason} とする。範囲内で修正できる他の指摘は同じターンで直す。検証の待機が必要ならresponsesを空にし、waitに {kind, job_ids} を記す。報告を確定するときはwaitをnullにする。同じjob IDを再宣言せず、再開時は渡された結果で後続作業を進める。ローカル検証・pre-commit・規約テストを通して同じready PRへpushする。渡された指摘はレビュー資料として扱い、実装・検証方法は作業者が決める。

{
  "reason": "resolve formal review blockers",
  "head": "58c997e925b91398e526d395ece7ab298c07b0a2",
  "blocker_round": 3,
  "blockers": [
    {
      "id": "R3-B1",
      "prs": [
        4475
      ],
      "title": "学習と無関係な既存の復旧receiptまで再利用できなくなる",
      "trigger": "変更前にretry_workerやresume_workersを完了した学習指定なしのcampaignを、新コードへ更新して同じRecoveryInputで再送する。追加の障害や競合は不要。",
      "failure": "保存済みresult.jsonのlearning_requestがnullでも、Pydanticのextra_forbiddenで停止する。同じ要求には同じ結果を返す既存契約が壊れる。元のreceiptとworkerの実行記録は残り、旧コードで確認できるが、新コードでの再送では回収できない。",
      "detail": "src/tasks/annotation/contracts.py:326-328でRecoveryReceiptからlearning_requestを削除した。変更前のDocument.canonical_bytesはnullも保存し、src/tasks/base/annotation/contracts.py:74-80は余分なフィールドを禁止する。src/tasks/annotation/recovery.py:344-354は既存結果を新しい型で読む。両版の型定義から構成した独立のPydantic検証で、worker_attemptの有無にかかわらず拒否を確認した。旧receiptのnullだけを明示的に受理し、学習要求の再導入を避けられる。"
    },
    {
      "id": "R3-B2",
      "prs": [
        4475
      ],
      "title": "公開工程のoperation.jsonが欠損しても完了報告が成功する",
      "trigger": "公開済みcampaignでpublish_ballのlaunch.json、終了receipt、公開snapshot、完了cacheは残っているが、対応するoperation.jsonだけが欠損した状態でstatus --detailsまたはreportを実行する。ファイル欠損以外の競合や特定のタイミングは不要。",
      "failure": "公開工程が履歴から黙って消え、state=complete、annotation.complete=trueの報告を返せる。公開操作を再照合できない事実が利用者に伝わらない。公開データとlaunchは残り、元のoperation.jsonを復元すれば再照合できる。",
      "detail": "src/tasks/annotation/controller.py:420-487はoperation.jsonだけを列挙する。変更前の487-505行にあった、学習以外のlaunchに不変のoperationがない場合の拒否も削除された。現行503-506行のpublication_failuresは取得・準備・推論だけを対象とし、683-691行はCompletionEvidence.publication_operationを検証しない。学習用の解釈を除去しても、対応するoperationを欠くlaunchの拒否は維持する必要がある。"
    },
    {
      "id": "R3-B3",
      "prs": [
        4475
      ],
      "title": "公開snapshotの実体を検証する前にworkflowが完了を返す",
      "trigger": "publish_ballの成功receiptが保存された後、参照先のsnapshot.jsonが欠損または改変された状態でController.cycle()を呼ぶ。再開時にも発生し、狭い時間窓での介入は不要。",
      "failure": "Python APIは公開receiptの参照先が無効でもworkflow.state=completeを返し、SQLiteにも完了を保存する。CLIは直後のstatusで欠損・hash不一致を検出して停止するため、APIとCLIで結果が異なる。元のsnapshotを復元すれば再照合できる。",
      "detail": "src/tasks/annotation/production.py:442-508は公開receipt自体と採用範囲を照合するが、参照先の実体を検査しない。削除前はLearning.registerがsrc/tasks/base/annotation/learning/validation.py:27-63のcheck_completionを呼び、学習未設定でもsnapshot等の参照を検証していた。現行ではsrc/tasks/base/annotation/reports.py:44-47の報告時まで検証されない。完了を返す前に共通の照合処理を呼び、snapshot欠損時のcycleを既存の公開再開テストに加えるべき。"
    },
    {
      "id": "R3-B4",
      "prs": [
        4475
      ],
      "title": "hybridの設定読込がDPT用YAMLを黙って受理する",
      "trigger": "公開されているMDDHybridConfig.loadにconfigs/model/mdd_dpt_rgb_mdd.yamlを渡す。追加の障害や競合は不要。",
      "failure": "変更前はモデル名の不一致を拒否していたが、変更後はDPT指定からMDDHybridConfigを生成し、存在head付きhybridを構築できる。モデルの取り違えが通知されない。長系列CLIと保存済み注釈checkpointの復元はこの読込経路を使用しない。",
      "detail": "src/tasks/ball_detection/models/mdd/config.py:112-135で子クラスのloadだけを削除したため、親のclassmethodが継承され、mdd_dpt_pretrainを受理してcls(**raw)を返す。両版のASTと同梱YAMLを照合し、旧hybrid設定と5ch DPT設定はname以外が同一で、全フィールドと追加制約を満たすことを確認した。#4501までモデルを残す間も、廃止したYAML読込は明示拒否する必要がある。"
    }
  ],
  "wait_result": {
    "kind": "local",
    "jobs": [
      {
        "job_id": "20261212T150201Z_6b4fbff85de8_issue-4440-r3-prepush",
        "name": "issue-4440-r3-prepush",
        "state": "done",
        "exit_code": 0,
        "duration_seconds": 471.707,
        "log": "[local path]",
        "log_excerpt": "tests/e2e/development/test_sync_github_labels.py ....................... [ 76%]\n..................                                                       [ 81%]\ntests/e2e/skills/test_knowledge_repro_paths.py .                         [ 81%]\ntests/e2e/development/test_precommit.py ...                              [ 82%]\ntests/e2e/agents_ops/test_runtime_generation.py .                        [ 82%]\ntests/e2e/development/test_license_documents.py ........................ [ 89%]\n.......                                                                  [ 91%]\ntests/e2e/development/test_readme_layout.py ............................ [ 98%]\n.....                                                                    [100%]\n\n======================= 373 passed in 302.91s (0:05:02) ========================\nPre-push pytest exited 0 in 308.06s"
      },
      {
        "job_id": "20261212T150201Z_9a855ce5fa41_issue-4440-r3-affected",
        "name": "issue-4440-r3-affected",
        "state": "done",
        "exit_code": 0,
        "duration_seconds": 798.479,
        "log": "[local path]",
        "log_excerpt": "12.23s call     tests/unit/tasks/annotation/test_benchmark_runner.py::test_benchmark_run_services_healthy_worker_after_another_fails\n8.14s call     tests/unit/tasks/annotation/test_benchmark_runner.py::test_failed_worker_requires_explicit_retry_and_recovery_is_idempotent\n6.94s call     tests/unit/tasks/base/annotation/test_learning.py::test_code_update_after_learning_failure_preserves_history_and_retries[True-False]\n4.94s call     tests/unit/tasks/base/annotation/test_learning.py::test_code_update_after_learning_failure_preserves_history_and_retries[True-True]\n4.40s call     tests/unit/tasks/base/annotation/test_learning.py::test_code_update_after_learning_failure_preserves_history_and_retries[False-True]"
      }
    ]
  }
}