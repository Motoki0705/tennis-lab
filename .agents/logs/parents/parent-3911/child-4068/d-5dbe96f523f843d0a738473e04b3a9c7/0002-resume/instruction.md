親からの続行指示（前ターンの独立ジョブ2件は両方 failed で終わった。前ターンはランナーが残った子プロセスを回収したため runtime_failed と記録されたが、作業内容は有効として同じセッションで続ける）:

1. `20261209T140034Z_f44cc64706fd_i4068-prepush-and-push`: push 前の規約テストで3件が失敗した。
   - tests/e2e/development/test_architecture_boundaries.py::test_library_main_guards_are_absent
   - tests/unit/utils/configuration/test_audit.py::test_repository_source_satisfies_current_audit
   - tests/unit/utils/configuration/test_contracts.py::test_all_inventoried_runtime_boundaries_expose_truthful_authorities
   新しいCLIの入口・main guard・設定境界の登録が repo の規約に合っていない可能性が高い。規約に合わせて直し、テストを例外扱いにしない。
2. `20261209T135912Z_fa8db3b4aa93_i4068-fetch-m2-base-ranges`: Hugging Face からの取得が curl の exit 28（タイムアウト）で失敗した。このマシンでは Docker レジストリの取得も同じ時間帯にタイムアウトしている。途中から再開できる取得で、最大3回まで再試行してよい。3回とも失敗したら取得を止め、`needs_parent` で返す（独立した作業は続ける）。未学習M2の重みは #4067 も使うので、取得・配置はこの子だけが行う。
3. D: の物理空きは約35 GB。配置は実測容量で判断し、4モデルの統合BF16が D: に収まらない場合は、E: の正本から直接配信する案と、D: に置く対象を絞る案を、容量と読み込み時間の実測を添えて `needs_parent` で返す。勝手に既存データを消さない。

完了したら PR を作成し、受入条件ごとの証拠を PR と子issueに残す。
