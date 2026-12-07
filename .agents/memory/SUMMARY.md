# 共有memory SUMMARY

各層の要点はエントリから自動生成する。作業を始める前に読み、詳細は層の索引から辿る。[memory skill](../skills/memory/SKILL.md) に読み方と更新手順がある。memoryの観察とコードが食い違った場合はコードを確認する。

## [workflow](workflow/index.md) — 作業のコツ

- 親たちへの一斉指示は、応答した親から進め、人間の操作が必要な手順を送信した親がまとめて伝える。

## [decision](decision/index.md) — ユーザーの判断

- 判断を仰ぐのは未決の事項だけにし、各選択肢に具体的な説明を添える。
- 人物の向きのように人間が判断しにくい手動注釈を評価の前提にせず、代替指標と動画確認を使う。
- 指標記録済みでbackfill不能な旧ckptの手動削除は認められた（2026-06-21 PLCS）。通常のpruneは検証済み予測を要求する。
- Colabの複数条件の学習は1セッションで順に実行し、VMを作り直しても保存済みの段階とcheckpointから再開できるようにする。
- 独立した目的の変更は別PRに分ける。同じ目的を成立させる実装・テスト・文書はまとめる。
- 評価・学習は条件を変えない最速化を入れ、GPUを空けない（次jobを先に積む）。
- 保留の基準は、保留側の予測の実例と正解率で決める。
- 人間が確定した得点側・スコア記録（Clip Studio の projects.json など）は正解とし、映像からのAI判断と食い違ったらAI判断の誤りとして直す。
- PR CI・main push CIは使用しない。通常PRはレビューと修正後にそのままマージし、記録専用PRはローカル検証と親受入でマージする。
- 非商用研究限定の外部手法コードは研究用途として使ってよい。改変はMotoki0705配下の公開forkにcommitし、tennis-labには接続コード・固定commit・ライセンス情報だけを置く。
- 一度限りの実験進行用コードは常設のsrcから除き、再現に必要なscriptと実行時点の記録をknowledgeに残す。
- 公開文書は英語を既定にし、日本語・簡体字中国語を別ファイルで維持する。資産のハッシュ値はコードに置く。
- 実装名から機能・方式が伝わるようにし、Issue番号は追跡情報に置く。knowledgeの既存run IDは保全する。
- 範囲・完了条件に必須でない追加計測は、安価でも推奨しない（2回繰り返された判断）。観測と未特定の点を記録して終える。
- Tennis Web（src/tennis_web）のフロントエンド実装を委任するときは、Sol（Codex）ではなくOpusを共通ランナーで起動する。
- 学習用Web資料は、明示ライセンスに加え、収集が禁止されていない公開資料を30条の4で非公開の内部学習に使う。規約が個人利用に限る資料は除外し代替を探す。

## [environment](environment/index.md) — 環境の癖

- WSL2のVMが動いたままdistroが再起動する場合がある。旧プロセスの回収はPID 1の開始時刻とプロセス一覧で確認する。
- WSL2で学習がtracebackなしに複数回止まり、RAM上限への到達が疑われた。別件ではメモリ不足で親のbackground workerが終了した。
- nvidia-smi照会のタイムアウトで監視が生きたworkerを止めた。0.17秒前にもheartbeatは更新されていた。
- WSL2のPLCS multiview学習では16GB GPUのVRAM上限付近でWindowsホストが短周期に固まった。ピークVRAMに余裕を残す。

## [gotcha](gotcha/index.md) — 落とし穴

- 親CLIのE2Eで識別子の曖昧さが出たら、pytestから実セッションIDを外して同じテストを比べる。
- 合意改訂でレビュー進行の権限が古くなる。同じPR集合のmerge-confirmが古い確認runを返したら、未確認の別の関連マージ済みPRも指定すると新しいrunを作れる。
- 実行中のbashスクリプトを同じinodeに上書きすると、途中から変更後の処理を実行する場合がある。一時ファイルから置き換える。
- run-workerは子Issue本文（review-requestの証拠を含む）を指示に同梱し、workerログもmainに残る。独立判定は結果のない新しい子Issueで委任する。
- boardは「回復/悪化」や「腰/肩」を受理する。「回復/悪化/coverage」は私的パスとして拒否されるため、中黒で区切る。
- S1身体配置の診断に solver の wall_seconds が入り、artifact IDと下流のID・execution keyが実行ごとに変わる。バイト一致は計時値を正規化するか配列単位で比べる。
- Claude Codeの会話を再開したら監視プロセスの生存とjobの状態を確かめる。以前の会話が終わると監視も止まった例がある。
- Codexワーカーのeventsに429の再接続エラーが1件でも残ると、最終報告まで完了したターンもruntime_errorになり、宣言した待機の結果が渡らない。final.mdとjob状態を照合して手動で再開する。
- codex-followupのtimerは作成時のスクリプトを絶対パスで参照する。timerが動いている間はそのcheckoutの変更や削除に注意する。
- Codex注釈workerに曖昧な途中終了条件を渡すと短時間で止まった例がある。作業範囲・時間上限・終了条件を具体化する。
- Colabでは修正待ち約1.4時間で割当が消え、VMに取得していた入力を取り直した例がある。
- create-childは子specの「依存関係」節の#番号を先行子とみなす。既存の子でない番号（他親のissueなど）があると拒否されるので、その節には番号を書かない。
- 汎用のignore規則で新しいlib・runs・JSONが一括stageから抜けることがある。git check-ignoreで確認する。
- 記録専用PRを開き直しても同じbaseのtest merge SHAがずれる場合がある。比較の修復が必要ならmainを取り込み、新HEADで実行証拠を更新する。
- NHTのgitlinkと実checkoutのずれは実行版に影響する。submodule内の未追跡設定を整理する前にsceneの参照を確かめる。
- 親CLIが「registry changed during GitHub retrieval」で終了値2なら同じ操作を再実行する。run-worker起動中は台帳を書く別操作を避ける。
- pre-commitのmypyは対象のstagedファイルをfollow-imports=skipで検査する。全体検査と違う型エラーは同じ対象で再現する。
- record-result の後に同じ子のworkerを再開すると、release --ended が子の検証不足で拒否される。最新turnの結果で record-result をやり直す。
- kg_repro_paths は行頭の PYTHONPATH="$PWD..." \ をrepo rootと解釈せずERRORにする。export PYTHONPATH=... の独立した行にする。
- run-workerはワーカーのターン終了まで戻らない。timeoutで切るとワーカーがSIGTERMで止まり、再開が follow-up is active で拒否される。手動親はstop-workerで閉じてから再開する。
- spin setup-nhtは実行したcheckoutのNHTに共通コマンドを結び付ける。作業用worktreeでは専用の実行パスで試す。
- 共有.venvの依存はgit-syncでは更新されない。jsonschemaやanalyticsのsqlalchemy等が無ければ、同期せず別dirのoverlayで補う。
- 共有.venvで使われるsrcは実行時のカレントディレクトリで決まる。試すworktreeから実行・enqueueする。
- 依存先がopenの子は、依存先PRのheadがbranchの祖先であることを再開時に検査する。依存先の修正後は、親がそのheadを子のbranchへmergeしてから再開する。
- 共有venvのstandalone Pythonではimport testsがsite-packagesを指す場合がある。pytestと同じimport解決を前提にしない。
- queue workerのPATHは最小で、nvidia-smi等が見つからない。jobでは絶対パスを使う。
