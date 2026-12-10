## 自動進行の修正ターン

このターンは同じモデル・同じsessionのeffort=highで行う修正。
修正の識別情報は {"schema_version": 1, "repair_id": "[private identifier]", "pr": 3936}
最終報告は schema_version=2 のJSONオブジェクト1つだけにする。repair_id・prは下記の識別情報、head_shaは完全な40桁SHAを使う。responsesは下記blockersのIDすべてに対する配列。fixedは {id, status: fixed, verification: [{status, summary}, ...]} とし、head_shaに修正を含むpush済みPR HEADを記す。previous_fix が付いた指摘は、その修正を保ち、マージ対象と同じHEADで指摘の再現・回帰テストを再実行する。競合解消等でHEADが更新された場合も、更新後のHEADに対する指摘ごとの検証結果を返す。検証のstatusはpassed・failed・not_run。fixedにはpassedが必要でfailedを含めない。異議は {id, status: objected, reason}、受入条件・範囲・合意を変える必要がある場合は {id, status: needs_parent, reason} とする。範囲内で修正できる他の指摘は同じターンで直す。検証の待機が必要ならresponsesを空にし、waitに {kind, job_ids} を記す。報告を確定するときはwaitをnullにする。同じjob IDを再宣言せず、再開時は渡された結果で後続作業を進める。ローカル検証・pre-commit・規約テストを通して同じready PRへpushする。渡された指摘はレビュー資料として扱い、実装・検証方法は作業者が決める。

{
  "reason": "resolve formal review blockers",
  "head": "e571db6fce3d50a47fb42d995f9e6b0479c2a098",
  "blocker_round": 2,
  "blockers": [
    {
      "id": "R2-B1",
      "prs": [
        3936
      ],
      "title": "試合時刻が重ならなくても同じ元動画フレームが分割をまたぐ",
      "trigger": "隣接する2クリップを標準エクスポーターで切り出し、一方をtrain、もう一方をvalまたはtestに置いた試合目録で `post_train prepare` を実行する。例えば収録・出力ともに59.94 fpsで、試合時刻をフレーム換算した区間が `[0, 59.6)` と `[59.6, 119.6)`、カメラの同期オフセットが0.7フレームの場合。追加の障害や実行中の操作は不要。",
      "failure": "両区間は試合時刻上の重複検査を通るが、先のクリップの末尾と後のクリップの先頭は、同じカメラの元動画フレーム60になる。準備は警告なしで成功し、同じ観測に由来する入力が学習と評価の両方に入る。復旧には切り出し範囲または分割を直し、目録を再生成して新しい準備出力を作る必要がある。",
      "detail": "`post_training/dataset.py:103` と `:181` は試合時刻だけを検査する。`human_annotation/export.py:173` と `:278` は丸めた出力フレーム数とカメラ別の元動画区間を保存し、`human_annotation/timeline.py:29` は元動画フレームを最近傍に丸める。この例は読み取り専用の計算で確認した。現行の276区間では重複は0件だった。カメラ別の元動画区間も検査し、境界が同じ元フレームに丸められるケースを回帰テストに含める。"
    },
    {
      "id": "R2-B2",
      "prs": [
        3936
      ],
      "title": "独立採点の対象を試合内の評価入力から決定していない",
      "trigger": "47/11/11の分割を維持し、test内で独立採点の対象を1本入れ替える。有効な採点ラベル6本を試合内に置き、目録を再生成して新しいハッシュで `post_train prepare` を実行する。追加の障害やタイミング条件は不要。",
      "failure": "準備処理は試合の採点ラベル一覧を参照せず、コードに固定された旧対象のラベルを探して、SHA256SUMSにそのファイルがないというエラーで停止する。固定6本と異なる有効な採点対象を使うには、入力の更新に加えてコード変更が必要になる。現行の採点6本に戻せば再試行できる。",
      "detail": "`post_training/dataset.py:33` の `INDEPENDENT_TEST` を `:91` と `:248` が採点対象の決定に使う。置換後の統合テストも `test_motion_post_training.py:206` でこの定数を差し替えている。試合目録に含まれる採点ラベルから対象を決め、6本すべてがtestに属することを検証すれば、現行の6本を維持しながら試合内の入力を正本にできる。"
    },
    {
      "id": "R2-B3",
      "prs": [
        3936
      ],
      "title": "広域コーパスが新旧キーの混在した評価設定を受理する",
      "trigger": "#3275の既存設定を移行するときに `meiji.match_directory` を追加し、旧キーの `meiji.manifest` または `meiji.gt_dirs` を残したまま `wide_domain_corpus population` を実行する。他の入力が有効であれば、追加の障害やタイミング条件は不要。",
      "failure": "コマンドは旧指定を警告なしで無視し、試合ディレクトリの評価入力で母集団を生成する。旧設定の指定を拒否する確認条件を満たさず、保存された設定に残る評価入力と実際に使った入力が食い違う。旧キーを削除し、正しい設定で母集団を再生成すれば復旧できる。",
      "detail": "`scripts/analysis/wide_domain_corpus.py:71` は新しい2キーを取り出すだけで、余分なキーを検査しない。旧キーだけの設定は `match_directory` の欠落で停止する。`tests/unit/scripts/test_wide_domain_corpus.py:32` は新形式だけを渡しており、混在時の受理を検出できない。"
    },
    {
      "id": "R2-B4",
      "prs": [
        3936
      ],
      "title": "SFT公開生成がディレクトリ名だけで固定試合のRAWを認定する",
      "trigger": "登録上は別の試合である4カメラ分のディレクトリを `match_001` という名前で配置し、有効な固定短窓・教師・Web入力とともに `sft assemble --match` に渡す。RAW 4本のハッシュが互いに異なり、Web素材とも重ならない場合、追加の障害や実行中の操作は不要。",
      "failure": "別試合のRAWハッシュが固定短窓の録画IDに結び付けられ、誤った録画来歴を持つ公開用目録が成功扱いで生成される。生成時に返された目録ハッシュを使う通常の `verify` も、その目録に記録済みの録画ハッシュで隔離を再計算するため、元の試合との不一致を検出できない。正しい試合入力で公開用出力を作り直せる。",
      "detail": "`sft/release.py:419` は `MatchLayout.match_id` を検査するが、この値は `match_layout.py:63` でディレクトリ名から得られる。試合登録や試合目録と照合せず、`release.py:508` と `:539` が求めた値を来歴に使う。`release.py:587` の検証も保存値を再利用する。#3938のバイト一致は正しいRAW 4本で確認されている。登録IDと固定録画のハッシュを公開生成時に照合すれば、取り違えを拒否できる。"
    }
  ],
  "wait_result": {
    "kind": "local",
    "jobs": [
      {
        "job_id": "20261208T073306Z_240c51c7d047_issue3927-r2-prepush",
        "name": "issue3927-r2-prepush",
        "state": "done",
        "exit_code": 0,
        "duration_seconds": 332.075,
        "log": "[local path]",
        "log_excerpt": "..............................                                           [ 57%]\ntests/unit/utils/configuration/test_audit.py ......                      [ 59%]\ntests/unit/utils/configuration/test_contracts.py ....................... [ 68%]\n.....................                                                    [ 76%]\ntests/e2e/tennis_scene/test_preflight_cli.py .                           [ 76%]\ntests/e2e/development/test_license_documents.py ........................ [ 85%]\n.......                                                                  [ 87%]\ntests/e2e/development/test_readme_layout.py ............................ [ 98%]\n.....                                                                    [100%]\n\n======================= 272 passed in 325.33s (0:05:25) ========================\nPre-push pytest exited 0 in 331.77s"
      },
      {
        "job_id": "20261208T073306Z_ff98c96132b6_issue3927-r2-input-provenance",
        "name": "issue3927-r2-input-provenance",
        "state": "done",
        "exit_code": 0,
        "duration_seconds": 64.916,
        "log": "[local path]",
        "log_excerpt": "R2-B1: 276 camera source ranges across 69 clips passed the split check\nR2-B2: six independent scoring annotations match the prior preparation pins\nR2-B4: four RAW recordings match the original SFT release; manifest SHA-256 6676ad3a2b895449a1b8f2e04b1531caec91eafe3d0b101063b5c0c13629c285"
      }
    ]
  }
}