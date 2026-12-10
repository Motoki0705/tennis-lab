## 自動進行の修正ターン

このターンは同じモデル・同じsessionのeffort=highで行う修正。
修正の識別情報は {"schema_version": 1, "repair_id": "[private identifier]", "pr": 4081}
最終報告は schema_version=2 のJSONオブジェクト1つだけにする。repair_id・prは下記の識別情報、head_shaは完全な40桁SHAを使う。responsesは下記blockersのIDすべてに対する配列。fixedは {id, status: fixed, verification: [{status, summary}, ...]} とし、head_shaに修正を含むpush済みPR HEADを記す。previous_fix が付いた指摘は、その修正を保ち、マージ対象と同じHEADで指摘の再現・回帰テストを再実行する。競合解消等でHEADが更新された場合も、更新後のHEADに対する指摘ごとの検証結果を返す。検証のstatusはpassed・failed・not_run。fixedにはpassedが必要でfailedを含めない。異議は {id, status: objected, reason}、受入条件・範囲・合意を変える必要がある場合は {id, status: needs_parent, reason} とする。範囲内で修正できる他の指摘は同じターンで直す。検証の待機が必要ならresponsesを空にし、waitに {kind, job_ids} を記す。報告を確定するときはwaitをnullにする。同じjob IDを再宣言せず、再開時は渡された結果で後続作業を進める。ローカル検証・pre-commit・規約テストを通して同じready PRへpushする。渡された指摘はレビュー資料として扱い、実装・検証方法は作業者が決める。

{
  "reason": "resolve formal review blockers",
  "head": "b769713d65911d96d8ff3a9324df82387a9e28b3",
  "blocker_round": 1,
  "blockers": [
    {
      "id": "B1",
      "prs": [
        4081
      ],
      "title": "内部のvLLM起動入口がqueueと待受制限を迂回できる",
      "trigger": "vLLM実行環境と利用可能なGPUがある状態で、配信モジュールの内部 `_vllm` サブコマンドを直接呼ぶ。既存ジョブの異常終了や競合は不要。",
      "failure": "training queueの予約と制限時間なしでGPUを使用でき、待受アドレスも呼出側の指定に従う。拒否エラーは返らず、期限による自動停止もない。起動したプロセスを手動で停止すればGPUを解放できる。",
      "detail": "`serving/engine/__main__.py:9` は `_vllm` の後続引数をそのままvLLM CLIへ渡す。`serving/engine/launch.py:131` のホスト固定、同:250のqueue環境確認、同:292以降の停止管理を通らない。`run` 側の確認も環境変数2個の有無しか見ず、queueの稼働中ジョブや排他枠を確認しない。`test_fidelity.py:40` は通常経路が作る引数を検査しており、内部入口の拒否は検査していない。"
    },
    {
      "id": "B2",
      "prs": [
        4081
      ],
      "title": "DB QAを対象外にした構成でA1 gatewayまで起動できない",
      "trigger": "#4021を含まないmainに #4081 を取り込み、標準の `mvp.json` とA1データでgatewayを起動する。DB QAの設定を省略するか、提出時のbundle設定を引き継ぐ。READMEの生MP4設定を使ってDB QAを要求する場合も、追加障害は不要。",
      "failure": "DB QA設定を省くと、DB QAのmanifestがない場合も、manifestだけがある場合も起動が止まり、A1とM4・M5リプレイが使えない。bundleを設定するとローダー不足で起動全体が止まる。一方、生MP4を設定するとDB QA要求が成功し、評価の固定JPEGとは異なる入力を、入力方式の区別なしで返す。A1専用の登録簿なら配信は再開できるが、`golden` はDB QAを必須とするため、その構成では実行できない。",
      "detail": "`serving/gateway/config.py:55` と同:107は、要求を受ける前に登録済みのDB QAを初期化する。標準登録簿のDB QAは `serving/registry/mvp.json:124` にあり、固定HEADとmainに `db_qa/bundle.py` がないことを確認した。`serving/fidelity.py:72` はDB QAを必須とし、同:143はgatewayと同じデコーダーを参照側にも使うため、生MP4に切り替えても固定JPEGとの差を検出できない。対象HEADのA1計測と旧HEADのgoldenの提出設定はいずれもbundleを指定していた。A1のみの起動と、DB QA要求だけが明示エラーになる経路の検証が必要。",
      "related_prs": [
        4021
      ]
    },
    {
      "id": "B3",
      "prs": [
        4081
      ],
      "title": "gateway独自の重み判定がLoRAの照合漏れと誤拒否を生む",
      "trigger": "標準の共通ベースLoRAで、有効なleaseのベースとadapterのSHA-256は一致しているが、モデルの合成SHA-256だけが異なる状態で要求する。別経路では、READMEどおりRun Aを `lora-training-base` で起動し、同じサーバーが公開する `m2-mixed-e01` を選ぶ。後者に追加障害やタイミング条件は不要。",
      "failure": "前者は拒否されず、検証されていない合成SHA-256が応答とJSONLに記録される。後者は正しい統合混合SFT重みが配信されていても、gatewayがSHA-256不一致として503を返す。正しいleaseを再発行すれば前者の誤記録を防げる。後者は別の配信形式での再起動が回避策になる。",
      "detail": "`serving/engine/profile.py:105` は登録簿APIで実ファイルを検証する。`serving/gateway/config.py:132` は別にベースとadapterの対応を組み立て、`gateway/engine.py:48` はadapter付きの場合に `lease.weights[model]` を照合しない。学習時ベースの起動は混合SFTも公開するが、`engine/profiles.json:20` に同形式がないためgateway側の期待値から漏れる。`test_gateway.py:337` の不一致試験はadapterなしのBF16だけを対象にしている。",
      "related_prs": [
        4106
      ]
    },
    {
      "id": "B4",
      "prs": [
        4081
      ],
      "title": "重み照合中は制限時間を過ぎてもGPUの排他枠を保持する",
      "trigger": "通常の `enqueue` で、E: 上の重み照合にかかる時間より短い正の `--duration` を指定する。大きな登録済み重みの通常読み取りだけで成立し、I/O障害は不要。",
      "failure": "期限を過ぎても照合処理と `all` の予約が残り、後続の学習が待たされる。照合が戻った時点で初めて時間切れが通知される。この時点ではvLLMは未起動で、照合の完了またはqueueのキャンセルで枠を回収できる。",
      "detail": "`serving/engine/launch.py:254` で期限を計算するが、同:260の同期照合を中断する仕組みがなく、同:281まで期限を調べない。queueへ渡す同:476の `--estimate-seconds` は見積もり。照合済みの600秒試験ではvLLM起動前の工程だけで約69秒を要しており、`engine/README.md:48` が示す照合を含めた上限を、その通常の起動経路でも守れない。"
    },
    {
      "id": "B5",
      "prs": [
        4081
      ],
      "title": "READMEどおりにRun Bを登録すると既存gatewayも起動に失敗する",
      "trigger": "登録簿READMEの手順で、正しい重みと来歴を持つRun Bを追加し、`live_models` 未指定の標準構成でgatewayを再起動する。追加障害は不要。",
      "failure": "gatewayは登録済みの新IDについて固定プロファイルの `KeyError` で停止し、既存4モデルも利用できなくなる。明示的に既存4モデルだけに絞れば復旧できる。Run Bを配信するには、READMEの手順にないプロファイル追加が必要。",
      "detail": "`serving/README.md:113` の追加手順は登録・配置・照合までを案内する。`serving/gateway/config.py:126` は既定で全登録モデルを列挙し、同:141で固定プロファイルを直接引く。`serving/engine/profile.py:84` もプロファイル未登録のIDを起動時に拒否するため、親の「同じ手順でRun Bを追加できる」という受入条件を満たさない。"
    }
  ],
  "wait_result": {
    "kind": "local",
    "jobs": [
      {
        "job_id": "20261210T005754Z_eba96436c9f4_i4067-review-852448-prepush",
        "name": "i4067-review-852448-prepush",
        "state": "done",
        "exit_code": 0,
        "duration_seconds": 234.239,
        "log": "[local path]",
        "log_excerpt": "tests/e2e/development/test_configuration_audit.py ......                 [ 58%]\ntests/unit/utils/configuration/test_audit.py ......                      [ 60%]\ntests/unit/utils/configuration/test_contracts.py ....................... [ 69%]\n.....................                                                    [ 76%]\ntests/e2e/tennis_scene/test_preflight_cli.py .                           [ 76%]\ntests/e2e/development/test_license_documents.py ........................ [ 85%]\n.......                                                                  [ 88%]\ntests/e2e/development/test_readme_layout.py ............................ [ 98%]\n.....                                                                    [100%]\n\n======================= 278 passed in 229.42s (0:03:49) ========================\nPre-push pytest exited 0 in 234.07s"
      }
    ]
  }
}