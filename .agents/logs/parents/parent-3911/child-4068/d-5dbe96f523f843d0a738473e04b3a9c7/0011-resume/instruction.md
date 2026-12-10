## 自動進行の修正ターン

このターンは同じモデル・同じsessionのeffort=highで行う修正。
修正の識別情報は {"schema_version": 1, "repair_id": "[private identifier]", "pr": 4106}
最終報告は schema_version=2 のJSONオブジェクト1つだけにする。repair_id・prは下記の識別情報、head_shaは完全な40桁SHAを使う。responsesは下記blockersのIDすべてに対する配列。fixedは {id, status: fixed, verification: [{status, summary}, ...]} とし、head_shaに修正を含むpush済みPR HEADを記す。previous_fix が付いた指摘は、その修正を保ち、マージ対象と同じHEADで指摘の再現・回帰テストを再実行する。競合解消等でHEADが更新された場合も、更新後のHEADに対する指摘ごとの検証結果を返す。検証のstatusはpassed・failed・not_run。fixedにはpassedが必要でfailedを含めない。異議は {id, status: objected, reason}、受入条件・範囲・合意を変える必要がある場合は {id, status: needs_parent, reason} とする。範囲内で修正できる他の指摘は同じターンで直す。検証の待機が必要ならresponsesを空にし、waitに {kind, job_ids} を記す。報告を確定するときはwaitをnullにする。同じjob IDを再宣言せず、再開時は渡された結果で後続作業を進める。ローカル検証・pre-commit・規約テストを通して同じready PRへpushする。渡された指摘はレビュー資料として扱い、実装・検証方法は作業者が決める。

{
  "reason": "resolve formal review blockers",
  "head": "78fa29ad2864cf093a4abd0f2a38d0e9ea910fea",
  "blocker_round": 1,
  "blockers": [
    {
      "id": "B1",
      "prs": [
        4106
      ],
      "title": "A1 の来歴カードが実際の学習 manifest と異なる SHA-256 を返す",
      "trigger": "PR の登録簿と既存 knowledge で `model_provenance` の `m2-a1-e03` カードを生成する。追加の障害やタイミング条件は不要。",
      "failure": "カードは確認済みの来歴として `…640c1f1e3f5b24d3f1280` を返す。実際の epoch-03 checkpoint が記録する学習 manifest は `…641fe9a31b28cc6db3` で、表示から学習入力を再照合すると失敗する。カードの生成は成功し、利用者に不一致は伝わらない。正本の knowledge を学習記録に合わせて訂正し、カードを再生成すれば復旧できる。",
      "detail": "`src/tasks/event_vlm/serving/provenance.py:66` で checkpoint と統合重みの登録値を照合した後、83行目で学習 manifest の値を knowledge ノード 000041 の19行目から転記する。E: の実 `checkpoint.json` を読み、ファイル自体の SHA-256 が登録値 `ff05953fbedb…` と一致すること、および内部の `identity.train_manifest_sha256` が #3585 の学習時ログと一致することを確認した。PR 本文のカード例にも誤った値が出ている。"
    },
    {
      "id": "B2",
      "prs": [
        4106
      ],
      "title": "重みファイルのリンクを通じて checkpoint_root の外を配信元にできる",
      "trigger": "登録済みの BF16 または adapter のディレクトリを指定ルート内に置き、その配下のファイルをルート外の同一バイト列へのシンボリックリンクにした状態で `verify` を実行する。リンク先が読めれば、追加の障害や競合は不要。",
      "failure": "指定先に重み本体が揃っていなくても、ルート外のバイト列をハッシュして照合に成功する。返却パスは指定ルート内に見えるため、別の配置に依存していることが利用者に伝わらない。リンクを指定ルート内の実ファイルに置き換え、再照合すれば復旧できる。",
      "detail": "`src/tasks/event_vlm/serving/registry/datasets.py:32` は登録ディレクトリまでの包含関係を検査する。配下の検査は `src/tasks/event_vlm/serving/registry/weights.py:43` と64行目から `model_file_digests` に委ねられ、`src/tasks/event_vlm/evaluation/model_files.py:78` と93行目では境界を確認せずにリンク先を読む。既存の Hub キャッシュを使った読み取り専用の確認で、2ファイルとも指定ルート外にある配置を `_verify_merged` が受理した。storage tier の `index` は単位内のリンクを拒否するが、`verify_weights` はその検査を通らない。"
    }
  ]
}