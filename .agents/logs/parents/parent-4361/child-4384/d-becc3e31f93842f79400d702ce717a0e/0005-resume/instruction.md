## 自動進行の修正ターン

このターンは同じモデル・同じsessionのeffort=highで行う修正。
修正の識別情報は {"schema_version": 1, "repair_id": "[private identifier]", "pr": 4397}
最終報告は schema_version=2 のJSONオブジェクト1つだけにする。repair_id・prは下記の識別情報、head_shaは完全な40桁SHAを使う。responsesは下記blockersのIDすべてに対する配列。fixedは {id, status: fixed, verification: [{status, summary}, ...]} とし、head_shaに修正を含むpush済みPR HEADを記す。previous_fix が付いた指摘は、その修正を保ち、マージ対象と同じHEADで指摘の再現・回帰テストを再実行する。競合解消等でHEADが更新された場合も、更新後のHEADに対する指摘ごとの検証結果を返す。検証のstatusはpassed・failed・not_run。fixedにはpassedが必要でfailedを含めない。異議は {id, status: objected, reason}、受入条件・範囲・合意を変える必要がある場合は {id, status: needs_parent, reason} とする。範囲内で修正できる他の指摘は同じターンで直す。検証の待機が必要ならresponsesを空にし、waitに {kind, job_ids} を記す。報告を確定するときはwaitをnullにする。同じjob IDを再宣言せず、再開時は渡された結果で後続作業を進める。ローカル検証・pre-commit・規約テストを通して同じready PRへpushする。渡された指摘はレビュー資料として扱い、実装・検証方法は作業者が決める。

{
  "reason": "resolve formal review blockers",
  "head": "ba577885d0ffbafe7b0fecf9a767945c32065828",
  "blocker_round": 1,
  "blockers": [
    {
      "id": "B1",
      "prs": [
        4397
      ],
      "title": "WASBの引用から Focal Loss を採録すると同じ論文が2枚に分かれる",
      "trigger": "PR #4397 のマージ後、既存の引用探索 `search-wasb-comparison-depth1` で、WASBの `ref-49` が指す `cite-3e5677b33a72d0c4` を、採録先と要約を指定して `kg_reading.py add-paper --from-search` で採録する。追加の障害や特定のタイミングは不要です。",
      "failure": "CLIは `paper-2017-focal-loss-for-dense-object-detection` を新規作成します。#3914 から移行した採録理由は `paper-2017-focal-loss` に残り、後から追加した採録や読書記録は別カードに分かれ得ます。両カードが検証を通るため、重複は利用者に通知されません。再試行でも統合されず、作成後は両カードの記録と参照を1枚に集約する必要があります。",
      "detail": "`knowledge/reading_library/papers/paper-2017-focal-loss.md` 13–15行は刊行版を一次資料にしながら、外部IDにarXivだけを持ちます。既存の引用文書 `cite-3e5677b33a72d0c4.md` 4–16行は同じ題名・著者で刊行DOIとOpenAlex IDを持ち、`cite-6303a6185aebf062.md` 13–15行はarXiv IDを持ちます。実データをメモリに読み込み、`kg_reading.py` 184–254行の採録処理が2枚目を生成し、保存直前に使う両検証器がエラー0件を返すことを確認しました。移行カードにDOIだけを足すと `kg_citations.py` 451–465行が引用文書の二重結合を拒否します。メモリ上で引用文書のIDと参照を統合し、移行カードにDOIを追加した場合は、引用探索とDOIの両方から元のカードを解決し、検証も通りました。既存の引用採録テストを再利用する場合は、両入口で同じカードIDに採録が追記されることを確認できます。"
    }
  ]
}