## 自動進行の修正ターン

このターンは同じモデル・同じsessionのeffort=highで行う修正。
修正の識別情報は {"schema_version": 1, "repair_id": "[private identifier]", "pr": 4264}
最終報告は schema_version=2 のJSONオブジェクト1つだけにする。repair_id・prは下記の識別情報、head_shaは完全な40桁SHAを使う。responsesは下記blockersのIDすべてに対する配列。fixedは {id, status: fixed, verification: [{status, summary}, ...]} とし、head_shaに修正を含むpush済みPR HEADを記す。previous_fix が付いた指摘は、その修正を保ち、マージ対象と同じHEADで指摘の再現・回帰テストを再実行する。競合解消等でHEADが更新された場合も、更新後のHEADに対する指摘ごとの検証結果を返す。検証のstatusはpassed・failed・not_run。fixedにはpassedが必要でfailedを含めない。異議は {id, status: objected, reason}、受入条件・範囲・合意を変える必要がある場合は {id, status: needs_parent, reason} とする。範囲内で修正できる他の指摘は同じターンで直す。検証の待機が必要ならresponsesを空にし、waitに {kind, job_ids} を記す。報告を確定するときはwaitをnullにする。同じjob IDを再宣言せず、再開時は渡された結果で後続作業を進める。ローカル検証・pre-commit・規約テストを通して同じready PRへpushする。渡された指摘はレビュー資料として扱い、実装・検証方法は作業者が決める。

{
  "reason": "resolve formal review blockers",
  "head": "b7de6c3281910275a7e8f5db27fa8754c66d1499",
  "blocker_round": 1,
  "blockers": [
    {
      "id": "B1",
      "prs": [
        4264
      ],
      "title": "固定 A1 golden の明治5件・Web 2件に main との入力照合がない",
      "trigger": "対象 HEAD で固定 A1 golden の明治5件・Web 3件を通常のデータセット経路から組み立てる。追加の障害やタイミング条件は不要。",
      "failure": "#3911 の受入条件「データセットサンプル経路の入力が学習・評価と一致する」を固定8件で確認できません。提出証拠では、残る7件で選択フレーム、動画の RGB・時刻・カメラ順、質問本文または展開後の token ID 列が変わっても検出できません。これらがずれても、構造と token 上限が有効なら比較は成功し、利用者に入力の差は表示されません。",
      "detail": "`inputs.py:86,187` の bisect は従来の `presentation_span` と同じ境界を求め、`sft/adapters.py:39` の `1 / clock.period` も `schema.py:340` の固定フレーム時計の検証により `original_fps` と等しくなります。`media.py:456` のデコード選択と `sft/chat.py:150` の質問生成にも、静的に確認できる正常経路の差は見つかりませんでした。`gpu-3/web-parity.json` の Web `e010` は #4228 の旧 golden と動画ペイロードの SHA-256、2,513 token の ID 列ハッシュまで一致します。#4228 の全8件は変更前の HEAD の証拠で、#4264 の合成動画テストにも残る7件の比較はありません。対象 HEAD で8件の L1・L2、または保存済み M4 の入力ハッシュと質問・実動画ペイロードまで固定して照合してください。`serving/gateway/samples.py:215` の入力ハッシュ単独では、後段の `pack_video_frames` の出力まで検査できません。",
      "related_prs": [
        4228
      ]
    },
    {
      "id": "B2",
      "prs": [
        4264
      ],
      "title": "RL Run A の登録済みサンプリング条件が greedy と表示される",
      "trigger": "Open WebUI で RL Run A の添付動画会話を開き、思考を「モデル既定」にする。詳細生成設定で temperature 0.7、top-p 0.8、top-k 20 を指定し、出力上限と seed は既定のまま送る。追加の障害やタイミング条件は不要。",
      "failure": "実際の生成はサンプリングですが、回答の見出しには「評価と同じ greedy」と出ます。詳細欄と JSONL には実際の数値が残るため後から照合できますが、画面の見出しだけで比較すると生成条件を取り違えます。通常の既定送信で出る「非評価条件」も、思考は登録時と同じで、greedy への変更が理由だと画面から判別できません。",
      "detail": "`serving/engine/profiles.json:21` の登録条件は思考あり・サンプリングです。`serving/ui_plugins/video_chat.py:226` は詳細設定を転送し、`serving/gateway/conditions.py:197` はそれを動画会話の greedy 既定より優先します。登録値と一致すると `conditions.py:186` は `rl-run-a-training-sampling` を返しますが、`open_webui_filter.py:228` は `custom-` 以外を一律に「評価と同じ greedy」とします。既定送信の JSONL と画面では思考あり・temperature 0・top-p 1・top-k 0 を確認しました。登録条件との一致と実際の生成方式を別々に表示し、差がある場合は変わった設定を示してください。"
    }
  ],
  "wait_result": {
    "kind": "queue",
    "jobs": [
      {
        "job_id": "0-8203089354680961627_2026-12-10T13-50-45-319038372Z_733509_i4222-b12-golden-and-generation.job",
        "state": "done",
        "exit_code": null,
        "log": "[local path]",
        "repro": "[local path]",
        "output_dir": null
      }
    ]
  }
}