## 自動進行の修正ターン

このターンは同じモデル・同じsessionのeffort=highで行う修正。
修正の識別情報は {"schema_version": 1, "repair_id": "[private identifier]", "pr": 3815}
最終報告は schema_version=2 のJSONオブジェクト1つだけにする。repair_id・prは下記の識別情報、head_shaは完全な40桁SHAを使う。responsesは下記blockersのIDすべてに対する配列。fixedは {id, status: fixed, verification: [{status, summary}, ...]} とし、head_shaに修正を含むpush済みPR HEADを記す。previous_fix が付いた指摘は、その修正を保ち、マージ対象と同じHEADで指摘の再現・回帰テストを再実行する。競合解消等でHEADが更新された場合も、更新後のHEADに対する指摘ごとの検証結果を返す。検証のstatusはpassed・failed・not_run。fixedにはpassedが必要でfailedを含めない。異議は {id, status: objected, reason}、受入条件・範囲・合意を変える必要がある場合は {id, status: needs_parent, reason} とする。範囲内で修正できる他の指摘は同じターンで直す。検証の待機が必要ならresponsesを空にし、waitに {kind, job_ids} を記す。報告を確定するときはwaitをnullにする。同じjob IDを再宣言せず、再開時は渡された結果で後続作業を進める。ローカル検証・pre-commit・規約テストを通して同じready PRへpushする。渡された指摘はレビュー資料として扱い、実装・検証方法は作業者が決める。

{
  "reason": "resolve formal review blockers",
  "head": "506a50bb04e4cde05be2ba161a226777a42b3f2c",
  "blocker_round": 1,
  "blockers": [
    {
      "id": "B1",
      "prs": [
        3815
      ],
      "title": "返球を排除できない終端で勝者を確定する",
      "detail": "合法着弾の直後からクリップ末尾までに返球候補があっても、`point_outcome/evidence.py:151` は着弾窓の近くから始まる除外接触窓を一律に判定から外します。注釈に採用しなかった接触が最終着弾とクリップ末尾の間にある場合、`sequence/observations.py:194` と `:220` は接触そのものを落として窓を直前の着弾から作るため、この除外に当たります。注釈カバレッジが真なら、軌道の連続性も調べず `rules.py:859` が「返球なし」と打球側の勝者を確定します。カバレッジが偽でも、選手が届く高さで終端の1フレーム前に水平方向の速度が +4 から −3 m/s へ反転する30 fpsの例では、`flight_bounds.py:96` が反転フレームを検査できず、直前の検査点の残差も手計算で約0.117 mとなり、許容値0.24 mを通ります。既存の末尾テストは区間中央の大きな折れと3D欠測を検査しており、この2経路を通しません。"
    },
    {
      "id": "B2",
      "prs": [
        3815
      ],
      "title": "後続サーブだけで先行試行の得点を取り消せる",
      "detail": "最初のサーブがインと確認され、相手コートで2回バウンドした後に同じ側のサーブが記録された入力では、先行試行に得点終端があります。`point_outcome/whole_clip.py:120` は先行サーブがインでも、支持された返球がある場合だけ再サーブを拒否します。この入力には返球がないため `same_side_replay` が通り、`:410` でインが保留に置き換わり、`:461` は先行区間を捨てて最後のサーブから勝者を決めます。合法着弾後に相手側の返球ラベルがあっても、返球までの短い欠測で `rules.py:288` のリンク検査が失敗すると同じ経路を取ります。後続ラリーで逆側が勝てば勝者が反転します。再サーブのテスト `test_rules.py:149` は後続サーブのコート側を変えていますが、先行試行がすでに得点した場合や、返球ラベルを欠測で裏付けられない場合を検査していません。"
    },
    {
      "id": "B3",
      "prs": [
        3815
      ],
      "title": "注釈から除外された再サーブ候補を見ずにフォールト仮説を消す",
      "detail": "1本目の着弾がライン際で、返球とその後のネットミスが観測され、さらに後ろに注釈から除外された同側のサーブ候補がある場合を考えます。注釈カバレッジが真でも、除外イベントは入力に存在し得ます。`point_outcome/sequence/observations.py:194` はその接触を通常の列から外し、`evidence.py:114` の `observed_until_last_possible_serve` はフレームのカバレッジと末尾の3Dだけで再サーブを排除します。`whole_clip.py:523` がフォールト仮説を消すため、実際は先行球がフォールトで後続サーブから反対側が得点した可能性が残っていても、先行球のネットミスで勝者が確定します。#3798 の勝者が分かれるライン際の受入条件に反します。`test_rules.py:348` は末尾のカバレッジを1フレームずらすケースで、カバレッジ内の除外接触を検査していません。"
    },
    {
      "id": "B4",
      "prs": [
        3815
      ],
      "title": "同点の予測が保存順で決まり、終了原因の観測候補が台帳に届かない",
      "detail": "`point_outcome/whole_clip.py:491` と `:517` では、終端を伴う返球があり、符号付き余白が −0.075 mなら、インとフォールトの重みはともに0.5です。観測候補を作れない場合も `rules.py:102` の順位差は0です。ほかの系列証拠も同点なら、注釈系列は `sequence/selection.py:29` と `sequence/lattice.py:148` で保存ID順に勝者を選び、Autoも `auto_score.py:231` の安定ソートと `score_candidates.py:107` で先に保存された経路を選びます。さらに Auto の保留終了原因は、仮説に `net_error` や `double_fault` があっても `facts/outcomes.py:194` と `:220` が候補・予測の入力から外すため、台帳では観測候補を使えません。#3799 の統計読み出しも台帳上の予測を受け取る契約です (`facts/readings.py:89`、c9400fcc6)。差分の `test_lattice.py:68` は異なる重みを手で作った経路を検査しており、同点時の並べ替えや台帳への投影を検査していません。",
      "related_prs": [
        3799
      ]
    },
    {
      "id": "B5",
      "prs": [
        3815
      ],
      "title": "当てはめ後の保留を従来のサーブ判定で上書きする",
      "detail": "#3811 のローカル先端 d159d67e3 では、`point_outcome/rules.py:337` が打点窓の生サンプルから判定する `timing_geometry` を使う一方、#3815 の `whole_clip.py:341` は変更後の `extract_geometry` を使います。例えば生サンプルがすべてセンターラインの同じ側でボール半径より外にあり、当てはめの誤差区間が打点の左右境界をまたぐと、前者はサービスボックスを選び、後者は `service_box_side_unknown` を返します。ほかは合法着弾と返球なしの終端を満たす場合、`whole_clip.py:473` がこの保留を前者の `in` で上書きし、勝者も確定します。実際の打点が反対側なら同じ着弾はフォールトになり得ます。打点側のずれは #3811 の `point_outcome/geometry.py:88` と `analytics/geometry.py:975`、`:827` を比較して静的に確認しました。",
      "related_prs": [
        3811
      ]
    },
    {
      "id": "B6",
      "prs": [
        3815
      ],
      "title": "注釈ありの新規サーブ確定9件に独立した照合がない",
      "detail": "#3798 は新しく確定したサーブ結果を train・val で独立参照と全件照合するよう求めています。#3816 の `knowledge/runs/run-i3798-meiji-v6-whole-clip-outcomes/acceptance.json` では注釈ありの新規サーブ結果が train 5件、val 4件とも `same_source_agrees` で、系列側も全件 `reference_same_source_agrees` です。`assessment.py:122` と `verify_series.py:65` が示すとおり、参照も推論も同じ着弾・返球注釈に依存します。実際はライン外でも返球が続いた試行を両方がインと扱えば、この比較は一致のままです。val の `clip_002` の新規終了原因にも採用できる独立参照がありません。独立照合、または該当する確定を保留に戻した証拠が提出記録に必要です。",
      "related_prs": [
        3816
      ]
    }
  ]
}