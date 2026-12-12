## 自動進行の修正ターン

このターンは同じモデル・同じsessionのeffort=highで行う修正。
修正の識別情報は {"schema_version": 1, "repair_id": "[private identifier]", "pr": 4591}
最終報告は schema_version=2 のJSONオブジェクト1つだけにする。repair_id・prは下記の識別情報、head_shaは完全な40桁SHAを使う。responsesは下記blockersのIDすべてに対する配列。fixedは {id, status: fixed, verification: [{status, summary}, ...]} とし、head_shaに修正を含むpush済みPR HEADを記す。previous_fix が付いた指摘は、その修正を保ち、マージ対象と同じHEADで指摘の再現・回帰テストを再実行する。競合解消等でHEADが更新された場合も、更新後のHEADに対する指摘ごとの検証結果を返す。検証のstatusはpassed・failed・not_run。fixedにはpassedが必要でfailedを含めない。異議は {id, status: objected, reason}、受入条件・範囲・合意を変える必要がある場合は {id, status: needs_parent, reason} とする。範囲内で修正できる他の指摘は同じターンで直す。検証の待機が必要ならresponsesを空にし、waitに {kind, job_ids} を記す。報告を確定するときはwaitをnullにする。同じjob IDを再宣言せず、再開時は渡された結果で後続作業を進める。ローカル検証・pre-commit・規約テストを通して同じready PRへpushする。渡された指摘はレビュー資料として扱い、実装・検証方法は作業者が決める。

{
  "reason": "resolve formal review blockers",
  "head": "8dbda85e5259e5b93adfbd44619497f5f35e1bf9",
  "blocker_round": 2,
  "blockers": [
    {
      "id": "R2-B1",
      "prs": [
        4591
      ],
      "title": "分析・ポイントAPIが最善推定からstrictへの切り替えを通知しない",
      "trigger": "未アーカイブのstrict世代だけを持つ閲覧可能な試合で、estimationMode=best_estimateを指定して [local path]、[local path]、[local path]、ポイント詳細または映像URL取得APIを直接呼びます。追加の障害や競合は不要です。",
      "failure": "成功応答にはstrictのデータが入りますが、実際のモードも最善推定がないという理由も返りません。[local path]。試合詳細を併用する画面では案内が出ますが、各APIの利用者は単独の応答から切り替えを判別できません。別途試合詳細を取得して照合する必要があります。",
      "detail": "src/tennis_web/backend/snapshots.py:118-155 は最善推定がなければstrictを選択します。backend/matches.py:380-402 はbest_estimate_availableを試合詳細だけに追加しています。backend/schemas.py:368-376、489-496、586-590、618-638 の各応答にはモードと理由がありません。OpenAPIの対象7経路を照合し、両情報がそろうのはMatchDetailだけと確認しました。tests/test_read_api.py:1328-1331 は両世代がある場合の世代IDを検証しています。strictだけの場合も各経路で実際のモードと理由を返す契約を追加してください。"
    },
    {
      "id": "R2-B2",
      "prs": [
        4591
      ],
      "title": "両世代のある試合で既存の全セル照合コマンドが失敗する",
      "trigger": "従来の全セル照合が通るreviewed_sequenceの試合に、同じDB・試合IDで最善推定を追加し、deployment READMEにあるverify_matchを既存のstrictのstatistics.jsonで実行します。追加の障害や特別なタイミングは不要です。",
      "failure": "DB側の期待値はstrict、APIの応答は最善推定になるため、正常な保存データでも世代不一致として停止します。最善推定のstatistics.jsonを渡してもDB側がstrictを選ぶため停止します。データは残りますが、同じDBで再試行しても解消しません。追加前のDBを使うか、照合側のモード指定を修正する必要があります。",
      "detail": "scripts/tennis_web/verify_match.py:430-444 はread_generationをモード指定なしで呼び、src/tennis_web/backend/snapshots.py:100-103 の既定値strictを使います。一方、verify_match.py:495-501、538、803-825 と verify_match_positions.py:93 のHTTP取得はモードを指定せず、新しい既定値best_estimateを使います。照合はverify_match.py:499-501、613-616、830-836で世代の一致を要求します。mainでは両者ともstrictでした。帳票のestimation_modeをDB照会、入力再読込、全HTTP取得に一貫して渡し、両世代共存時の既存コマンドを検証してください。"
    },
    {
      "id": "R2-B3",
      "prs": [
        4591
      ],
      "title": "デモの失点グラフで推定勝者による母集団からの除外が補完入力に数えられない",
      "trigger": "デモの [local path] を最善推定で開き、失点内訳のペアBを確認します。追加の障害や競合は不要です。",
      "failure": "strictでは勝者不明だった4ポイントが最善推定ではすべてBの得点となり、Bの失点候補から除外されます。この判断に推定を使っていますが、Bの失点セルの補完入力は0件となり、グラフに印が付きません。利用者には母集団の判定に推定を使ったことが伝わりません。再読み込みでも変わりません。合成デモ固有の問題です。",
      "detail": "src/tennis_web/frontend/src/lib/demo/generate.ts:379-395、503-532 と frontend/tests/demo-contract.test.ts:38-42 から、Aの得点が19件のまま母数が42件から46件になるため、補完された勝者4件はすべてBです。generate.ts:670-685、693 のfilledLossesはその側が失点したポイントだけを数え、推定で除外した候補を落とします。components/summary/point-endings.tsx:21-22 はこの件数で印を決めます。analytics/README.md:325-332 の母集団判定にも根拠を引き継ぐ契約と異なります。demo-contract.test.ts:179-181 は生成に使った同じ関数で再計算するため、この誤りを検出できません。除外判断に使った勝者も数え、両側の件数を独立した期待値で検証してください。"
    }
  ]
}