## 自動進行の修正ターン

このターンは同じモデル・同じsessionのeffort=highで行う修正。
修正の識別情報は {"schema_version": 1, "repair_id": "[private identifier]", "pr": 4787}
最終報告は schema_version=2 のJSONオブジェクト1つだけにする。repair_id・prは下記の識別情報、head_shaは完全な40桁SHAを使う。responsesは下記blockersのIDすべてに対する配列。fixedは {id, status: fixed, verification: [{status, summary}, ...]} とし、head_shaに修正を含むpush済みPR HEADを記す。previous_fix が付いた指摘は、その修正を保ち、マージ対象と同じHEADで指摘の再現・回帰テストを再実行する。競合解消等でHEADが更新された場合も、更新後のHEADに対する指摘ごとの検証結果を返す。検証のstatusはpassed・failed・not_run。fixedにはpassedが必要でfailedを含めない。異議は {id, status: objected, reason}、受入条件・範囲・合意を変える必要がある場合は {id, status: needs_parent, reason} とする。範囲内で修正できる他の指摘は同じターンで直す。検証の待機が必要ならresponsesを空にし、waitに {kind, job_ids} を記す。報告を確定するときはwaitをnullにする。同じjob IDを再宣言せず、再開時は渡された結果で後続作業を進める。ローカル検証・pre-commit・規約テストを通して同じready PRへpushする。渡された指摘はレビュー資料として扱い、実装・検証方法は作業者が決める。

{
  "reason": "resolve formal review blockers",
  "head": "3dced4bc4040eda6690c1f7d0990b7aa5cf6669b",
  "blocker_round": 1,
  "blockers": [
    {
      "id": "B1",
      "prs": [
        4787
      ],
      "title": "P4が人の指定した決め手の後に別の打点があるポイントを補完する",
      "trigger": "終端未確定のポイントで、人のラベルが最後のバウンドを終端とし、それより前の打点を決め手に指定している。その打点と終端の間に別の採用済み打点がある状態でbestを生成する。追加障害や特殊なタイミングは不要です。",
      "failure": "人の決め手と注釈の打球順が矛盾していても、P4が終端位置を分母に入れます。推定規則は記録されますが、決め手の矛盾は位置セルに伝わりません。人の確認結果を守る条件に違反します。",
      "detail": "positioning.py 103–129行の_last_annotationは、決め手のIDがeligibleのどこかに存在すれば通し、未指定の場合も通します。既存のstatistics_outcomes.py 495–517行は後続打点をterminal_gt_contact_followed_by_contactとして保留します。point_outcome/ground_truth.py 378–408行とpoint_outcome_review/point_outcome.html 143–150行はこの入力を受け付けます。test_positioning.py 399–437行には決め手の一致・不一致を検査する例がありません。終端に対応する決め手まで照合してください。"
    },
    {
      "id": "B2",
      "prs": [
        4787
      ],
      "title": "P4がレビュー済みラベルの勝者・終端の矛盾を見落とす",
      "trigger": "得点台帳との対応は成立し、終端イベントIDは最後の注釈と一致する一方、人のラベルのwinner_consistencyがconflict、または勝者のコート端が台帳と矛盾しているポイントで、系列の終端が未確定のままbestを生成する。追加障害は不要です。",
      "failure": "終了原因が矛盾で保留されているポイントでもP4が位置を補い、勝敗別の位置統計に算入します。位置の推定根拠にはその矛盾が記録されません。",
      "detail": "sequence_outcomes.py 131–157行ではoutcome_gt_terminal_winner_conflictやoutcome_gt_winner_end_conflictをterminal_hold_reasonに保存し、scoreは維持します。statistics_inputs.py 1013–1018行もこの保留を反映します。一方、positioning.py 120–128行はhuman_review_conflictだけを検査し、434–442行の勝者判定は成立します。既存のtest_sequence_outcomes.py 84–143行にも得点が残る矛盾例があります。人のラベルに関する矛盾をP4の拒否条件に含め、位置セルの回帰テストで確認してください。"
    },
    {
      "id": "B3",
      "prs": [
        4787
      ],
      "title": "プレー外と判定されたイベントを位置の補完に再利用する",
      "trigger": "全カメラでno_active_ballの区間に採用済み注釈があり、その打点の位置にP1〜P3の保留がある、またはそのイベントがP4の終端候補になる状態でreviewed_sequenceのbestを生成する。追加障害は不要です。",
      "failure": "他のbest統計がプレー外として除いたイベントから位置だけが補完されます。例えば終端未確定で最後のバウンドが非活動区間内なら、そのフレームの4人の位置がP4で算入され得ます。位置セルにはプレー外判定との不整合が示されません。",
      "detail": "statistics_inputs.py 906–927、958–976、1250–1252行では非活動区間のイベントを除外し、inactive_contactsに記録します。db/positioning.py 51–54、86–92行は元のball_eventsを渡し、positioning.py 108–117行の選択には非活動区間の判定がありません。statistics.py 2231–2235、2463–2469行もinactive_contactsを渡さず全位置行を補完します。README.md 295–300行のプレー外規則に合わせ、除外の根拠も記録してください。"
    },
    {
      "id": "B4",
      "prs": [
        4787
      ],
      "title": "P4で終端を補えた後も所属不明の個人セルに古い保留理由が残る",
      "trigger": "勝者が確定したポイントでP4の終端候補と選手IDは得られるが、終端のペア割当が欠け、P3も前後の不一致などで適用できない状態でbestを生成する。追加障害は不要です。",
      "failure": "終端を補ったEstimatedInputと、終端が未確定というpoint_end_unresolvedが同じ個人セルに残ります。実際に必要なペア割当の確認が理由別集計から分からなくなります。集計は警告なく完了します。",
      "detail": "positioning.py 388–396、498–521行で推定した終端の所属情報を別に保存し、観測行のoutcome_missing_reasonにはpoint_end_unresolvedを残します。statistics_inputs.py 528–533行は推定後のsideとoutcomeを更新しますが、outcome_missing_reasonを更新しません。statistics.py 2225–2226行がその古い理由を採用します。推定終端の所属保留理由を保存・反映し、P4成立かつP3不成立の例を追加してください。"
    },
    {
      "id": "B5",
      "prs": [
        4787
      ],
      "title": "P4で候補から外れた未参加選手のセルに推定根拠が残らない",
      "trigger": "試合内の別クリップでも解決済みの選手IDがあり、ある終端の4枠にはその選手が含まれない場合に、P4で4人全員のIDを解決する。試合全体の解決済みIDが5つ以上ある入力で発生し、追加障害は不要です。",
      "failure": "strictでは当該選手の勝敗別セルにposition_player_unresolvedが残ります。bestでは候補そのものが消えますが、その除外に使ったP4がestimated_inputsに残りません。他の推定がなければestimated_input_countは0となり、保留が消えた理由を追跡できません。",
      "detail": "statistics_attribution.py 118–122行とstatistics_inputs.py 1245行は試合全体の解決済みIDを対象にします。statistics.py 2218–2224行は4枠のIDが判明すると不在選手の候補を除外しますが、2241–2244、2271行のmembership_estimatesはその瞬間に登場した選手だけに渡ります。README.md 429–436行が要求する母集団の判断根拠が欠落します。P4による不参加の確定にも根拠を引き継ぎ、4枠に含まれない選手を使って検証してください。"
    }
  ]
}