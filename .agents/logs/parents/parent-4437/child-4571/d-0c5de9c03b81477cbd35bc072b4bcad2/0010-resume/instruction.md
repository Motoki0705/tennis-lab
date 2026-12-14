## 自動進行の修正ターン

このターンは同じモデル・同じsessionのeffort=highで行う修正。
修正の識別情報は {"schema_version": 1, "repair_id": "[private identifier]", "pr": 4643}
最終報告は schema_version=2 のJSONオブジェクト1つだけにする。repair_id・prは下記の識別情報、head_shaは完全な40桁SHAを使う。responsesは下記blockersのIDすべてに対する配列。fixedは {id, status: fixed, verification: [{status, summary}, ...]} とし、head_shaに修正を含むpush済みPR HEADを記す。previous_fix が付いた指摘は、その修正を保ち、マージ対象と同じHEADで指摘の再現・回帰テストを再実行する。競合解消等でHEADが更新された場合も、更新後のHEADに対する指摘ごとの検証結果を返す。検証のstatusはpassed・failed・not_run。fixedにはpassedが必要でfailedを含めない。異議は {id, status: objected, reason}、受入条件・範囲・合意を変える必要がある場合は {id, status: needs_parent, reason} とする。範囲内で修正できる他の指摘は同じターンで直す。検証の待機が必要ならresponsesを空にし、waitに {kind, job_ids} を記す。報告を確定するときはwaitをnullにする。同じjob IDを再宣言せず、再開時は渡された結果で後続作業を進める。ローカル検証・pre-commit・規約テストを通して同じready PRへpushする。渡された指摘はレビュー資料として扱い、実装・検証方法は作業者が決める。

{
  "reason": "resolve formal review blockers",
  "head": "9c74bd5dfcde4089bc7efc28a0ec7d8cf1bca7d3",
  "blocker_round": 1,
  "blockers": [
    {
      "id": "B1",
      "prs": [
        4643
      ],
      "title": "Webへの追記で既存poseの閲覧と累積公開ができなくなる",
      "trigger": "承認済みposeがあるWeb datasetへ、mainのBallPublisherで別のclipを追加する。その後、既存poseをレビューで開くか、以前のPoseSnapshotをbaseに追加公開する。対象clipの変更、障害、競合は不要。",
      "failure": "Web全体のdigestが変わり、対象clipの画像・PTS・注釈が不変でもperson_trackingは起動時に停止し、ball reviewではposeが利用不可になる。共通注釈の既存pose・bbox receiptの再検証も旧hashes.jsonの不一致で停止する。各成果物は残るが、同じ要求の再試行では復旧しない。低位campaignの再利用で新しいmanifestを作る経路はあるものの、既存の共通publication receiptは復旧できない。",
      "detail": "ball_detection/generate_dataset/frame_store/publishing/publisher.py:51–65,250–285とdata/datasets/writer.py:292–307は同じWebルートのhashes.jsonを更新する。player_detection/annotation/pose/corrected.py:124–128,147は旧ファイルのArtifactRef全体を検証し、publisher.py:64–86,118–125はbaseにもそれを要求する。person_tracking/review/sources.py:185とball側players/catalog.py:31もpose/images.py:19–26の全体digest検証に依存する。tests/support/tasks/player_detection/pose_publication.py:241–247とplayers/test_catalog.py:24–30は更新前後を別ディレクトリに置くため、この失敗を検出できない。対象clipの一致を再検証して参照を維持できる設計にし、同一ルートへの追記を試験する必要がある。"
    },
    {
      "id": "B2",
      "prs": [
        4643
      ],
      "title": "修正済みの人物枠を指定しても旧poseが承認済みとして再利用される",
      "trigger": "同じWeb clipの人物枠を修正し、新しいBboxInputをcorrected_inputsに指定する。旧結果を含むreuse_datasetも指定し、球注釈・画像・時刻は維持したままcampaignを初期化して再利用する。追加障害や特殊なタイミングは不要。",
      "failure": "計画がreuseを選び、新しい人物枠を使わず、旧raw・ID判定・poseを承認済みとして公開する。利用者への不一致通知はなく、修正した枠や追加した人物が結果に反映されない。元データは残り、再利用を外して新しいcampaignを作り直せる。",
      "detail": "player_detection/annotation/pose/expansion.py:39–59,86–103は球注釈のannotation_sha256と旧成果物の内部整合性で再利用を決める。generation.py:101–114,165–188が扱うcorrected_inputとの比較はない。orchestrator.py:116–121,222–228はreuse項目を生成から除外する。base/annotation/README.md:226–228の最終bbox・観測rowの一致契約に反する。test_expansion.py:168–187の変更検査に人物枠のrevision差異を追加し、明示した入力と異なる旧結果の再利用を拒否する必要がある。"
    },
    {
      "id": "B3",
      "prs": [
        4643
      ],
      "title": "レビュー時と異なる画像を承認の根拠として保存できる",
      "trigger": "低位campaignでIDレビューを承認した後、初回のpose公開までにevidence/frames-*.jpgの1枚が同名の別画像に置き換わる。ファイルの差し替えは必要だが、公開処理との競合や異常終了は不要。",
      "failure": "公開時の画像から新しく計算したハッシュが正しいものとして保存され、実際に確認された画像と異なる証拠が承認済みになる。警告はなく、公開後の共通readerによる検査も通る。元のlaunch記録には照合用ハッシュが残るが、元画像の復元と公開先の作り直しが必要になる。",
      "detail": "pose/runner.py:73–81はレビュー投入時の画像SHA-256を保存するが、reviews.py:234–250の承認receiptは画像名だけを保持する。dataset.py:48–61,95–115は公開時のコピー元から期待ハッシュを作り、reader.py:104–118はその値と保存先を比較する。レビュー投入時のハッシュとの照合がない。承認に対応する画像ハッシュを固定し、公開前の差し替えを拒否するテストが必要。"
    },
    {
      "id": "B4",
      "prs": [
        4643
      ],
      "title": "未レビューのMeiji 4camを全frameレビュー済み・球ありとして記録する",
      "trigger": "登録済みMeiji datasetをsourceにしてposeのinitを実行する。4camの未レビュー注釈が含まれる通常の入力で発生し、追加障害は不要。presence_thresholdを1.0にすると選択結果にも差が出る。",
      "failure": "未レビューの4camについて、全184,912 camera-frameがレビュー済みとして集計され、画面外申告487件も含めて存在率が1になる。閾値1.0では未レビューを保持する分岐を通らず、対象外として保存される。誤集計の通知はない。元の注釈は残るが、誤った計画とmanifestは作り直す必要がある。",
      "detail": "pose/selection.py:19–47,119–128はannotatedをレビュー済みとみなし、kindがout_of_frame以外の点をすべて数える。ball_detection/data/datasets/reader.py:254–255,308–315ではMeijiはannotated=True、reviewed=Noneであり、rows.py:393–399の4camの点種にはout_of_frameが存在しない。画面外申告は別のreported_visibilityに保持される。依存PR #4537の全件照合でもこの入力構成を確認できる。test_campaign.py:171–190のWebだけのfixtureでは検出できない。処理済みと確認済みを区別し、未確認の出自に適用する選択方針を明示する必要がある。"
    },
    {
      "id": "B5",
      "prs": [
        4643
      ],
      "title": "新inventoryの生成で公開済みWeb eventsの固定入力を上書きできる",
      "trigger": "Web datasetへの切替時にinventoryコマンドの--outputへ既存の公開済みcampaignのinventory.jsonを指定する。出力先がsource-rootとWebルートの外にあれば、追加障害や競合なしで発生する。",
      "failure": "既存ファイルを警告なしでv2に置き換えて成功する。公開済み258 clipのラベル自体は残るが、固定版のSFT短窓生成と公開検証はinventoryのSHA-256不一致で停止する。旧ファイルの正確なコピーがあれば復元できるが、新CLIの再実行では旧バイト列を再生成できない。",
      "detail": "event_vlm/web_events/__main__.py:197–220には既存出力の保護がなく、utils/io.py:179–200はos.replaceで置換する。inventory.py:282–310で形式が変わり、提出記録でも旧SHA-256は35c710a4、新規は8379f18bと異なる。event_vlm/sft/web_windows.py:63–69とsft/release.py:147–151は公開時のinventoryをハッシュ固定している。README.md:23–26の保持要件に沿って、内容の違う既存出力を拒否し、旧ファイルが保存されることを試験する必要がある。"
    }
  ]
}