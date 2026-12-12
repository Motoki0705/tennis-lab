## 自動進行の修正ターン

このターンは同じモデル・同じsessionのeffort=highで行う修正。
修正の識別情報は {"schema_version": 1, "repair_id": "[private identifier]", "pr": 4537}
最終報告は schema_version=2 のJSONオブジェクト1つだけにする。repair_id・prは下記の識別情報、head_shaは完全な40桁SHAを使う。responsesは下記blockersのIDすべてに対する配列。fixedは {id, status: fixed, verification: [{status, summary}, ...]} とし、head_shaに修正を含むpush済みPR HEADを記す。previous_fix が付いた指摘は、その修正を保ち、マージ対象と同じHEADで指摘の再現・回帰テストを再実行する。競合解消等でHEADが更新された場合も、更新後のHEADに対する指摘ごとの検証結果を返す。検証のstatusはpassed・failed・not_run。fixedにはpassedが必要でfailedを含めない。異議は {id, status: objected, reason}、受入条件・範囲・合意を変える必要がある場合は {id, status: needs_parent, reason} とする。範囲内で修正できる他の指摘は同じターンで直す。検証の待機が必要ならresponsesを空にし、waitに {kind, job_ids} を記す。報告を確定するときはwaitをnullにする。同じjob IDを再宣言せず、再開時は渡された結果で後続作業を進める。ローカル検証・pre-commit・規約テストを通して同じready PRへpushする。渡された指摘はレビュー資料として扱い、実装・検証方法は作業者が決める。

{
  "reason": "resolve formal review blockers",
  "head": "da7d20ae5b093baf3997e7a7beed48ad4ccbaaed",
  "blocker_round": 1,
  "blockers": [
    {
      "id": "B1",
      "prs": [
        4537
      ],
      "title": "未記録のイベント情報を明示的な空配列と同じ値で返す",
      "trigger": "Web または Meiji 3cam のサンプルを読むか、4cam の cameras_checked が記録されていない除外イベントを読むだけで発生します。追加の障害や特別なタイミングは不要です。",
      "failure": "イベント文書自体がない場合と、イベント文書があり当該 frame に採録イベントがない場合が、どちらも sample.events=() になります。確認カメラが未記録の場合も空配列になります。警告がなく、共通サンプルや通常の属性参照から記録の有無を判定できません。元ファイルには情報が残っているため、reader の修正後に再読込できます。",
      "detail": "reader.py:155,188-194,305 はイベント文書の有無にかかわらず空 tuple を既定値にしています。events.py:64-66 も cameras_checked の省略を空 tuple で補います。実データの除外293件中249件でこのキーが省略されていました。例えば match_001/clip_002 の e004 です。4cam で採録イベントのない182,432 camera-frame との区別も必要です。#4439 第3節に従い、未記録は None、明示的な空集合は空 tuple として返すテストを追加してください。"
    },
    {
      "id": "B2",
      "prs": [
        4537
      ],
      "title": "Web・Meiji 3cam で互いに矛盾する座標と範囲外の正規化座標を受理する",
      "trigger": "正しいハッシュ一覧を持つ注釈で、Web または3camの xy_image だけを別の画像内座標に変更するか、3cam の unresolved 行に normalized_xy=[2,-1] を設定して読みます。writer 経由でも作成でき、追加障害は不要です。",
      "failure": "保存座標と元座標が別の位置を表していても BallSample が返ります。位置未解決の行に範囲外の正規化座標があっても clip.rows に残ります。全ファイル検証でも警告されず、利用する座標列によって異なる位置になります。元注釈または正しい保存座標から修復する必要があります。",
      "detail": "rows.py:87-101,104-135,187-217 は xy_image と xy_native の範囲と有無を個別に検査するだけで、3cam の normalized_xy を検査しません。contracts.py:233 の型にも範囲制約がありません。実データの video_000/clip_000/cam0 の frame 0 は native=(591.01,470.04)、保存=(394.00665283203125,313.3599853515625) で、保存値を (0,0) に変えても通ります。同じ clip の frame 86 は unresolved です。元の正規化契約は generate_dataset/frame_store/sources/meiji.py:66-70、丸めの違いは migration/legacy.py:129-144 で確認できます。これらを考慮した座標間の整合検査が必要です。4cam の範囲外座標は保持してください。"
    },
    {
      "id": "B3",
      "prs": [
        4537
      ],
      "title": "Meiji のカメラ間で矛盾する fps と時刻軸を reader が検出しない",
      "trigger": "例えば match_001/clip_000/cam0 の fps だけを 30 にするか、frame 1 の PTS を 1001 から 1500 に変更し、ハッシュ一覧を更新して読みます。他カメラ、共有情報、元注釈の時刻はそのままで、追加障害は不要です。",
      "failure": "共有情報とイベントは約59.94 fps のまま、当該サンプルだけが30 fps を返せます。PTS の変更も単調増加を満たすため、同期したはずの同一 frame がカメラごとに異なる時刻になります。読込と全ファイル検証は成功し、誤りが伝わりません。元動画の時刻または正しい注釈から復元が必要です。",
      "detail": "reader.py:174-175,411-453 はカメラの fps を共有情報と照合せず、events.fps と info.fps のみ照合します。rows.py:187-242,256-285 は4camの元注釈時刻と実 PTS、カメラ間の相対 PTS を照合しません。変換時には migration/match.py:313-316,369-373 で検査しています。実データの当該 clip は time_base=1/60000、冒頭 PTS は 0,1001,2002 でした。恒常的な読込・検証でも共有時間軸の矛盾を拒否してください。"
    },
    {
      "id": "B4",
      "prs": [
        4537
      ],
      "title": "Meiji 4cam の申告 visibility に TrackNet 専用の数値を受け入れる",
      "trigger": "4cam の正常な点で reported_visibility だけを整数 3 にして、正しいハッシュ一覧で読みます。追加の障害や順序条件は不要です。",
      "failure": "4cam の申告値として定義されていない数値が、そのまま BallObservation に入ります。writer と reader の双方が受理し、利用者へ形式違反が伝わりません。原本との再照合が必要になります。",
      "detail": "contracts.py:38-54,171-179 の ReportedVisibility は全出自の値を合わせています。rows.py:218-242 の4cam分岐では、この値域を出自に合わせて絞っていません。元契約の src/tennis_scene/ball_positions.py:37,47-58 は bool と所定の文字列、未記録の None を許します。実データ全184,912行にも数値の申告はありませんでした。4cam 固有の拒否テストを追加してください。"
    },
    {
      "id": "B5",
      "prs": [
        4537
      ],
      "title": "補間の根拠にならない frame や重複した support を受理する",
      "trigger": "3cam の補間行に自身だけを指す support_frames を設定する、4cam に [0,0] を設定する、または Web の補間点で同じ track の観測点がない frame を端点に指定します。各注釈のハッシュが正しければ、追加障害は不要です。",
      "failure": "根拠のない補間や重複した根拠が正常な点として返ります。Web では境界をまたぐ補間も通ります。検証コマンドは成功し、元の観測点から再現できない座標が残ります。元注釈から support を復旧する必要があります。",
      "detail": "rows.py:97-101,126-135 は Web の端点番号だけを確認し、同一 track の観測と境界を確認しません。3cam分岐の187-217行には補間端点の件数・位置の検査がなく、4camの237-240行は上限しか確認しません。実データの3cam補間1,163件はすべて前後2点で、例えば video_000/clip_000/cam0 の frame 21 は [20,25] です。元の契約は src/tasks/annotation/migration/legacy_format/geometry.py:19-50、src/tasks/ball_detection/annotation/video/contracts.py:47-55,104-109、src/tennis_scene/ball_positions.py:65-66 で確認できます。4cam の未記録の support は引き続き None としてください。"
    },
    {
      "id": "B6",
      "prs": [
        4537
      ],
      "title": "TrackNet の元 CSV 未回収時に、点の有無とイベントの矛盾を検査しない",
      "trigger": "設計で許されている original_annotation_available=false の clip で、元 CSV 由来の列をすべて空欄にし、kind と保存座標が空欄の行に event=hit を指定します。ハッシュ一覧が正しければ追加障害は不要です。",
      "failure": "同じサンプルが balls=()、absence_reason=not_visible、event=hit を返します。逆に位置ありで event=unlabeled も通ります。旧形式では成立しない組合せが警告なく返されます。現物95件はすべて回収済みですが、未回収を扱う公開形式で再現する問題です。",
      "detail": "rows.py:150-156 が元欄の欠損を確認して早期 return するため、点種とイベントの整合検査を通りません。reader.py:241-245 は点種なしから不在を確定します。旧生成元の generate_dataset/frame_store/sources/tracknet.py:53-66 は不可視で hit・bounce を拒否し、位置ありでは status を必須にしています。既知の点とイベントだけで判定できる制約を早期 return より前に置いてください。"
    },
    {
      "id": "B7",
      "prs": [
        4537
      ],
      "title": "1つの画像範囲に複数の JPEG が入っても先頭画像だけを返す",
      "trigger": "3枚の連結 JPEG に対して2行の注釈を用意し、先頭2枚を1つの範囲、末尾1枚を次の範囲として link_clip に渡します。長さ・offset・ハッシュ一覧はすべて整合します。追加の障害は不要です。",
      "failure": "画像1枚が黙って読み飛ばされ、次の frame に別の画像が対応します。読込、全ハッシュ検証、画像復号のいずれもこの欠落を報告しません。シャード自体は残るため、正しい画像境界と注釈の対応を再構築すれば復旧できます。",
      "detail": "reader.py:67-101 は連続範囲、先頭・末尾マーカー、復号後の寸法を検査します。402-408行の verify も各範囲の JPEG 数を検査しません。実際に match_001/clip_000/cam0 の先頭2枚（158,615 B と159,586 B）をメモリ上で連結し、OpenCV 5.0.0 で復号すると、1280×720の先頭画像と画素が完全一致し、2枚目は無視されました。writer.py:110-132 の既存シャード取込みと画像アクセス時に、1範囲が正確に1枚であることを検証してください。"
    },
    {
      "id": "B8",
      "prs": [
        4537
      ],
      "title": "writer が書込み時と異なる clip メタデータで公開できる",
      "trigger": "3 frame の WebClip を encode_clip で書き、同じ clip ID・ファイル参照を持つ frame_count=2 の WebClip を publish に渡します。通常の公開 API だけで発生し、追加障害や競合は不要です。",
      "failure": "公開処理が成功して digest を返した後、read_clip が画像 index の frame 数不一致で停止します。既存出力の上書きは禁止されているため、公開先を退避し、正しいメタデータで作り直す必要があります。書込み時と異なる出自ハッシュなど、後から検出できないメタデータの差し替えも可能です。",
      "detail": "writer.py:84-108,134-172 は書込み時に渡された clip で検査しますが、その clip の記録を保持しません。175-190行は別途渡された records をそのまま clips.jsonl に書き、遅延読込の BallDataset を構築するだけで rename します。reader.py:197-209 の行数検査は公開後まで実行されません。書込み済みメタデータと公開対象を照合し、不一致時には出力を公開しないテストが必要です。"
    },
    {
      "id": "B9",
      "prs": [
        4537
      ],
      "title": "照合レポートの出力先によって検証済み dataset が開けなくなる",
      "trigger": "正常な dataset に migration compare を実行し、--report に対象 dataset 内の未作成ファイル、例えば <container>[local path] を指定します。追加の障害や競合は不要です。",
      "failure": "compare は差分0で正常終了しますが、直後の BallDataset は一覧にないファイルを検出して停止します。照合処理自身が検証した dataset を利用不能にします。レポートを dataset 外へ移せば既存データを失わず復旧できます。",
      "detail": "migration/__main__.py:195-208,260-287 はレポートの親ディレクトリを出力 root に設定し、対象 dataset との重なりを拒否しません。検証完了後に136-139行で新規ファイルを作ります。integrity.py:104-109 は余分なファイルを必ず拒否します。解決済みのレポート先が入力 dataset 配下なら照合開始前に拒否してください。"
    }
  ],
  "wait_result": {
    "kind": "local",
    "jobs": [
      {
        "job_id": "20261212T174903Z_d36288c56cb5_i4445-review-prepush",
        "name": "i4445-review-prepush",
        "state": "done",
        "exit_code": 0,
        "duration_seconds": 471.549,
        "log": "[local path]",
        "log_excerpt": "tests/e2e/development/test_configuration_audit.py ......                 [ 59%]\ntests/unit/utils/configuration/test_audit.py ......                      [ 61%]\ntests/unit/utils/configuration/test_contracts.py ....................... [ 69%]\n.....................                                                    [ 76%]\ntests/e2e/tennis_scene/test_preflight_cli.py .                           [ 77%]\ntests/e2e/development/test_license_documents.py ........................ [ 85%]\n.......                                                                  [ 88%]\ntests/e2e/development/test_readme_layout.py ............................ [ 98%]\n.....                                                                    [100%]\n\n======================= 281 passed in 275.99s (0:04:35) ========================\nPre-push pytest exited 0 in 282.95s"
      },
      {
        "job_id": "20261212T174903Z_1b112c23c847_i4445-review-dataset-verify",
        "name": "i4445-review-dataset-verify",
        "state": "done",
        "exit_code": 0,
        "duration_seconds": 4129.455,
        "log": "[local path]",
        "log_excerpt": "user\t0m11.943s\nsys\t0m4.421s\n{\"dataset\": \"meiji\", \"digest\": \"d05b23362a95ee9e5f8fc18bd8a9822200820d1d5a9edd3a1c817b5fb55b3332\", \"files\": 1538, \"camera_clips\": 447}\n\nreal\t6m7.892s\nuser\t1m13.427s\nsys\t0m26.018s\n{\"dataset\": \"web\", \"digest\": \"ae40f4872de420b7e6c958183c5e5912b9beb5eb6b6232dead1bd5c388fd6a0a\", \"files\": 4604, \"camera_clips\": 1534}\n\nreal\t30m22.822s\nuser\t4m8.485s\nsys\t1m32.742s"
      }
    ]
  }
}