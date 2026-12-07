## 自動進行の修正ターン

このターンは同じモデル・同じsessionのeffort=highで行う修正。
修正の識別情報は {"schema_version": 1, "repair_id": "[private identifier]", "pr": 3803}
最終報告は schema_version=2 のJSONオブジェクト1つだけにする。repair_id・prは下記の識別情報、head_shaは完全な40桁SHAを使う。responsesは下記blockersのIDすべてに対する配列。fixedは {id, status: fixed, verification: [{status, summary}, ...]} とし、head_shaに修正を含むpush済みPR HEADを記す。previous_fix が付いた指摘は、その修正を保ち、マージ対象と同じHEADで指摘の再現・回帰テストを再実行する。競合解消等でHEADが更新された場合も、更新後のHEADに対する指摘ごとの検証結果を返す。検証のstatusはpassed・failed・not_run。fixedにはpassedが必要でfailedを含めない。異議は {id, status: objected, reason}、受入条件・範囲・合意を変える必要がある場合は {id, status: needs_parent, reason} とする。範囲内で修正できる他の指摘は同じターンで直す。検証の待機が必要ならresponsesを空にし、waitに {kind, job_ids} を記す。報告を確定するときはwaitをnullにする。同じjob IDを再宣言せず、再開時は渡された結果で後続作業を進める。ローカル検証・pre-commit・規約テストを通して同じready PRへpushする。渡された指摘はレビュー資料として扱い、実装・検証方法は作業者が決める。

{
  "reason": "resolve formal review blockers",
  "head": "09f414a71af64746d5a4b7cc194352710d53a5a3",
  "blocker_round": 1,
  "blockers": [
    {
      "id": "B1",
      "prs": [
        3803
      ],
      "title": "強制停止後に保存前後の注釈JSONが混在し得る",
      "detail": "最初のサーブ側を変更すると、試合台帳と自動サーブ側を含むスコア台帳が同じ操作で更新されます。`src/tennis_scene/human_annotation/storage.py:266` は `.pending.json` を置いてから2つのディレクトリにまたがるJSONを順に置換します。`src/utils/io.py:170` が同期するのは一時ファイルの内容までで、変更したディレクトリのエントリは同期しません。OS停止や電源断で `.pending.json` の作成または削除と各置換が別々に永続化されると、復元元なしで旧スコアと新ルールが残るか、成功応答済みの編集が次の起動で取り消され得ます。`tests/unit/tennis_scene/human_annotation/test_web.py:83` は同一OS上で `KeyboardInterrupt` を注入するため、この永続化順序を検証していません。静的確認です。"
    },
    {
      "id": "B2",
      "prs": [
        3803
      ],
      "title": "上書き書き出しの中断で全件処理からクリップが無言で消える",
      "detail": "`export.overwrite=true` で既存クリップを再書き出しし、旧ディレクトリを `previous-output` に退避してから新ディレクトリを配置するまでにプロセスが強制終了すると、正規のクリップディレクトリが消えたままになります。`src/tennis_scene/human_annotation/export.py:376` の復元は新ディレクトリの `rename` が `OSError` を返した場合に限られます。`src/tennis_scene/generate_dataset/manifest.py:273` と `src/tennis_scene/pipeline/orchestration/clip_inputs.py:79` は残ったディレクトリを全件として扱うため、69件の試合で1件が消えても、通常の動画バッチやシーン生成は残り68件を処理できます。既存のキャンセル試験はエンコード中を対象にしており、退避直後の中断は未検証です。静的確認です。"
    },
    {
      "id": "B3",
      "prs": [
        3803
      ],
      "title": "固定GTのハッシュ変換で既存DBへの再取込が失敗する",
      "detail": "mainで作成したGT・Hybridの取り込み行は、旧 `projects.json` のハッシュを保持しています。同じ固定GTを `outcome-gt store` で再投入すると、`src/tennis_scene/analytics/db/outcome_gt.py:448` は参照側だけを4ファイルの新ハッシュへ変換するため、既存の取り込み行との比較で拒否します。既存V6 DBに対して `src/tennis_web/deployment/build-v6.sh:116` を同じ入力で再実行する場合も、注釈ハッシュを識別子に含めない同じ系列取り込みを再利用し、同じGT版に新ハッシュを書こうとして `outcome_gt.py:522` の既存行比較で止まります。固定GT v1・v2が実際に旧ハッシュを持つことは読取専用で照合済みです。既存DB上での再実行は静的確認です。"
    },
    {
      "id": "B4",
      "prs": [
        3803
      ],
      "title": "SLCSのドメイン均衡プロファイルが新しい試合IDを受け付けない",
      "detail": "`src/tasks/slcs/data/dataset.py:456` はサンプラーへ試合IDを渡しますが、`src/tasks/slcs/configs/train_real_rgb_temporal_domain_balanced.yaml:8` の対応表には `video_000` と `broadcast_*` が残っています。新配置の `match_001` を含む学習では、`src/tasks/slcs/data/sampling.py:41` が対応表にないIDとして拒否します。さらに、更新済みの `tests/unit/tasks/slcs/training/test_real_rgb_profiles.py:124` が期待する `match_001` とYAMLの `video_000` を読み取りで比較し、不一致を確認しました。新形式では放送映像にも試合IDが必要なため、現行プロファイルの対応表全体を入力と揃える必要があります。"
    },
    {
      "id": "B5",
      "prs": [
        3803
      ],
      "title": "ボールデータセットのMeiji入力が複数収録の分割を扱えない",
      "detail": "`src/tasks/ball_detection/generate_dataset/frame_store/sources/meiji.py:118` は、複数収録から選べた `sources.meiji` の入力を単一の `match_NNN` に切り替えました。試合集合の親ディレクトリを渡すと `src/tennis_scene/match_layout.py:21` が拒否し、試合を1つ渡して複数試合の分割を指定すると `src/tasks/ball_detection/generate_dataset/frame_store/builder.py:148` が余分なグループを拒否します。既存のリサイズと混合ストアのテストは `tests/unit/tasks/ball_detection/generate_dataset/test_ball_frame_store.py:69` と `:122` で旧fixtureを供給するため、どちらも検証対象のラベルや分割に到達する前に失敗します。既定の明治3カメラ設定の撤去は合意済みで、この指摘は引き続き受理する `sources.meiji` と既存回帰テストの不整合です。静的確認です。"
    }
  ]
}