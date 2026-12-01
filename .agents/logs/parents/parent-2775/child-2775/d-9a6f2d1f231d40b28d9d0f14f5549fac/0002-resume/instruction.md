# 親の判断（needs_parent への回答）

人間の判断: **#2775 で SceneResult v5 の契約を拡張する**（2026-11-29、選択肢「#2775でv5契約を拡張 (推奨)」）。合意も改訂済み。

## 依頼

1. SceneResult v5 が、v3 型の予測イベント（`source` = `rule` / `refiner`、`metadata.ball_events.version=1`、v3 の列構成と列挙順）と、v4 型の詳細注釈イベント（`source=annotation`、`version=2`）の両方を受け付けるようにする。選手同一性の層（identity 配列・`metadata.player_identities`）はイベントの種類と独立させる。
   - どちらのイベント契約かは `metadata.ball_events` の `version` と `source` から一意に決まるようにし、列・dtype・列挙順の不一致は従来どおり拒否する。推測による補完や読み替えはしない。
   - v5 の annotation 系（multiview-v5 の既存69クリップ）の検証結果と、`load_scene_result` の v1〜v5 互換は変えない。multiview-v5 を再検証して `status="verified"` のままであることを確認する。
   - `ball_event_schema.py`・`player_identity_schema.py`・`schema.py`[local path]`archive.py` で必要な箇所と、`src/tennis_scene/README.md` の「SceneResult v5」節を更新する。下流の `src/tennis_scene/analytics`（#2748）で v5 を読む箇所が、source を確認して annotation 以外を明示的に拒否するか（黙って集計しないか）を確かめ、必要なら同じ PR で拒否を明示する。
2. rule/refiner の予測イベントを持つ入力から SceneResult v5（`auto_link`）を出力し、既存の全 NPY メンバー（イベント配列を含む）がバイト単位で一致し、v5 検証と `validate_scene_result_arrays` を通ることを、合成 store の E2E テストで示す。v4 注釈入力の経路のテストも残す。
3. 既存の実装（`ac08d5cbd`）と回帰記録はそのまま使う。合意の他の条件（GPUを使わない、保存済み特徴の再利用、KPR の GPU 段）は変わらない。
4. 検証が済んだら commit・push し、`Closes #2775` の ready な実装PR（日本語本文）と、回帰記録の記録専用PR（`Refs #2775, #<実装PR>`）を作る。PR番号・完全な HEAD・受入条件ごとの証拠を報告し、PR CI 完了前に `state: "done"` を返す。長い pytest・mypy は `parent.local_jobs start` で起動して `waiting: local` を宣言する。
