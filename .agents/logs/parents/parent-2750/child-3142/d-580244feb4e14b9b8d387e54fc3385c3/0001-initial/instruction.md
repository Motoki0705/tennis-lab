# #3142 候補イベントの合成推論教師を生成し独立監査する（pilot段階）

担当issue #3142 の本文が作業範囲と受入条件の正本。

## 入力

- 窓・契約（#3135、PR #3187 でmainにマージ済み）: `src/tasks/event_vlm/` のschema・照合・教師用入力表示（frame sheet）・教師検証と、版付きの候補・窓 `data/event_vlm/meiji-v4-short-windows-v2`（レビュー修正後の改訂版。v1は旧版で使わない）（生成記録 `knowledge/reports/meiji-v4-event-vlm-inputs.md`）。学習用の教師検証（`for_training=True`）を必ず通す。教師専用の観測を学習用の出力に入れない、照合結果・GT・除外理由と矛盾する教師を通常採用しない、という契約はレビューで確定済み。
- V4のラベル定義: `knowledge/runs/run-i2733-meiji-event-labels-v4/README.md`、`src/tennis_scene/ball_event_labels.py`。
- 親 #2750 §5.1〜§5.2。

## 親の決定

- 独立監査の層化: 少数クラス（volley_center、net_in、service_let、smash、serve_underhand、volley_backhand）・サーブ・ネット・`label_conditioned`・`no_event` は全件。その他は (kind, subtype) × 候補種別（oracle／上流候補）の各層から25%以上、かつ層ごとに最低5件（層が5件未満なら全件）。
- 生成・GT照合後の確認・監査は、それぞれ別のCodexセッションで行う。生成者の自己採点で合格にしない。
- Codexは `.agents/ops/lib/agents.conf` の `CODEX_MODEL` を `codex exec` で使う。別のcampaignがCodexを30並列で使用中なので、pilotの並列数は10までにし、429は指数バックオフで再試行して台帳に残す。
- train splitだけを使う。val/testの映像・候補は、教師生成・prompt調整・選別に使わない（基盤の学習用経路が拒否することも確認する）。
- 出力版は `data/event_vlm/meiji-v4-teachers-v1`（教師層）。元データを上書きしない。

## 今回のターンで行うこと（pilot）

1. 教師生成のcampaign toolを `src/tasks/event_vlm/teacher/` に作る（盲検生成 → GT照合 → 不一致・unresolvedの独立確認 → 根拠の再生成または除外 → 独立監査 → 不合格の修正と再監査、負例は上流FPを期待 `no_event` で同じ手順）。工程単位で再開でき、状態・試行・token（cache込み・除く）・時間を台帳に残す。
2. train候補から層化して40候補程度を選んだpilotを回す。少数クラスとno_eventを必ず含める。
3. pilotの費用（token・時間・attempt数）と品質（盲検の一致率、label_conditioned率、label_issue、監査の合格率と不合格理由）を集計する。教師の具体例を、frame sheetか短い確認動画と並べて親が確認できる形で5件以上保存する（少数クラス・no_event・不合格例を含める）。
4. 全件（V4 trainの全候補）の費用と所要時間を外挿する。長時間になる場合は本体を `tl parent-local-jobs start` で起動し、`wait.kind: "local"` で宣言してよい。
5. pre-commit・関連pytestを通してcommit・pushし、draft PRにする。`needs_parent` で返し、全件投入の推奨並列数・費用見込み・pilotで見つかったprompt・契約の問題を書く。

Web由来イベント（#3136 の `web-events-v1`、注釈は実行中）の教師は、注釈の完了後に同じ手順・同じ監査基準で行う。今回は扱わない。
## 共通のモジュール配置（親 #2750 の子タスク間の取り決め）

- 新設モジュールは `src/tasks/event_vlm/`。上位の `src/tasks/event_vlm/README.md` と、AGENTS.md のモジュール表への追記は、短窓・契約の子タスク #3135 が担当する。
- 他の子タスクは自分のサブパッケージ（例: `vlm_inputs/`、`web_events/`、`teacher/`、`domain_corpus/`）にREADMEを置く。上位READMEが先にmainに入っていれば、その表へ1行を追加する。まだ無い場合は、空の `src/tasks/event_vlm/__init__.py` だけを作り、上位READMEは作らない。
- 大容量の生成物は `data/event_vlm/<version>`（SFT）と `data/tennis_domain_corpus/<version>`（DAPT）に置く。campaignの作業出力は `outputs/event_vlm/...` に置く。いずれもgit管理しない。
- Codexを内部で並列起動するcampaignでは、`.agents/ops/lib/agents.conf` の `CODEX_MODEL` を使う。worker終了後も続く長時間の本体は `tl parent-local-jobs start` で起動し、job IDを `waiting: local` で宣言する。
- 費用について: 人間の合意により、Codexの週次利用枠を超えてもクレジットで継続してよい。ただし大規模投入の前にpilotで費用と品質を実測し、親へ報告して確認を受ける。
