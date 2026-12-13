#4437 の最後の子です。#4445・#4569・#4570・#4571 はすべて main に入りました（最新は #4643 の merge commit af7c4a279f86e88a617cf9bef670722f89a5e15e）。作業はこれ以降の main から始めてください。

**登録済みの新しいデータ（読み取り専用。消さない・書き換えない）**
- ball dataset: `[local path]`。digest は Web `ae40f4872de420b7e6c958183c5e5912b9beb5eb6b6232dead1bd5c388fd6a0a`、TrackNet `ee2d0302ce35d0d844a3971976c0a2be8bed9f0edb50a02c19fea8d0da12d9d1`、Meiji `d05b23362a95ee9e5f8fc18bd8a9822200820d1d5a9edd3a1c817b5fb55b3332`。
- 選手 pose: `data/player_detection/poses-{web,tracknet,meiji}`（Web 293・TrackNet 93・Meiji 3cam 115 clip）。Web events の inventory は `8379f18b…`。
- 新しい画像シャードの多くは、旧 store のシャードと E: 内でハードリンクを共有しています。旧パスを消しても、共有している inode の容量は空きません。見かけの容量と実際に空く容量を分けて測ってください。

**進め方**
1. コードの削除と README・knowledge の更新は、そのまま PR にしてかまいません。#4439 設計書6節の検索式を使い、残る参照を一覧にしてから削除してください。
2. データの棚卸しは、子 Issue の範囲2に従ってコメントにまとめ、**needs_parent で報告してください。親が確認するまで、ローカル・Drive のどちらのデータも削除しないこと。** [local path] の配置と同期は `.agents/ops/storage_tier/README.md` に従い、同期処理が削除を逆向きに反映しない手順を棚卸しに含めてください。Drive は tennis-drive skill の手順（明示的な trash）を使います。
3. 棚卸しには、次の3点を必ず含めてください。
   - 変換に使った元注釈（Web 500 件の配布注釈、Meiji 3cam の元 JSON 171 件、TrackNet の CSV 95 件）と照合記録の保存先と、それが削除対象と重なるか
   - 新しい3 dataset と pose データに、E: 以外の独立した複製があるか
   - Drive の空き容量
4. checkpoint と予測配列は削除しない。旧 store 名を含む記録があれば、一覧で「残す」と区分してください。
5. knowledge の更新は knowledge-control skill に従ってください。過去の実験記録の本文は書き換えません。

**全体 CI**: main には ball_detection の外の既存の失敗（約208〜216件。event_vlm の収集エラー8ファイル、PostgreSQL 1件を含む）があります。PR と同時期の main を手動で起動して比べ、PR 固有の失敗0件を確認してください。push したターンでは wait を報告しないこと（HEAD が変わると blocker_repair_failed になる）。push の後に一度報告を返し、次のターンで wait を報告してください。
