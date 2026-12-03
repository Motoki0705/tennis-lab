# event-vlm-sft-v1 データカード

train の A1 は 3,349 候補、A2 は明治V4の監査済み 22 候補です。
A2 は同じ候補の A1 行を対照にできます。val/test は評価入力と参照ラベルを持ちます。
Webの試合は元YouTube動画単位、明治V4は同一試合内のクリップ単位で分割されています。

## 出典と利用条件

- 明治V4はソフトテニスのプロジェクト収録です。meiji-v4-short-windows-v2 の4視点・1080p短窓を照合して参照します。公開再配布ライセンスの記録は確認できませんでした。
- web-events-v1 は硬式テニスです。2026-12-02T04:13:01Z に注釈を停止し、258/1,034 クリップを確定した部分版です。 固定720p JPEGから保存PTSで前2秒・後3秒の短窓を切り出しました。個々の出典とチャンネルはローカル manifest にあります。
- Web映像はプロジェクトの決定に基づき、著作権法第30条の4の範囲での内部利用に限定し、再配布を禁止します。公開再配布の許諾は本版の利用根拠に含まれていません。 [プロジェクトの決定](https://github.com/Motoki0705/tennis-lab/issues/2750#issuecomment-7330181366) · [著作権法](https://laws.e-gov.go.jp/law/345AC0000000048#Mp-At_30_4)

## クラス、候補源、split

表は候補単位の学習ラベルまたは評価参照ラベルです。 同じ接触のoracle候補と上流候補を含みます。 上流の非接触はpilotで採用された1候補のみ確定しました。 曖昧な注釈、時刻ずれ、判定範囲外、除外接触の近傍、未確認のFPは unresolved で保持します。

| クラス | train/oracle_gt | train/upstream_pred | train/web_annotation | val/oracle_gt | val/upstream_pred | val/web_annotation | test/oracle_gt | test/upstream_pred | test/web_annotation |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| serve_overhead | 49 | 47 | 162 | 18 | 18 | 32 | 11 | 11 | 34 |
| serve_underhand | 11 | 9 | 3 | 0 | 0 | 0 | 5 | 2 | 0 |
| groundstroke_forehand | 113 | 111 | 535 | 23 | 22 | 130 | 20 | 20 | 89 |
| groundstroke_backhand | 12 | 12 | 406 | 7 | 7 | 125 | 5 | 5 | 81 |
| volley_forehand | 16 | 12 | 72 | 4 | 1 | 13 | 4 | 3 | 19 |
| volley_backhand | 12 | 8 | 51 | 3 | 1 | 12 | 4 | 3 | 13 |
| volley_center | 1 | 0 | 1 | 0 | 0 | 0 | 0 | 0 | 0 |
| smash | 4 | 3 | 31 | 5 | 2 | 9 | 2 | 1 | 5 |
| service_let | 2 | 2 | 1 | 2 | 0 | 0 | 0 | 0 | 0 |
| net_in | 1 | 0 | 10 | 0 | 0 | 2 | 0 | 0 | 2 |
| net_fault | 18 | 9 | 36 | 4 | 2 | 5 | 4 | 1 | 8 |
| bounce | 174 | 168 | 1136 | 45 | 44 | 280 | 40 | 36 | 209 |
| unknown | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| no_event | 0 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| unresolved | 1 | 107 | 2 | 0 | 32 | 0 | 0 | 27 | 0 |

## 競技と独立接触の支持数

| split | 明治クリップ | Webクリップ | V4独立接触 | Web独立接触 | Web可変PTSクリップ |
| --- | --- | --- | --- | --- | --- |
| train | 47 | 180 | 414 | 2446 | 13 |
| val | 11 | 41 | 111 | 608 | 0 |
| test | 11 | 37 | 95 | 460 | 5 |

独立接触はV4のoracle注釈とWebの採用注釈から数えます。 上流候補の一致や採用教師の重複を加算せず、注釈の確度は statistics.json に残しました。

### 少数クラスと追加収集の目安

V4のみの支持数を起点にWebの増分を加え、計画上の目安を各クラス train 30・val 20・test 20 接触に置きました。 この目安はサンプリングやモデル選定に使っていません。 追加クリップ数は、同じ Web の観測率を置いたときの「不足数 × 現在のクリップ数 / Web支持数」の切り上げです。 Webで未観測のクラスは頻度推定に必要な観測がなく、同分布での外挿は未定です。 停止時のチャンネル偏りと競技差があるため、独立した試合を対象とする層化収集の下限目安として扱います。

| クラス | split | V4 | Web増分 | 合計 | 不足接触 | 追加Webクリップの試算 |
| --- | --- | --- | --- | --- | --- | --- |
| net_in | train | 1 | 10 | 11 | 19 | 342 |
| net_in | val | 0 | 2 | 2 | 18 | 369 |
| net_in | test | 0 | 2 | 2 | 18 | 333 |
| serve_underhand | train | 11 | 3 | 14 | 16 | 960 |
| serve_underhand | val | 0 | 0 | 0 | 20 | 未観測 |
| serve_underhand | test | 5 | 0 | 5 | 15 | 未観測 |
| service_let | train | 2 | 1 | 3 | 27 | 4860 |
| service_let | val | 2 | 0 | 2 | 18 | 未観測 |
| service_let | test | 0 | 0 | 0 | 20 | 未観測 |
| smash | train | 4 | 31 | 35 | 0 | 0 |
| smash | val | 5 | 9 | 14 | 6 | 28 |
| smash | test | 2 | 5 | 7 | 13 | 97 |
| volley_backhand | train | 12 | 51 | 63 | 0 | 0 |
| volley_backhand | val | 3 | 12 | 15 | 5 | 18 |
| volley_backhand | test | 4 | 13 | 17 | 3 | 9 |
| volley_center | train | 1 | 1 | 2 | 28 | 5040 |
| volley_center | val | 0 | 0 | 0 | 20 | 未観測 |
| volley_center | test | 0 | 0 | 0 | 20 | 未観測 |

## 推論教師

- meiji-v4-teachers-v1/pilot のpilot 40候補のうち採用 22、除外 17、ラベル疑義 1。 採用内訳は陽性 21、非接触 1 です。
- ラベル条件付きは採用 1/22（4.5%）。 明治V4のpilot共有入力に一致する監査済み本文をA2で使用します。Web、val、testの推論教師は0件です。
- 教師除外は候補の判定契約に不適格 5、 裁定で映像根拠不足 4、 修復後に保留 7、 再監査不合格 1。 裁定で映像根拠が足りなかった事例には再サーブが窓外だったサービスレットが含まれます。
- ラベル疑義 video_000/clip_035/oracle_gt/e041 はV4の volley_forehand を保持し、ポイント終了境界に疑義ありと記録しました。
- A2クラス内訳は bounce 2, groundstroke_backhand 2, groundstroke_forehand 3, net_fault 3, net_in 1, no_event 1, serve_overhead 3, serve_underhand 2, smash 3, volley_backhand 1, volley_forehand 1 です。

## 除外と保留

V4のポイント外・レビュー除外、Webの除外接触・判定不能区間は元台帳を参照します。 Webの未公開クリップには停止時に未着手、確定ラベルなし、工程失敗・保留の理由があります。 A1の unresolved 理由別内訳は statistics.json にあります。

| split | V4 除外接触 | Web 除外接触 | Web 未着手 | Web 確定ラベルなし | Web 工程失敗・保留 |
| --- | --- | --- | --- | --- | --- |
| train | 193 | 306 | 520 | 16 | 8 |
| val | 63 | 41 | 100 | 13 | 1 |
| test | 37 | 76 | 115 | 0 | 3 |

## 注釈・教師の生成費用

| 作業 | 試行 | 入力token | キャッシュ入力 | 出力token | 累積ワーカー時間 (h) |
| --- | --- | --- | --- | --- | --- |
| Web部分版 | 837 | 409,409,628 | 325,788,288 | 14,292,894 | 113.12 |
| V4教師pilot | 113 | 50,074,151 | 44,015,616 | 1,485,639 | 12.26 |

入力tokenはキャッシュ分を含みます。両作業とも1試行分のtokenが欠測しているため観測下限です。請求額は未取得です。 [Web部分版の記録](https://github.com/Motoki0705/tennis-lab/pull/3201) · [V4教師pilotの記録](https://github.com/Motoki0705/tennis-lab/pull/3247)
