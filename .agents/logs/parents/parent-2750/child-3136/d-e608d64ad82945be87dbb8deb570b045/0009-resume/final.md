停止時点で確定していた **258 / 1,034クリップ、3,514イベント**を、部分版 `data/event_vlm/web-events-v1` に固定しました。train 180件、val 41件、test 37件です。testは評価専用です。途中中断29件、工程失敗12件、未着手735件は、IDと除外理由をmanifestに記録しました。 [固定版manifest]([local path])

| クラス | train | val | test | 合計 |
|---|---:|---:|---:|---:|
| bounce | 1,138 | 280 | 209 | 1,627 |
| groundstroke_forehand | 535 | 130 | 89 | 754 |
| groundstroke_backhand | 406 | 125 | 81 | 612 |
| serve_overhead | 162 | 32 | 34 | 228 |
| volley_forehand | 72 | 13 | 19 | 104 |
| volley_backhand | 51 | 12 | 13 | 76 |
| net_fault | 36 | 5 | 8 | 49 |
| smash | 31 | 9 | 5 | 45 |
| net_in | 10 | 2 | 2 | 14 |
| serve_underhand | 3 | 0 | 0 | 3 |
| service_let | 1 | 0 | 0 | 1 |
| volley_center | 1 | 0 | 0 | 1 |
| unknown | 0 | 0 | 0 | 0 |

裁定前の一次注釈と盲検監査の差異は **832 / 3,550件（23.4%）**でした。pilotと重複した4クリップでは56イベントすべてが100 ms以内で対応し、kind・subtype・statusは53件で一致しました。着手は計画順の先頭299件に集中し、チャンネル別の確定率は0〜52%でした。 [集計]([local path]) [データカード]([local path])

中断分を含む837試行の観測下限は、入力 **409,409,628**・出力 **14,292,894** トークンです。試行時間の合計は113時間6分54秒、起動から停止までは3時間55分52秒でした。請求額と1試行分のトークン数は未取得です。

ラベル258件、確認動画258本、試行台帳837件のハッシュを照合しました。復元した動画は全896フレームで準備台帳と表示時刻・表示時間が一致しました。人手の正解との比較と下流SFTでの効果測定は未実施です。

- 実装 `codex/parent-2750-issue-3136-primary`、HEAD `c7cb31129864da1ba50a5c30d455354f929e40d2`。pre-commit、関連pytest 22件、push前規約テスト280件が成功しました。readyでCI起動済みです。 [PR #3191](https://github.com/Motoki0705/tennis-lab/pull/3191)
- 記録 `codex/parent-2750-issue-3136-record`、HEAD `c3c43b2c2d77912827ca4d4f9ba0a9c2a551603b`。固定版とpilotの再照合、ナレッジ検証、push前規約テスト1件が成功しました。readyでCI起動済みです。 [PR #3201](https://github.com/Motoki0705/tennis-lab/pull/3201)

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}