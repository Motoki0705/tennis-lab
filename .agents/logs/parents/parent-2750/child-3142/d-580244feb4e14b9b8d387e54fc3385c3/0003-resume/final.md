V4 trainの40候補でpilotを完了し、独立監査と学習用検証を通過した**22件**を保存しました。[教師層の集計](https://github.com/Motoki0705/tennis-lab/blob/b0ce79195cebac2e677ca2d1fdeae065138a9e51/data/event_vlm/meiji-v4-teachers-v1/pilot/report.json) · [映像付き確認例6件](https://github.com/Motoki0705/tennis-lab/blob/b0ce79195cebac2e677ca2d1fdeae065138a9e51/outputs/event_vlm/meiji-v4-teachers-v1/pilot/examples/index.html)

- 盲検一致は22/35件（62.9%）。独立裁定18件の内訳は、条件付き再生成8件、除外9件、ラベル疑義1件でした。
- 初回監査は22/30件合格。修復した8件はすべて `unresolved` となり、うち7件がその判断で再監査に合格しました。最終採用はGTと一致する陽性21件と、照合契約を満たす `no_event` 1件です。ラベル条件付きの採用は1件でした。
- ラベル疑義は `clip_035/e041` です。既存V4は連続接触をポイント終了原因と判断し、今回の裁定は相手ペアの動きから終了後の球回収と判断しました。両方の根拠を記録し、疑義は派生台帳に保存しました。

| 費用 | Pilot 40候補 | 全903候補への外挿 |
| --- | ---: | ---: |
| 試行数 | 113（2.83/候補） | 約1,762（1.95/候補） |
| 入力tokens（キャッシュ込み／非キャッシュ） | 5,007万[local path] | 約8.21億[local path],539万 |
| 出力tokens | 149万 | 約2,430万 |
| 稼働時間 | 1時間52分 | 10並列で理想19.7時間、pilot稼働率で30.0時間 |

Pilotの1候補あたりは入力125.2万、非キャッシュ15.1万、出力3.71万 tokensでした。全件の外挿ではそれぞれ90.9万、10.6万、2.69万です。タイムアウト1試行の使用量は欠測です。

現設定で全件へ進む場合は、429が観測されなかった**10並列**を推奨します。全件投入の判断では、サービスレット3候補で再サーブが窓外だった点と、FP 2件で歩行を根拠にした `no_event` が監査で棄却された点を考慮してください。

実装HEADは `b0ce79195cebac2e677ca2d1fdeae065138a9e51`、記録HEADは `01e805e3e1e606eeb9ea0ef0bb51ee3bdfe145cf` です。関連pytest 37件、pre-commit、push前規約テスト292件が通過し、両PRのCI起動を確認しました。[実装 draft PR #3244](https://github.com/Motoki0705/tennis-lab/pull/3244) · [knowledge記録PR #3247](https://github.com/Motoki0705/tennis-lab/pull/3247)

PARENT_RESULT {"schema_version":1,"state":"needs_parent","wait":null}