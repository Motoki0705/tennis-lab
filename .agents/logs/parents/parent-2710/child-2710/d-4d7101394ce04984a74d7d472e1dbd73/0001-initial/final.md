モデル予測を参照せず、`real-video-v1` の8,840枚に条件タグと判定根拠を付けました。[Draft PR #3198](https://github.com/Motoki0705/tennis-lab/pull/3198) のbaseは `codex/parent-2710-issue-2710-primary` です。

- Branch `codex/parent-2710-issue-2710-realtag`
- HEAD `bfe8145ddaf9e81870343ffd930d24d6f401ef71`
- CSV SHA-256 `740be273214b8b7c597cc5fe9ccc6d20e04639963f2e8948fe087d64e4ad56c2`

| タグ | val 画像 / 動画 | test 画像 / 動画 |
|---|---:|---:|
| 全件 | 4,468 / 249 | 4,372 / 249 |
| `normal` | 4,256 / 243 | 4,220 / 245 |
| `strong_shadow` | 208 / 28 | 151 / 29 |
| `backlight` | 0 / 0 | 0 / 0 |
| `rain` | 0 / 0 | 0 / 0 |
| `fog` | 0 / 0 | 0 / 0 |
| `unknown` | 4 / 4 | 1 / 1 |
| 複数タグ | 0 / 0 | 0 / 0 |

目視確認は約22分でした。498動画の代表2,660枚を確認し、164動画を全フレーム確認に回しました。重複を除く確認画像は4,744枚で、うち107枚を原寸で再確認しました。画面切替やリプレイで判定材料が不足した5枚を `unknown` としました。逆光・雨・霧の実環境での頑健性は、この集合では評価できません。B00の撮影JPEG24枚との目視照合で、同じ会場に見える動画は見つかりませんでした。

[完全版CSV](https://github.com/Motoki0705/tennis-lab/blob/bfe8145ddaf9e81870343ffd930d24d6f401ef71/outputs/court_detection/campaign/weather-sun-ablation-v1/real-tags/real-tags.csv) は保存上限を超えるためworktreeの `outputs` に置きました。PRに含めた判定表2点から再生成し、バイト単位の一致とregistry全ID・順序・タグの排他規則を確認しました。[再生成手順](https://github.com/Motoki0705/tennis-lab/blob/bfe8145ddaf9e81870343ffd930d24d6f401ef71/knowledge/runs/run-court-weather-sun-real-tags/README.md)

新規13件を含むpytest 18件と、push前の規約テスト113件が通過しました。保存規約検査はエラー・警告0件です。pre-commitの対象外にある追加Pythonにはruffとmypyを直接実行し、両方通過しました。PRのCIは起動済みで、結果は未確認です。

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}