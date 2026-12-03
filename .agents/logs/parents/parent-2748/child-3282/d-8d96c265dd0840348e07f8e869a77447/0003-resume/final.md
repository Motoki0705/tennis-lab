#3282 を push し、ready PR を作成しました。CI は起動済みです。[PR #3310](https://github.com/Motoki0705/tennis-lab/pull/3310)

ブランチは `codex/parent-2748-issue-3282-primary`、HEAD は `55b59ccf2a06686f70867b7b9fc32a0c53acd79e` です。

- **候補の出力**。GT ID と `match_default` の各条件で69点・94試行を出力しました。版付き JSON に、サーバー、レシーバー、サービスコート、両チームのエンドの候補と、根拠・信頼度・保留理由を保持します。
- **ID の監査**。GT の1,970配置行を未帰属のまま保持しました。自動連結は clip_062 の288配置行で GT と食い違い、候補に再連結の疑いを記録しました。
- **規則と精度**。両条件で全9ゲームの個人サービス順が C12 と両立し、チェンジサイド7回を誤検出なしで捉えました。サービスコートは両条件で92/94試行を確定し、92件すべてが規則上の期待値と一致しました。得点列や映像打者ラベルが候補生成に入らないことも検証しました。[監査表と再現手順](https://github.com/Motoki0705/tennis-lab/blob/55b59ccf2a06686f70867b7b9fc32a0c53acd79e/knowledge/runs/run-meiji-v6-player-observations/README.md)

追加単体11件を含む関連単体85件、PostgreSQL 統合2件、pre-commit、規約テスト293件が通りました。規約テストは277.33秒、最終 HEAD での再現は80.919秒で、監査 JSON は保存値とバイト単位で一致しました。

評価は詳細イベント注釈と既知の開始エンドを使った1試合です。個人の映像参照はサーバー34試行・レシーバー20試行で、再連結検出の閾値は別試合では未検証です。

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}