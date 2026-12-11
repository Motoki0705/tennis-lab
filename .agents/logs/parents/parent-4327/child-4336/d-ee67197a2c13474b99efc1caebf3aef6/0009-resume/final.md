{
  "schema_version": 2,
  "repair_id": "[private identifier]",
  "pr": 4363,
  "head_sha": "65648b5ba42786c9907a95fad142f4dbcc37fb20",
  "responses": [
    {
      "id": "B1",
      "status": "fixed",
      "verification": [
        {
          "status": "passed",
          "summary": "LSF 4294 の生成記録3ファイルを変更せず、LSF 4296 で固定4問・32 completion・31,042トークンの entropy を計算し、score --entropy-dir で全32件の採点と保存を確認。Drive の成果物も照合済み。"
        },
        {
          "status": "passed",
          "summary": "全248,320語彙の直接計算との最大差は2.86102×10⁻⁶ nats（許容値0.001 nats）。計算・直接比較・保存は16.11秒、PyTorch のピーク割り当ては11.68 GiB。旧 LSF 4295 の subset 欠落による拒否も再現した。"
        }
      ]
    },
    {
      "id": "B2",
      "status": "fixed",
      "verification": [
        {
          "status": "passed",
          "summary": "生成と entropy を同じ固定 val ローダーと DB QA v1 デコーダーに接続。実データの生成再開、v1／v2 の画素一致、既存 v2 読込、旧 pass-at-k CLI の拒否を確認。#4359 のマージ後の main との統合結果で、検証 HEAD とソース・スクリプト・テストが一致した。"
        },
        {
          "status": "passed",
          "summary": "対象の回帰テスト127件、pre-commit、push 前の規約テスト278件（222.51秒）に合格。"
        }
      ]
    },
    {
      "id": "B3",
      "status": "fixed",
      "verification": [
        {
          "status": "passed",
          "summary": "CPU の CLI 回帰で、メタデータのない旧マージ済み重みを生成時と同じ pin で entropy のモデルロード直前まで渡せることを確認。pin なし、誤った pin、生成時のモデル digest と異なる重みはいずれも拒否した。"
        }
      ]
    }
  ],
  "wait": null
}