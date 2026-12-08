# #2710 天候2手法（W1 WeatherEdit粒子モジュール[local path] Let it Snow!）の接続設計の調査

担当Issueは #2710（standalone、Issue本文と受入条件が仕様の正本。特に「天候の実装範囲」「2. 軸ごとの編集分布を揃える」「4. 本学習前の品質・接続確認」「コストと進め方」）。これは**調査だけのターン**。実装・commit・PRは不要。設計文書をworktreeの `tmp/i2710-weather-design.md` に書き、要点を最終メッセージで報告する。

## 制約

- 4手法の公式コードは**ライセンス確認を人間に質問中**。回答まで、公式repoのclone・ダウンロード・ビルド・実行はしない。コードは `gh api repos/<owner>[local path]<repo>[local path]<path>` や raw URL で読むだけにする。重み（CogVideoX-2B等）もダウンロードしない。
- GPUは使わない。
- 公式：WeatherEdit https://github.com/Jumponthemoon/WeatherEdit （General_Scene を使用。論文全体の再現はしない）、Let it Snow! https://github.com/galfiebelman/let-it-snow （論文補足 https://arxiv.org/html/2504.05296v4 §8.1 など）。
- 対象シーンはB00（NHTで再構成済み、`data/synthetic_data_generation/scenes/B00/`）。tennis-labはNHT内部をimportしない（公開CLI・標準exportだけ）。NHTの描画仕様は src/synthetic_data_generation/rendering/nht/README.md（RGBは線形光ではない、depthは期待z-depthで最前面depthではない）。src/synthetic_data_generation/README.md、dataset/court/README.md、third_party/nht/README.md も読む。SfM・alignmentを再推定しない。
- ローカル環境：RTX 5060 Ti 16GB（sm_120）、WSL2、RAM 39GB、CUDA toolkit 13.0、tennis-labのtorch 2.13+cu130、NHT trainerはtorch 2.9.1+cu130。公式環境はCUDA 11.8/torch 2.1。

## 調べて設計すること（W1・W2それぞれ）

1. 固定する公式commit、ライセンスと必須部品、パイプラインの段階ごとの入力（COLMAP形式・画像解像度・カメラモデル・マスク等）と出力。
2. 依存・CUDA拡張と、torch≥2.9/CUDA 13/sm_120でのビルドに必要と見込まれる修正。tennis-labの`.venv`を汚さない独立環境（uvなど）の案。
3. 必要な事前学習重み（名前・入手元・サイズ・ライセンス・gated）。
4. B00への接続：B00の既存COLMAP SfMと学習画像から公式手順が要求するシーン（3DGS、W2の衝突メッシュ用2DGSなど）を作る方法、NHTのscene座標・メートルscale・コート座標（alignment）との変換、2,048視点のカメラを各手法の座標へ渡す方法、粒子のscene extent・軸方向・粒子数をコート座標に合わせる方法。
5. **編集画像の作り方の選択肢と推奨**：(a) 各手法が自前の3DGSで画像全体を描く、(b) 天候層だけを描いてNHTの描画に合成する（遮蔽をどう求めるか。NHTの期待depthをそのまま使わない。NHT公開CLIへの出力追加が必要なら、その最小の公開境界を示す）、(c) その他。Issueの「背景を固定した天候追加」「no-edit QA（交点の追加変位p95≦2px案）」「生成器間の形状差は総合手法差として解釈」と、S1/S2が自前の表現で全体を描くこととの公平性を踏まえて比較する。
6. W1：雨・霧のモジュールの有無と設定（`weather_config.json` 等）、霧の粒子数によるVRAM・描画負荷、静止画1枚を視点ごとに描くときの時刻・seedの扱い（同時刻の別視点は同じ天候状態）。
7. W2：派生構成（濡れ・背景編集の無効化、SDSは維持、静的コート形状を変えない）の具体的な設定、MPM・Video-SDS（CogVideoX-2B）の段階、16GBでの実行可否（公式のCPU offload等のオプション、公式A100 40GBで約60分/シーン・効果）、動的な最適化結果から1,024視点の静止画を描く方法。SDS省略・量子化・クラウドは人間の判断事項なので、必要になりそうなら条件と根拠を示すだけにする。
8. 強度の校正：校正用視点でのコントラスト低下・前景粒子による遮蔽率などで弱/中を2手法間で揃える計測方法（detectorのtest精度は使わない）。
9. 費用見積もり：段階ごとのGPU時間・ピークVRAM・ディスク（32視点QAと1,024枚本番、雨・霧それぞれ）。根拠（論文値・スケーリング仮定）と不確実性を書く。生成全体の上限6 GPU時間（4手法合計）に対する見通し。
10. 実装計画：コードの置き場所（tennis-lab側の接続コード、公式コードの改変箇所の一覧）、テスト、軽いGPUでのsmoke手順（数分規模）、本番を再開可能な段階に分けたjob分割（1jobが長時間GPUを独占しない）、失敗IDの扱い（元画像で埋めない）。
11. 人間の判断が必要になり得る点と、そのときの選択肢・推奨。

最終メッセージ：結論の要約（W1/W2それぞれの実現性、推奨する編集画像の作り方、費用見積もり、主要リスク、判断事項）と設計文書のパス。
