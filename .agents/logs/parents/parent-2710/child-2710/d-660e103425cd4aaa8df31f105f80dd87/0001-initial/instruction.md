# #2710 太陽光2手法（S1 GS-IR／S2 R3DG）の接続設計の調査

担当Issueは #2710（standalone、Issue本文と受入条件が仕様の正本。特に「太陽光の実装範囲」「2. 軸ごとの編集分布を揃える」「4. 本学習前の品質・接続確認」「コストと進め方」）。これは**調査だけのターン**。実装・commit・PRは不要。設計文書をworktreeの `tmp/i2710-sun-design.md` に書き、要点を最終メッセージで報告する。

## 制約

- 4手法の公式コードは**ライセンス確認を人間に質問中**。回答まで、公式repoのclone・ダウンロード・ビルド・実行はしない。コードは `gh api repos/<owner>[local path]<repo>[local path]<path>` や raw URL で読むだけにする。
- GPUは使わない。
- 公式：GS-IR https://github.com/lzhnb/GS-IR （CVPR 2024）、R3DG https://github.com/NJU-3DV/Relightable3DGaussian （論文 https://arxiv.org/abs/2311.16043 、正式名 Relightable 3D Gaussians: Realistic Point Cloud Relighting with BRDF Decomposition and Ray Tracing）。
- 対象シーンはB00（NHTで再構成済み、`data/synthetic_data_generation/scenes/B00/`）。tennis-labはNHT内部をimportしない（公開CLI・標準exportだけ）。NHTの描画仕様は src/synthetic_data_generation/rendering/nht/README.md。src/synthetic_data_generation/README.md、dataset/court/README.md、third_party/nht/README.md も読む。S1/S2で再構成が必要なら同じ撮影画像・既存カメラを使い、SfM・alignmentを再推定しない。
- ローカル環境：RTX 5060 Ti 16GB（sm_120）、WSL2、RAM 39GB、CUDA toolkit 13.0、tennis-labのtorch 2.13+cu130、NHT trainerはtorch 2.9.1+cu130。公式環境はtorch 1.12/CUDA 11.6〜11.8。

## 調べて設計すること（S1・S2それぞれ）

1. 固定する公式commit、ライセンスと必須部品（diff-gaussian-rasterization系、nvdiffrast、BVH等）、学習・材質分解・baking・再照明の段階ごとの入力（COLMAP形式・解像度・カメラモデル・マスク等）と出力。
2. 依存・CUDA拡張と、torch≥2.9/CUDA 13/sm_120でのビルドに必要と見込まれる修正。tennis-labの`.venv`を汚さない独立環境（uvなど）の案。
3. B00への接続：B00の既存COLMAP SfMと学習画像から各手法のシーンを学習する手順、NHTのscene座標・メートルscale・コート座標（alignment）との変換、2,048視点のカメラを各手法の座標へ渡す方法、屋外・高密度Gaussianでの負荷。
4. **太陽の与え方**：共通の太陽＋天空光HDR環境の定義（太陽円盤の角度幅・方向・天空光と色温度の固定、露出・white balance・tone mappingの揃え方）。S1：公開のHDR環境マップ置換と点光源・shadow-mapデモから、太陽の方向光と投影影を扱うアダプターの設計（既存の点光源デモは方向光APIではない。露出・色調変更だけではS1不成立）。S2：環境マップ・光の回転と方向別visibility（ray tracing）で太陽方向を与える方法、狭い光源をサンプリングできるかの確認方法。両手法で太陽の定義を一致させる方法。
5. 割当：Issueの初期案（コート座標の方位0/90/180/270°、高度15/45/75°、直射光強度0.75/1.0/1.25の相対値）を各手法のパラメータへ写す方法。
6. 撮影時の影の焼き付き（二重影）と、影が太陽方向に応じて動くことの確認方法。no-edit再描画QA（元NHTとの線交点のずれ・欠損・色空間・露出差、交点の追加変位p95≦2px案）の具体的な検査点と測り方。
7. 費用見積もり：段階ごとのGPU時間・ピークVRAM・ディスク（B00の学習・材質分解、32視点QA、1,024枚本番）。根拠（論文値・スケーリング仮定）と不確実性を書く。生成全体の上限6 GPU時間（4手法合計）に対する見通し。
8. 実装計画：コードの置き場所（tennis-lab側の接続コード、公式コードの改変箇所の一覧）、テスト、軽いGPUでのsmoke手順（数分規模）、本番を再開可能な段階に分けたjob分割（1jobが長時間GPUを独占しない）、失敗IDの扱い（元画像で埋めない）。
9. 人間の判断が必要になり得る点と、そのときの選択肢・推奨。

最終メッセージ：結論の要約（S1/S2それぞれの実現性、太陽の共通定義、費用見積もり、主要リスク、判断事項）と設計文書のパス。
