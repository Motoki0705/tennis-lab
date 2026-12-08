# #2710 realtag担当: 実画像評価集合の条件タグを事前に付ける

Issue #2710 の評価方法は「通常条件、強い影、逆光、雨、霧を可能な範囲で事前にタグ付けし、各層の画像数・独立動画数と成績を掲載する。判断不能はunknown」と定めている。あなたの担当は、このタグ付けを**モデル予測を一切見ずに**完了させること。GPU・公式3DGSコードは使わない。

## 土台と入力
- 統合担当(primary)のPR #3188 のbranch `codex/parent-2710-issue-2710-primary`(HEAD `5fa265e3d80ea31b4f5a3056d2728feb66850d2c`)から作ったworktreeで作業する。primaryのファイル(`knowledge/runs/run-court-weather-sun-foundation/`)、src/、tests/ は変更しない。タグの判定基準は primary の README「実画像の層別案」の表をそのまま使う(勝手に変えない。曖昧なケースの扱いを追加で決めた場合はREADMEに明記する)。
- 評価集合(読み取り専用): `[local path]`(`real-video-v1`、seed 42。val 4,468枚・249動画、test 4,372枚・249動画)と、TCD store `[local path]`(`dataset.json`, `index.npz`, `shards/`)。画像の読み出しは既存の `src/utils/data/image_record_store` などrepoの読み取り経路を使う。

## 進め方
1. 動画単位で先に判定する。各動画から時間方向に均等な代表フレーム(目安6枚以上)を並べたコンタクトシートを作り、動画ごとの候補タグを付ける。雨筋・暗部など細部は原寸でも確認する。
2. 代表フレームの間でタグが変わる動画、境界的な動画、unknownの動画は、その動画の**全フレーム**を確認して画像単位でタグを付ける。動画内で一様と確認できた場合だけ、動画のタグを全フレームへ展開する(展開した事実をevidenceに残す)。
3. 出力CSV: `sample_id, video_id, split, tags, evidence`。registryと同じ順序、全IDと1対1。tagsは `normal|strong_shadow|backlight|rain|fog|unknown` の組合せ(normal・unknownは他と排他)。
4. 集計: split×タグごとの画像数・独立動画数、複数タグの重複数、unknown数。雨・霧が少ない場合はその旨を明記する。
5. 混入確認の補助: B00の撮影フレーム(view-manifestの `scene.captured_frames` の抽出JPEG)と同じ会場に見える動画がないかも目視で確認し、あれば動画IDと根拠を報告する(画像ハッシュ照合では近似一致0件と確認済み)。

## 置き場所と返すもの
- 再現用スクリプト(コンタクトシート生成、CSVの検証: 全ID・順序・排他規則・集計の再計算)とREADMEは `knowledge/runs/run-court-weather-sun-real-tags/` に置く。検証スクリプトには run dir 内の `test_*.py` を付ける。CSVのサイズとknowledgeの保存規則を確認し、repoに入れられない場合はworktreeの `outputs/court_detection/campaign/weather-sun-ablation-v1/real-tags/` に置いてSHA-256をREADMEに記録する。コンタクトシート画像はcommitしない。
- 判定作業そのもの(画像を見る工程)はあなたが行う。所要時間・確認した画像枚数・全フレーム確認に回した動画数を記録する。
- `.venv/bin/python` でテストを実行し、ruff・mypyを通してcommit。push後、**base=`codex/parent-2710-issue-2710-primary` のdraft PR**(本文は日本語、`Refs #2710, #3188`)を作る。最終メッセージにPR番号・完全HEAD・CSVのSHA-256・集計表を書き、`PARENT_RESULT` は `state: "done"`。
