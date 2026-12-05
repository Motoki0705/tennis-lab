削除範囲の比較表と依存関係を [#3544 のコメント](https://github.com/Motoki0705/tennis-lab/issues/3544#issuecomment-7433730148) に記録し、掲載内容を照合しました。調査版は `codex/parent-3524-issue-3544-primary` の `9efe659fc6652fd8ceb5d45db043f2a41b26959b` です。作業ツリーの差分は0件です。

### 削除範囲の選択肢

| 案 | 対象本体の削減 | 使えなくなる機能 | 引き続き使える機能 | 付随変更 |
|---|---:|---|---|---|
| **A　3単位を削除** | **10,318行** | V5の向き補正・身体の欠損補完を比較する機能、V6の再生成・公開、身体配置だけを再生して原因を調べる機能、V6の固定採点 | 標準の身体配置、公開済みV6の読込・統計、多視点の再構成と比較描画 | 3つのCLIの監査登録と使用例を整理。標準・FastHMRの配置テストで使う部品を残し、配置評価への依存を外す |
| **B　V5後段補正とV6ビルダーを削除し、配置診断を残す** | **8,652行** | V5の補正比較、V6の再生成・公開、V6専用の一括採点（固定参照・候補比較・最終testの事前登録） | Aで使える機能に加え、保存した4カメラの入力から配置をCPUで再生し、欠測・向き・再投影を調べるPython API | 3つのCLIの監査登録とV6専用テスト・手順を整理。既存の配置診断4モジュールを残す |
| **C　V5後段補正だけを削除** | **約3,154行**（3,239行削除・85行移設） | V5の向き補正・身体の欠損補完の比較 | Bで使える機能に加え、V6の再生成・公開と固定採点 | 後段補正CLIとその監査登録を整理。採点と追跡の連続性に必要な定義だけを配置評価へ移す |

行数は Git 追跡ファイルの物理行で、README・JSONを含み、付随テストと参照修正を除きます。3単位の本体は #3537 の調査版から差分0です。配置の原因調査を続けるなら **B**、V6の再生成または固定採点が必要なら **C**、配置診断も不要と確認できれば **A** が候補です。 [#3537 の調査](https://github.com/Motoki0705/tennis-lab/issues/3537#issuecomment-7433283147) · [#3524 合意記録2](https://github.com/Motoki0705/tennis-lab/issues/3524#issuecomment-7433515890)

### 依存関係と残る入口

- **配置評価が2単位を参照します。** `scoring.py` は後段補正の角度・区間処理を使い、`v6.py` は時刻・追跡の契約と固定マニフェストのハッシュを使います。Cの移設はそれぞれ13行、71行、1行です。`v6.py` と `__main__.py` は `meiji_v6.inputs` のファイル照合と公開追跡の読込にも依存します。Bで残す `replay.py`・`stages.py`・`heading.py`・`metrics.py` は両単位からの移設が0行です。既存の再生APIは4カメラ・4選手の多視点レシピを受け付けます。標準レシピの保存索引を直接受け付ける場合の追加工数は不明です。 [採点の依存](https://github.com/Motoki0705/tennis-lab/blob/9efe659fc6652fd8ceb5d45db043f2a41b26959b/src/tennis_scene/evaluation/body_placement/scoring.py#L11) · [V6評価の依存](https://github.com/Motoki0705/tennis-lab/blob/9efe659fc6652fd8ceb5d45db043f2a41b26959b/src/tennis_scene/evaluation/body_placement/v6.py#L30) · [再生API](https://github.com/Motoki0705/tennis-lab/blob/9efe659fc6652fd8ceb5d45db043f2a41b26959b/src/tennis_scene/evaluation/body_placement/replay.py#L185)
- **V6ビルダーの削除だけで入口を失う追加のPythonファイルは0件でした。** Python 5,404本をAST解析し、構文エラー0件。入口50件と外部呼び出し元39件から確認しました。`multiview_pose`・`multiview_tracking`・`multiview_scene` は独立CLIと未分割の `unsegmented/stage2.py` から使います。選手IDには `build_meiji_tracking_identity` と統計の読込、姿勢比較には `pose_comparison` CLI、LOCOには `build_loco_geometry` と保存比較が残ります。V6専用の公開処理はA/Bで消えます。 [入口と参照元の一覧](https://github.com/Motoki0705/tennis-lab/issues/3544#issuecomment-7433730148)
- **削除するCLIごとに設定監査の登録が2箇所あります。** Aでは配置テストの共有部品を残す必要があります。`test_fasthmr_recipe.py` と `test_gvhmr_input_from_stored_selection.py` が `test_trace_player_placement.py` から利用しています。配置評価READMEへのknowledgeの相対リンクは6件あり、Aではパス、Bではうち3件のV6節アンカーを実行版へ差し替える対象になります。A/BではV6品質監査と #3277 の固定採点、全案ではV5後段補正の再現に、記録された実行版を使います。 [設定監査](https://github.com/Motoki0705/tennis-lab/blob/9efe659fc6652fd8ceb5d45db043f2a41b26959b/src/utils/configuration/inventory.py#L979) · [テストと再現記録の一覧](https://github.com/Motoki0705/tennis-lab/issues/3544#issuecomment-7433730148)

### 進行中の案件への影響

| 進行中の案件 | A | B | C |
|---|---|---|---|
| #3491 / #3523 | 公開済みV6からの読込・統計の入口は使える。C14の旧V5/V6整合監査は固定版で再現 | Aと同じ | 公開済みV6の読込・統計とC14の監査入口を利用できる |
| #3476 | 固定7本の標準バッチと多視点経路は使える。配置だけを再生する診断が必要なら影響あり | 既存4カメラの配置診断を使える。V6固定採点が必要なら影響あり | 配置診断とV6固定採点を使える |
| #2492 / #2487 | 固定V1と共通疑似正解、FastHMR・ECPose・多視点の経路は使える。配置だけを再生する診断が必要なら影響あり | 同じ入力・経路と既存4カメラの配置診断を使える | 同じ入力・経路、配置診断とV6固定採点を使える |
| #2682 | 固定V3の読込と既存GVHMR＋配置を学習・比較の基準に使える。配置診断の再利用が必要なら影響あり | 固定V3と配置診断を使える。V3から配置再生用の入力を1本読み込めた | 固定V3の配置診断とV6固定採点を使える |

3単位の import を遮断した状態で、公開V6の固定マニフェストと69クリップの選手IDリンクを照合し、`clip_027` の球・選手配列235フレームを読み込みました。Bで残すAPIではV1・V3・V6の同クリップの保存配置を読み込めました。全案でソースのハッシュに基づく実行キーが変わるため、キー経由のキャッシュには合意済みの再計算方針を適用します。 [#3524 合意記録1](https://github.com/Motoki0705/tennis-lab/issues/3524#issuecomment-7433055006)

#3476・#2492／#2487・#2682 が配置診断や比較描画を次の評価で再利用するかは不明です。各Issueで採点・描画の実装が確定していません。実データ検証は保存済み入力と配置の読込までで、再配置・GPU再構成・候補案適用後のCIは未実施です。

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}