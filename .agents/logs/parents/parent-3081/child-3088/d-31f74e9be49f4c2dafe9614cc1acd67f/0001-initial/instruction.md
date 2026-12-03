# #3088 Driveの配置規約（調査ターン）

担当: #3088。このターンは調査と提案だけを行う。Drive上のファイルの移動・コピー・削除・書き込みはしない（読み取り専用の inventory・ls・size・hash の取得はよい）。repo のファイルも変えない。既存配置の移動は、親が人間に計画を見せて確認を得てから、次のターンで行う。

調べて報告すること:

1. **棚卸し**: tennis-drive skill の手順で、`gdrive:tennis_lab` 全体（少なくとも `data/`・`ckpt/`・`outputs/`・`staging/`・`synthetic_data_generation/`・`colab-*`）の構成とサイズを取得する。inventory の結果はWSLの非公開の作業場所に保存し、そのパスを報告する。
2. **食い違いの一覧**: 同じ内容の別パス、版違い、使われていないと見られるもの、repo のコード・設定・README が参照するパスとDrive上の実際の配置の食い違い。参照側は DATA・CHECKPOINT・EXTERNAL_ASSET・OUTPUT・ARTIFACT の各root（`src/tasks/OUTPUTS.md`）、`docs/installation/README.ja.md` の必要資産、tennis-colab の運用記録の規約、学習 runner の `run.artifact_store`。
3. **配置規約の案**: 種別（データセット、学習済み重み、外部アセット、実験成果物、運用記録）ごとに、置き場所・命名・版・manifest（SHA-256）の決め方。ローカルの各rootとDriveのパスの対応を一意にする。meiji-ia の運用記録は `operations/meiji-ia/` に置く想定（空のフォルダがある）。tennis-drive の storage-policy（正本）をどう直すかも書く。
4. **移行計画**: 規約に合わない既存配置について、移動元→移動先、サイズ、影響する参照（コード・Colab・他の実験）、削除候補（人間の明示の指示がない限り削除しない）を表にする。
5. **E2Eの入力**: Tennis Scene 標準パイプラインの重み・外部アセット、Meiji-4cam の対象クリップ（1クリップ。候補と選んだ理由）、小規模学習（GPU 30分未満）のデータの、現在の場所と規約上の置き場所。

報告の置き場所: 要点を #3088 にコメントし、最終メッセージに、人間が確認すべき判断（規約の選択肢、移動・削除の候補）を短くまとめて返す。

## meiji-ia 共通の前提（親 #3081）

詳細設計は所有者だけが読める文書にあるため、要点をここに書く。親 #3081 の本文（全体方針・合意事項・未決事項）も読むこと。

- **接続**: WSLから `ssh -o BatchMode=yes meiji-ia`（`[local path]` の別名、鍵認証）。ログインシェルは csh なので、複数行の処理は `ssh meiji-ia 'bash -s' <<'EOF' … EOF` で流す。学外からはWindowsのVPN（人間が多要素認証）が必要。接続がタイムアウトする・名前解決できない場合は再試行を繰り返さず、VPNの再接続が必要として `needs_parent` で返す。
- **サーバー**: RHEL 8.10、A100 80GB ×1、ドライバー 570.195.03（CUDA 12.8 まで）、`[local path]`、システムの Python は 3.6 のみ、sudo なし、environment modules・Apptainer なし。`docker` は podman の互換コマンドで、rootless は subuid 未登録のため動かない。LSF 10.1 の `gpu` キュー（ホストあたり1ジョブ）。40コア、メモリ376GB。
- **容量**: ホームは上限1GB（空き約440MB）。環境・キャッシュ・データをホームに置かない。`[local path]`（NFS、27TB）は予告なく消えることがある一時領域。作業ルートは `[local path]`。その下を `checkout/`・`venv/`・`data/`・`runs/`・`opt/`（ツール類）・`cache/` に分ける（詳細設計）。ローカルの `[local path]` は約550GB空き。
- **大学の規則**（2026-12-01、人間が大学に確認）: LSF経由は必須ではない。GPUの占有期間に指定はない（当面は無制限と仮定）。bsub でGPUを排他確保してよい。ストレージ容量に制限はない。外部への転送・SSHでの自動接続などは、ある程度自由に使ってよい。
- **GPUの使い方**: GPUを使う処理は必ず `bsub -q gpu -gpu "num=1:mode=exclusive_process:j_exclusive=yes"` のジョブで行う。ログインしたサーバー上で直接GPUを使わない（`nvidia-smi` の照会は可）。投入前に `nvidia-smi` で他人の使用を確認し、使われていれば割り込まない。GPUジョブは短く区切る（別の子も同じキューを使う）。
- **Drive**: サーバー専用の rclone 設定がサーバーの `[local path]` にある（remote `gdrive:`、プロジェクトの root は `gdrive:tennis_lab`）。この設定の中身を表示・複製・ログ出力しない。issue・PR・ログに token を残さない。サーバーには rclone が入っていない。使うときは公式バイナリを `https://downloads.rclone.org/<版>[local path]` から取得し、同じ場所の `SHA256SUMS` で照合する。WSL側は既存の tennis-drive skill（`.agents/skills/tennis-drive/`）を使う。
- **公開repo**: issue・PR・コード・コメントに、大学のアカウントID・ユーザー名・サーバーのホスト名とIP・セキュリティ上の弱点（権限設定の不備など）を書かない。`meiji-ia`、`$USER`、`<user>` で表す。
- **人間との連絡**: 人間への質問・依頼は親が行う。必要なら理由と選択肢を最終メッセージに書き、`needs_parent` で返す。
