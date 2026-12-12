"""Task index and on-demand input examples for the parent CLI."""

from __future__ import annotations

import argparse
import textwrap
from collections.abc import Mapping

# The parser supplies the option syntax. This index describes the task and
# routes the parent to the matching part of the skill when it needs context.
TOPICS = (
    (
        "SKILL.md#担当と合意",
        "担当と合意",
        "inbox status register checking agreement-template agree wait-supplement summary assignments handoff receive-proposal basis-input basis-record basis-check basis-revoke agreement-ignore-comments",
    ),
    (
        "SKILL.md#分割と委任",
        "委任と統合",
        "create-child-template create-child delegate receive-worker configure-delegation stop resume",
    ),
    (
        "references/dispatch.md",
        "自律親",
        "workflow-report record-cancellation",
    ),
    (
        "SKILL.md#レビューと受入",
        "正式レビューとマージ",
        "review-request review-preflight review-inspect merge-knowledge merge-status merge-parked merge-hold merge-abandon merge-continue merge-rebind merge-confirm",
    ),
    (
        "SKILL.md#レビューと受入",
        "記録と終了",
        "notify acceptance-template release improvement improvement-propose improvement-decide improvement-extract improvement-expire project-setup project-sync",
    ),
    ("references/feedback.md", "親運用の改善点", "feedback feedback-rotate"),
    (
        "SKILL.md#レビューと受入",
        "照合と復旧",
        "reconcile verify-result note decide worker-diagnostics stop-worker cancel-worker-launch refresh-worker-plan record-worker-run record-worker-ended evidence evidence-close worker-log-status publish-worker-log decision-log-status retry-decision-capture publish-decision-log maintain-publications state-migrate",
    ),
    ("references/board.md", "親同士の掲示板", "board"),
    ("references/display.md", "Herdrの担当表示", "display"),
)

# Example suffixes follow the common prefix printed by the top-level help.
EXAMPLES = {
    "delegate": "delegate --child 1217\nIssue本文で起動する。続きは --resume --result-id ID --instruction-file FILE。調査への回答には --plan-action を加える。",
    "receive-worker": (
        "receive-worker --timeout 300\n"
        "対象指定を省くと、この担当のワーカー結果と全進行の親待ち・異議・完了を未受領のものから1件返す。\n"
        "--run-id RUN は一つの進行に絞り、進行中の指摘対応表（blockers_resolved）と"
        "PR取り下げ（pr_withdrawn）も受領する。\n"
        "--result-id ID は指定した結果を再確認する。自律親の休止は --park。"
    ),
    "cancel-worker-launch": "cancel-worker-launch --child 1217 --worker quality --run-dir RUN_DIR\n起動応答または障害調査で確認したrunを指定。ランナー消滅とrun dir不在が確認できる予約を取り消す。",
    "register": "register --summary 推論時間の短縮\n表示要約は全角12字以内。担当登録後は agree で実行根拠を記録する。",
    "handoff": (
        "handoff --accept --summary 推論時間の検証 --note-file handoff.md\n"
        "渡す親は --note-file、受ける親が --accept を使う。\n"
        "双方のメモ本文はGitHubの公開証拠用Issueに載る。"
        "セッションID・非公開のrunやworktreeのパス・秘密を除き、公開できる内容だけを書く。"
    ),
    "agree": "agree --spec -\nagreement-template で作った input を渡す。掲示板の回答を使う場合は human_confirmation に回答の原文を置き、改行して最終行を「出典 board:回答の投稿ID」にする。質問への回答では回答の投稿IDを指定する。",
    "create-child": "create-child --spec -\ncreate-child-template で作った input を渡す。",
    "configure-delegation": "configure-delegation --max-parallel-children 2 --reason-file capacity.md\n枠は担当ごとに数える。親全体の上限を数値またはallで指定し、変更理由を書く。",
    "record-worker-ended": "record-worker-ended --child 1217 --worker quality --delegation-id DELEGATION_ID --evidence-file ended.md\nstatusで対象IDを取得し、runnerと子孫の終了・回収を照合した根拠を書く。",
    "verify-result": "verify-result --child 1217 --evidence-file verified.md\n統合HEAD、受入条件、対応するテスト結果を書く。検証対象を一つに絞る場合は --pr PR を加える。\n子を閉じるPRがない調査・親の適用作業は、照合したコメントを --record-url URL で指定する。",
    "review-request": "review-request --prs 1250\nPR本文と対象HEADの受領済みワーカー結果を使う。重点は --instruction、依頼理由は --reason。再送時は既存runを返す。",
    "review-preflight": "review-preflight --issues 1217\n着手時の閉鎖予定Issueを照合する。PR作成後は --prs 1250 を指定する。記録専用は --operation merge-knowledge --evidence-file verified.json を追加する。",
    "merge-knowledge": (
        "merge-knowledge --prs 1250 --evidence-file verified.json --wait\n"
        '{"schema_version":1,"prs":[{"pr_number":1250,"head_sha":"0123456789abcdef0123456789abcdef01234567","acceptance":"verified","execution":"verified","summary":"指定した評価32件の出力を現HEADの実行証拠と照合した。"}]}\n'
        "実行を伴わない受入では execution を not_required にする。保存済みnoteは --evidence-ref SHA（またはURL）。\n"
        "PR本文は .agents/ops/review/README.md#記録専用prの実行証拠 を参照。"
    ),
    "merge-continue": (
        "merge-continue --run-id RUN --blocker-decisions decisions.json\n"
        '{"schema_version":1,"decisions":[{"pr":1250,"id":"B1","action":"withdraw","reason":"合意した契約では再現条件をサポートしないため。"}]}\n'
        "修正を求める場合は request_fix。親が修正を確認した場合は confirm_fix に完全な head_sha と "
        'verification（例 [{"status":"passed","summary":"対象HEADで再現テストに合格"}]）を加える。'
        "全指摘の取り下げ後に親が新しいHEADを確認する場合は confirm_head を使い、id を省く。\n"
        "障害復旧は --instruction-file FILE。レビュー再試行では --retry-review ROUND を加える。"
        "記録専用runのマージ送信前は merge-knowledge と同じ受入確認JSONを渡す。結果は receive-worker で受け取る。"
    ),
    "merge-hold": "merge-hold --run-id RUN --reason 確認する理由\n以降の自動修正起動とマージ送信を保留する。稼働中の旧controllerが保留に未対応の場合はエラーを返す。",
    "merge-abandon": "merge-abandon --run-id RUN --pr 1250 --reason 取り下げた理由\nGitHubで閉じた未マージPRのレビュー進行を終了し、未解決の指摘をPR取り下げとして記録する。",
    "merge-status": "merge-status --run-id RUN\nPRの段階・停止理由・review_usageを確認する。RUN省略時はこの親の最新run。",
    "merge-parked": "merge-parked\n親待ちのPR、停止理由、次に照合できる操作を保存stateから読む。--parent を省くとリポジトリ全体を読む。",
    "merge-rebind": "merge-rebind --run-id RUN --template\n返された input の理由などを記入し、案内された --spec - に渡す。再結合後は同じrunを続行する。",
    "merge-confirm": "merge-confirm --prs 1250 --wait\n切替前にマージ済みのPR、または親待ちのrunから手動マージしたPRのmerge commit・Issue終了を後確認する。",
    "notify": 'notify --spec notification.json\n共通項目は schema_version=1, key, kind, summary, evidence（証拠コメントURL配列）, resolves（board:質問IDまたは保存済みの質問keyの配列）, details。\n新しい質問は tl parent board question で登録する。\nkind別のdetails:\n  agreement: change, impact, answers（source, quoteの配列）\n  impact: result, decision, next_action, affected, achievements, remaining\n  completion: achievements, artifacts（https URL配列）, remaining。\n完了通知の例（証拠は同じ親の機械記録のURL、成果物はその実URLに置換）\n{"schema_version":1,"key":"completion","kind":"completion","summary":"合意範囲を検証した","evidence":["https://github.com/OWNER/REPO/issues/1234#issuecomment-5678"],"resolves":[],"details":{"achievements":["品質比較を完了"],"artifacts":["https://github.com/OWNER/REPO/pull/1250"],"remaining":[]}}',
    "stop": "stop --child 1217 --spec stop.json\nJSONの5項目は reason, facts, impact, resume_condition, next_action（すべて文章）。Issueと依存する作業を保留する。",
    "resume": "resume --child 1217 --spec resume.json\nreason, facts, impact, resume_condition, next_action に再開条件が満たされた根拠と次の操作を記す。",
    "stop-worker": "stop-worker --child 1217 --worker quality --spec stop.json\nspecの5項目は stop --help を参照。複数担当では指定した担当だけを止める。自律親の単独担当ではIssueと依存jobにも停止が及ぶ。",
    "release": "release --ended --spec finish.json\nacceptance-templateのinputを使う。全条件がmetなら、CLIが既存証拠とマージ結果から完了通知を公開し、受入と終了を保存する。公開の残件はpublication_exitに表示する。",
    "workflow-report": "workflow-report --spec report.json\n完了時の入力は acceptance-template を参照。休止時は schema_version=1, state=waiting, reason, resume_condition, evidence を指定。",
    "decide": "decide --spec decision.json\ninputsに観測結果ID、evaluationに判断、reasonに根拠。初回判断はbasisに要求・合意の固定参照が必要。後続操作に --decision-id を渡す。計画の書式は .agents/ops/decision_logs/README.ja.md の「親の判断を明示記録する」。",
    "project-sync": 'project-sync --event start --spec project.json --dry-run\n初期登録済みの子の例。プレビューの確認後は同じevent・specで --apply。\n{"schema_version":1,"items":[{"issue":1217,"stage":"作業中","wait_reason":"","next_action":"実装と品質比較を開始する"}]}',
    "record-cancellation": "record-cancellation --child 1217 --spec cancel.json\nJSONは schema_version=1, reason, handoff, evidence。",
    "improvement": "improvement --purpose 結果の発見を早める --evidence 検証結果の探索に毎回3操作 --scope 結果の表示\n返されたkeyで提案時に詳細化する（improvement --key KEY --spec idea.json）。詳細specはschema_version=1。purpose, observation, evidence, judgment, scope, out_of_scope, behavior, stop_conditions, unknowns, expected_effect は文章。acceptanceとunmet_acceptanceは配列。",
    "improvement-decide": 'improvement-decide --candidate I-1216-result-access --action approve --spec decision.json\n{"schema_version":1,"request_key":"decision-1","revision":1,"previous_decision":null,"human_confirmation":{"quote":"元発言","source":"出典"},"reason":"判断の根拠"}\n複数候補ではrevisionとprevious_decisionを候補ID別のcandidatesオブジェクトにまとめる。',
    "improvement-extract": "improvement-extract --candidates I-1216-result-access\n人間が取り出しを指示した承認済み候補を、新しい親Issueにまとめる。",
    "feedback": "feedback periods\n  feedback list --issue 1200\n  feedback add --snapshot SNAPSHOT --spec -\n  feedback empathize --issue 1200 --item 3456 --spec -\n  feedback take --issue 1200 --items 3456,7890\n書き込みでは共通引数 --parent に担当中の親番号を指定する。入力JSONは .agents/ops/parent/README.md の「親運用フィードバック」を参照。",
    "feedback-rotate": "feedback-rotate --dry-run\n共通引数 --repo で対象リポジトリを指定できる。",
}


DESCRIPTIONS = {
    "inbox": "ワーカー結果、レビューの判断待ち、人間の回答、残件を表示する。",
    "agreement-template": "現在のIssueを読み、合意の入力を組み立てる。",
    "create-child-template": "直属の先行子を照合し、子Issue作成の入力を組み立てる。",
    "acceptance-template": "現在の終了・マージ証拠を照合し、受入判定の入力を組み立てる。",
    "status": "現在の担当・実行根拠・launch_plan・受入条件・未公開ログを読み取る。",
    "checking": "要件を確認中と記録する。既存の合意は維持する。",
    "wait-supplement": "対象Issueの補足workflowを待ち、確定状態を読み取る。",
    "summary": "現在のセッションの表示要約を更新する。--parent を指定すると、その親の所有も照合する。",
    "assignments": "現在のセッションの全担当と phase、最後の担当操作時刻を表示する。--parent は省略する。",
    "receive-proposal": "採用レポートの提案を現在の親へ結び付ける。",
    "basis-input": "自律着手の判断に使うIssue、依存、合意の入力を取得する。basis-recordのinputsとそのハッシュには応答のruntimeを含めない。",
    "basis-record": "dispatcherの自律着手判断と入力を保存する。",
    "basis-check": "保存した根拠と現在の入力を予約直前に照合する。",
    "basis-revoke": "親全体の実行根拠の取消しを記録する。",
    "agreement-ignore-comments": "確認済みのコメント分類を明示記録する。",
    "configure-delegation": "この親の並列予約枠を変更する。補助担当も各1枠を使う。",
    "review-inspect": "対象PRの正式レビュー候補、レビュー時と現在のHEAD、指摘、修正履歴を読み取る。",
    "note": "自由文の判断根拠を証拠用Issueへ保存する。",
    "decide": "観測結果に親の判断と次の操作を結び付け、判断IDを返す。",
    "improvement-propose": "この親の記録済み候補を一つの改善提案Issueに掲載する。",
    "improvement-expire": "期限が過ぎた未取り出し提案を整理する。--dry-run で対象を確認する。",
    "feedback": "親運用の集約Issueを読み取り、観測・共感・取り組み先を記録する。書き込みには担当中の --parent が必要。",
    "feedback-rotate": "3日周期の集約Issueを生成し、期限が過ぎた集約Issueを閉じる。--parent は省略する。",
    "project-setup": "Projectの構成変更をプレビューする。--apply で適用する。",
    "project-sync": "指定した節目のProject変更をプレビューする。--apply で適用する。",
    "reconcile": "既存PR・委任予約・依存を照合する。--repair-progress は進捗概要を修復する。",
    "refresh-worker-plan": "引継ぎ後の担当と保存済みワーカー計画を照合する。",
    "record-worker-run": "既存の共通runner記録を、現在の手動委任へ登録する。--existing-pr PR を指定すると、未登録の作成workerをPRと照合して記録する。",
    "record-worker-ended": "確認済みの終了証拠を委任IDへ結び付けて枠を解放する。",
    "evidence": "この親の機械証拠の保存先を照合する。--create で不足時に作成する。",
    "evidence-close": "クローズ済みの親に紐付く証拠用Issueを照合する。--apply で閉じる。--parent を省くとリポジトリ全体を照合する。",
    "worker-log-status": "ワーカーのターン単位の公開状況を読み取る。",
    "publish-worker-log": "保存済みの委任・ターンから公開を続ける。--dry-run で変更前に確認する。",
    "maintain-publications": "定期サービスが保存済みの監査記録の公開を再試行する。",
    "decision-log-status": "親の判断ログの捕捉・公開状況を確認する。",
    "retry-decision-capture": "捕捉に失敗した既存記録を再取得する。",
    "publish-decision-log": "判断ログの公開を --dry-run で確認し、同じ対象を公開する。",
    "state-migrate": "旧registryを退避し、担当・委任・レビュー履歴を保持して移行する。",
}


def configure(
    root: argparse.ArgumentParser, commands: Mapping[str, argparse.ArgumentParser]
) -> None:
    lines = [
        "実行例  tl parent --parent 1216 inbox",
        "応答の next_actions に操作の目的とコマンドを表示する。",
        "--spec / --*-file の入力は1つだけ - で標準入力から読める。",
        "board / display は共通引数を付けず、操作名の後へ掲示板・表示の引数を渡す（例 tl parent board inbox --unread）。",
        "引数・出力・終了コードは各CLIと同じ。操作の説明は tl parent board --help / tl parent display --help。",
        "improvement-expireの日次timerは撤去済みで、手動で実行する。.agents/ops/parent/README.md「改善提案の期限」参照。",
        "",
    ]
    for reference, title, names in TOPICS:
        lines.append(
            textwrap.fill(
                names,
                width=86,
                initial_indent=f"{title}  ",
                subsequent_indent="    ",
                break_on_hyphens=False,
            )
        )
        for name in names.split():
            command = commands[name]
            command.formatter_class = argparse.RawDescriptionHelpFormatter
            command.description = DESCRIPTIONS.get(name, title)
            path = f".agents/skills/parent-session/{reference}"
            example = EXAMPLES.get(name)
            command.epilog = (
                f"使用例（--parent などの共通引数の後）\n  {example}\n\n"
                if example
                else ""
            ) + f"判断の要点  {path}"
            if any(
                a.dest == "spec" or a.dest.endswith("_file") for a in command._actions
            ):
                command.epilog += "\n--spec / --*-file は1つだけ - で標準入力にできる。"
    root.epilog = "\n".join(lines)
