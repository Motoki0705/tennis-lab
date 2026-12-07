---
title: レビュー進行とワーカー待機が同時に動き、台帳の競合で親CLIが終了値2を返した事例
summary: レビュー進行が台帳の競合で終了値2になった事例。適用された範囲を確かめてから同じ入力で復帰した。
applies_to: all
source: '2026-12-03 の #3259。レビュー進行のcontrollerとワーカーの監視が動く状態で発生した。'
created: 2026-12-03
last_verified: 2026-12-07
evidence: '#3259の発生記録と、GitHub取得中の台帳変更を検出する処理を参照する。'
citations:
- path: .agents/ops/native/tl-registry/src/main.rs
  symbol: parent registry changed during GitHub retrieval
- path: .agents/ops/parent/state.py
  symbol: rows.refresh(self._focus)
---

GitHubから取得している間に同じ親の台帳が更新されると、取得前の状態を使った書き込みが止まる。#3259ではレビュー進行で3回（うち2回は連続）、当時のワーカー起動で2回発生し、適用範囲を照合して復帰した。
