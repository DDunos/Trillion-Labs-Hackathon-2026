# Copyright 2026 Trillion Labs
# SPDX-License-Identifier: Apache-2.0
#
# New file in the GravityOCR self-speculative decoding patch for SGLang
# (sgl-project/sglang @ 1519acf37c23f2189adb93f57ca9cd2db1bebf18, tag v0.5.10; Apache-2.0).
# Design notes: https://github.com/trillion-labs/GravityOCR
#
# Portions Copyright 2023-2024 SGLang Team, licensed under the Apache License, Version 2.0 (the notice of
# sglang/srt/models/glm_ocr.py): GlmVitGraphRunner._body is adapted from GlmOcrVisionModel.forward in that file
# (SGLang v0.5.10).
"""Exact-M CUDA graphs for the GLM-OCR ViT (GlmOcrVisionModel). Off unless SS_GLM_VIT_GRAPH_MAXM > 0; the GravityOCR
launchers set it to 2048 under FAST=1, their default.

Settings, parsed strictly by vit_graph_settings() (a malformed value stops the server at startup with a ValueError that
names the variable) and printed once when GLM-OCR loads ("[ss-vit-graph] settings: ..."):
  SS_GLM_VIT_GRAPH_MAXM   largest patch count per image that gets a graph: decimal digits only; unset, empty or 0 = off;
                          rounded down to a multiple of 4 (the settings line says so); at most 2x the ViT's rotary table
                          (16384 for GLM-OCR: the largest graph is captured with the grid (1, 2, MAXM / 2)).
  SS_GLM_VIT_EAGER_LIST   1 (default) or 0: how calls without a graph run (below).
  SS_GLM_VIT_GRAPH_CHECK  1 (default) or 0: the startup self-check (below).
  Empty counts as unset; anything else (e.g. "2k", " 8", "-4", "true") is an error.

Why: a GLM crop's ViT call is hundreds of eager launches plus a per-block cu_seqlens H2D copy and a per-block
`.max().item()` sync (FA3), so its host time is many times its GPU time.

What (all in this file; wired in by models/glm_ocr.py and the list dispatch in layers/attention/vision.py):
  * capture at the end of GlmOcrForConditionalGeneration.load_weights (setup()), under no_grad (see capture() for why not
    inference_mode), with the default dtype set to float32 (the serving context; load_weights runs inside
    set_default_torch_dtype(bf16)): every M = 4k <= MAXM (every patch count reachable with even h and w), largest first,
    into ONE shared pool. Static inputs are [:M] views of max-size buffers (pixel rows, cos, sin) plus a per-graph
    cu_seqlens = [0, M]. A graph is keyed on M alone: the only (h, w)-dependent tensors are cos / sin, which are graph inputs.
  * a capture failure (out of memory, a CUDA or capture error) is not fatal: setup() releases every graph captured so far,
    the static buffers and the pool, prints "[ss-vit-graph] OFF: capture failed (...)", and the model keeps its original
    eager forward. Only when the CUDA context itself is unusable afterwards is the original error raised.
  * replay only for one image with t == 1, M captured, x has M rows (FA3 backend and no DP encoder are checked at capture).
    The output is cloned right after the replay (graphs share one pool, so a later replay can overwrite it).
  * everything else (M > MAXM, several images, t > 1) runs the eager path with cu_seqlens passed once as the FA3 list
    [cu_gpu, max_seqlen] (no per-block H2D copy and no per-block .item() sync). SS_GLM_VIT_EAGER_LIST=0 keeps the
    original eager forward for those calls instead.
  * one caller thread: run() serves the thread that built the runner (see run()); a call from any other thread takes the
    original eager forward, which shares nothing with the graphs.
  * self-check (SS_GLM_VIT_GRAPH_CHECK=1): every M right after its capture (seeded random input, replay vs the ORIGINAL
    eager forward, torch.equal), then all M again in shuffled order after all captures, plus a few grids that differ from
    the capture grid and a few eager-list fallback shapes. A mismatching M is dropped (-> eager); a mismatching eager-list
    shape turns the eager-list fallback off.
  * startup lines "[ss-vit-graph] ..." (settings; graph count, seconds, GB, dropped M) and a usage line after the 1st,
    10th, 100th and every 1000th call.
"""
import os
import random
import re
import threading
import time
import traceback
from typing import Dict, List, Mapping, NamedTuple, Optional, Tuple

import torch

MAXM_VAR = "SS_GLM_VIT_GRAPH_MAXM"
# ---- hackathon (x30): FA3 가 없는 GPU(L40S, sm_89)에서도 ViT CUDA 그래프를 쓰기 위한 스위치 -------------------
#   SS_GLM_VIT_SDPA=1 : ViT 어텐션 백엔드가 FA3 가 아니면(L40S 는 VisionTritonAttention) 각 블록의 백엔드를
#                       "한 시퀀스 전용 SDPA" 래퍼로 감싼 뒤 그래프를 캡처한다. 크롭 1장 = 시퀀스 1개 = 마스크 없는
#                       전체 어텐션이라 torch 의 scaled_dot_product_attention 한 번이면 된다 (호스트 동기화, H2D 복사 없음).
#                       그 밖의 호출(여러 이미지, 텐서 cu_seqlens)은 원래 백엔드로 넘긴다.
#   SS_GLM_VIT_TIME=1 : ViT 호출 시간을 잰다(호출 전후 cuda.synchronize). 그래프가 꺼져 있어도 러너를 설치해서
#                       원본 eager 경로의 시간을 잴 수 있다. 측정용이며 약간의 오버헤드가 있다.
_SS_SDPA = os.environ.get("SS_GLM_VIT_SDPA", "0") == "1"
_SS_TIME = os.environ.get("SS_GLM_VIT_TIME", "0") == "1"
# ---- hackathon (x150): 프리필 배치 안의 이미지들을 ViT 한 번에 묶어 돌린다 ---------------------------------------
#   배경(x140 측정): ViT 는 요청마다 따로 호출된다. 호출당 약 2.3ms + 패치당 4.6us 라서 402회 호출의 고정비가 약 0.9초.
#   SS_VIT_BATCH=1        : 한 프리필 배치에서 ViT 가 필요한 이미지를 모아 한 번의 eager 호출로 계산한다(SS_GLM_VIT_SDPA=1 필요).
#                           토큰별 연산(정규화, MLP, 패치 임베딩, 2x2 병합)은 이어 붙인 채로 그대로 돌고, 어텐션만
#                           이미지별로 분리한다: 길이가 비슷한 이미지끼리 묶어 패딩 + 키 마스크로 SDPA 한 번.
#   SS_VIT_BATCH_MIN=3    : 모인 이미지가 이 수보다 적으면 원래 경로(이미지별 그래프 재생)로 둔다.
#   SS_VIT_BATCH_MAXTOK=12288 : 한 번의 ViT 호출에 넣는 패치 수 상한. 넘으면 여러 번으로 나눈다.
#   SS_VIT_BATCH_RATIO=1.5: 한 묶음 안에서 (가장 긴 길이 / 가장 짧은 길이) 상한. 크면 묶음 수(커널 수)가 줄고 패딩 낭비가 는다.
_SS_VB = os.environ.get("SS_VIT_BATCH", "0") == "1"
_SS_VB_MIN = int(os.environ.get("SS_VIT_BATCH_MIN", "3") or 3)
_SS_VB_MAXTOK = int(os.environ.get("SS_VIT_BATCH_MAXTOK", "12288") or 12288)
_SS_VB_RATIO = float(os.environ.get("SS_VIT_BATCH_RATIO", "1.5") or 1.5)


#   SS_SCHED_PROF=1|2 : 스케줄러 루프의 단계별 누적 시간을 100 배치마다 출력한다 ("[ss-prof] ...").
#                       2 는 run_batch 끝에서 cuda.synchronize 를 해서 GPU 시간을 run_batch 에 귀속시킨다(측정용, 약간 느려짐).
_SS_PROF = int(os.environ.get("SS_SCHED_PROF", "0") or 0)
_SS_PF_ASYNC = os.environ.get("SS_PF_ASYNC", "0") == "1"   # see managers/mm_utils.py


def _install_sched_prof():
    """스케줄러 프로세스에서 한 번 호출. Scheduler 의 루프 메서드를 감싸 누적 시간을 잰다."""
    import collections
    import sys

    mod = sys.modules.get("sglang.srt.managers.scheduler")
    S = getattr(mod, "Scheduler", None) if mod is not None else None
    if S is None or getattr(mod, "_ss_prof_installed", False):
        return
    mod._ss_prof_installed = True
    acc, cnt, extra = collections.defaultdict(float), collections.defaultdict(int), collections.defaultdict(int)
    st = {"n": 0, "t": time.perf_counter()}

    def report():
        now = time.perf_counter()
        parts = []
        for k in sorted(acc, key=lambda k: -acc[k]):
            more = f", bs {extra[k] / cnt[k]:.1f}" if extra.get(k) else ""
            parts.append(f"{k}={acc[k]:.2f}s({cnt[k]}x, {acc[k] / max(cnt[k], 1) * 1e3:.1f}ms{more})")
        _pp(f"batches={st['n']} interval={now - st['t']:.2f}s | " + " ".join(parts))
        acc.clear(); cnt.clear(); extra.clear()
        st["t"] = now

    def wrap(owner, name, key_fn=None, is_static=False):
        orig = getattr(owner, name, None)
        if orig is None:
            _pp(f"skip {name}: not found")
            return

        def w(*a, **k):
            t = time.perf_counter()
            try:
                out = orig(*a, **k)
                if _SS_PROF >= 2 and name == "run_batch":
                    torch.cuda.synchronize()
                return out
            finally:
                key = name
                if key_fn is not None:
                    try:
                        key, n_extra = key_fn(a)
                        extra[key] += n_extra
                    except Exception:
                        key = name
                acc[key] += time.perf_counter() - t
                cnt[key] += 1
                if name == "process_batch_result":
                    st["n"] += 1
                    if st["n"] % 100 == 0:
                        report()

        setattr(owner, name, staticmethod(w) if is_static else w)

    def run_key(a):
        batch = a[1]
        mode = "prefill" if batch.forward_mode.is_extend() else "decode"
        return f"run_batch[{mode}]", len(batch.reqs)

    # 요청 도착 곡선: 스케줄러가 요청을 받은 시각을 묶음(1초 넘게 조용하면 새 묶음)의 첫 요청 기준으로 50건마다 찍는다.
    # 마지막 요청이 언제 도착하는지 보면 병목이 앞단(HTTP, 전처리)인지 뒷단(스케줄러, GPU)인지 갈린다.
    arr = {"t0": 0.0, "last": 0.0, "n": 0}
    orig_hgr = getattr(S, "handle_generate_request", None)
    if orig_hgr is not None:
        def hgr(self, *a, **k):
            now = time.perf_counter()
            if now - arr["last"] > 1.0:
                arr["t0"], arr["n"] = now, 0
            arr["last"] = now
            arr["n"] += 1
            if arr["n"] % 50 == 0:
                try:
                    extra_s = f" waiting={len(self.waiting_queue)} running={len(self.running_batch.reqs)}"
                except Exception:
                    extra_s = ""
                print(f"[ss-arr] n={arr['n']} t={now - arr['t0']:.2f}s{extra_s}", flush=True)
            return orig_hgr(self, *a, **k)
        S.handle_generate_request = hgr

    for name in ("recv_requests", "process_input_requests", "get_next_batch_to_run", "process_batch_result"):
        wrap(S, name)
    wrap(S, "run_batch", key_fn=run_key)
    sb = sys.modules.get("sglang.srt.managers.schedule_batch")
    mi = getattr(sb, "MultimodalInputs", None) if sb is not None else None
    if mi is not None:
        wrap(mi, "from_processor_output", key_fn=lambda a: ("  (mm hash: from_processor_output)", 0), is_static=True)
    _pp(f"installed (level {_SS_PROF}); a line every 100 batches")


def _pp(msg: str) -> None:
    print(f"[ss-prof] {msg}", flush=True)


#   SS_PREFILL_MIN=N     : 대기 중인 새 요청이 N 개 미만이면 prefill 을 미루고 디코드 라운드를 먼저 돈다 (기본 0 = 끔).
#                          요청이 한두 개씩 도착할 때마다 작은 prefill 배치를 돌리는 대신, 모아서 큰 배치로 한 번에 처리한다.
#                          prefill 은 CUDA 그래프 없이 도는 eager forward 라서 배치마다 고정 호스트 비용이 든다.
#   SS_PREFILL_MAXSKIP=K : 연속으로 K 번 미뤘으면 개수와 상관없이 prefill 한다 (기본 4). 꼬리에서 요청이 굶지 않게 한다.
_SS_PF_MIN = int(os.environ.get("SS_PREFILL_MIN", "0") or 0)
_SS_PF_MAXSKIP = int(os.environ.get("SS_PREFILL_MAXSKIP", "4") or 4)


def _install_prefill_gate():
    import sys

    mod = sys.modules.get("sglang.srt.managers.scheduler")
    S = getattr(mod, "Scheduler", None) if mod is not None else None
    if S is None or getattr(mod, "_ss_gate_installed", False):
        return
    orig = getattr(S, "get_new_batch_prefill", None)
    if orig is None:
        print("[ss-gate] skip: Scheduler.get_new_batch_prefill not found", flush=True)
        return
    mod._ss_gate_installed = True
    st = {"skips": 0, "n_skip": 0, "n_run": 0, "n_req": 0}

    def gated(self):
        try:
            nwait = len(self.waiting_queue)
            rb = self.running_batch
            running = 0 if rb is None else len(rb.reqs)
            chunked = getattr(self, "chunked_req", None) is not None
        except Exception:
            return orig(self)
        # 이번에 실제로 받아들일 수 있는 수 = min(대기 수, 빈 자리). 열린 루프에서는 대기열이 항상 길어서
        # 배치 크기를 정하는 것은 빈 자리(끝난 요청 수)다. 빈 자리가 MIN 개 쌓일 때까지 디코드만 돈다.
        try:
            free = int(self.max_running_requests) - running
        except Exception:
            free = nwait
        admit = min(nwait, free)
        if nwait > 0 and admit < _SS_PF_MIN and running > 0 and not chunked and st["skips"] < _SS_PF_MAXSKIP:
            st["skips"] += 1
            st["n_skip"] += 1
            return None
        st["skips"] = 0
        ret = orig(self)
        if ret is not None:
            st["n_run"] += 1
            st["n_req"] += len(ret.reqs)
            if st["n_run"] % 20 == 0:
                print(f"[ss-gate] prefill batches={st['n_run']} avg bs={st['n_req'] / st['n_run']:.1f} "
                      f"delayed passes={st['n_skip']}", flush=True)
        return ret

    S.get_new_batch_prefill = gated
    print(f"[ss-gate] installed: min={_SS_PF_MIN} maxskip={_SS_PF_MAXSKIP}", flush=True)


class _SsBatchPlan:
    """여러 이미지를 이어 붙여 한 번에 돌릴 때, 어텐션만 이미지별로 분리하기 위한 색인. ViT 호출당 한 번 만들고 24개 블록이 같이 쓴다.

    lens: 이미지별 패치 수(이어 붙인 순서). 길이순으로 정렬해 (최장 / 최단) <= ratio 인 것끼리 묶는다.
      * 이미지 1장짜리 묶음: 그 구간만 잘라 마스크 없는 SDPA (한 장 경로와 같은 커널).
      * 여러 장 묶음: [B, L] 로 모으고(패딩 자리는 그 이미지의 첫 토큰을 가리킨다) 키 마스크 [B,1,1,L] 로 패딩 키를 가린다.
        길이가 모두 같으면 마스크 없이 돈다. 결과는 유효 자리만 원래 위치로 되돌린다.
    색인은 호스트에서 만들어 한 번에 올린다(블록 안에서는 동기화가 없다)."""

    def __init__(self, lens, device, ratio=1.5):
        import numpy as np

        lens = [int(n) for n in lens]
        offs = [0]
        for n in lens:
            offs.append(offs[-1] + n)
        self.total = offs[-1]
        order = sorted(range(len(lens)), key=lambda i: lens[i])
        groups, cur = [], [order[0]]
        for i in order[1:]:
            if lens[i] <= lens[cur[0]] * ratio:
                cur.append(i)
            else:
                groups.append(cur)
                cur = [i]
        groups.append(cur)
        self.ops = []           # ("one", start, end) | ("grp", B, L, gather[B*L], mask|None, pad_pos|None, flat_pos)
        self.n_groups = len(groups)
        self.pad_tokens = 0
        for g in groups:
            if len(g) == 1:
                i = g[0]
                self.ops.append(("one", offs[i], offs[i + 1]))
                continue
            B, L = len(g), max(lens[i] for i in g)
            gather = np.empty((B, L), dtype=np.int64)
            valid = np.zeros((B, L), dtype=bool)
            for r, i in enumerate(g):
                n = lens[i]
                gather[r, :n] = np.arange(offs[i], offs[i] + n)
                gather[r, n:] = offs[i]
                valid[r, :n] = True
            same = bool(valid.all())
            self.pad_tokens += int(B * L - valid.sum())
            flat_pos = torch.from_numpy(gather[valid]).to(device)                 # 유효 자리의 원래 위치 (행 우선)
            gather_t = torch.from_numpy(gather.reshape(-1)).to(device)
            mask = None if same else torch.from_numpy(valid).to(device).view(B, 1, 1, L)
            pad_pos = None if same else torch.from_numpy(np.flatnonzero(valid.reshape(-1))).to(device)
            self.ops.append(("grp", B, L, gather_t, mask, pad_pos, flat_pos))

    def attend(self, q, k, v):
        sdpa = torch.nn.functional.scaled_dot_product_attention
        out = torch.empty_like(q)
        H, D = q.shape[1], q.shape[2]
        for op in self.ops:
            if op[0] == "one":
                _, a, e = op
                o = sdpa(q[a:e].transpose(0, 1).unsqueeze(0), k[a:e].transpose(0, 1).unsqueeze(0),
                         v[a:e].transpose(0, 1).unsqueeze(0))
                out[a:e] = o.squeeze(0).transpose(0, 1)
                continue
            _, B, L, gather, mask, pad_pos, flat_pos = op
            qg = q.index_select(0, gather).view(B, L, H, D).transpose(1, 2)
            kg = k.index_select(0, gather).view(B, L, H, D).transpose(1, 2)
            vg = v.index_select(0, gather).view(B, L, H, D).transpose(1, 2)
            o = sdpa(qg, kg, vg, attn_mask=mask).transpose(1, 2).reshape(B * L, H, D)
            if pad_pos is not None:
                o = o.index_select(0, pad_pos)
            out.index_copy_(0, flat_pos, o)
        return out


class _SsOneSeqSdpa(torch.nn.Module):
    """VisionAttention.qkv_backend 자리에 들어간다. q/k/v: [tokens, heads, head_dim]."""

    def __init__(self, orig):
        super().__init__()
        self.orig = orig

    def forward(self, q, k, v, cu_seqlens=None, bsz=None, seq_len=None, **kwargs):
        if isinstance(cu_seqlens, list):
            if int(cu_seqlens[1]) == q.shape[0]:            # [cu_gpu, max_seqlen]: 시퀀스 하나가 전부를 덮는다
                out = torch.nn.functional.scaled_dot_product_attention(
                    q.transpose(0, 1).unsqueeze(0), k.transpose(0, 1).unsqueeze(0), v.transpose(0, 1).unsqueeze(0)
                )
                return out.squeeze(0).transpose(0, 1).contiguous()
            if len(cu_seqlens) > 2 and cu_seqlens[2] is not None and cu_seqlens[2].total == q.shape[0]:
                return cu_seqlens[2].attend(q, k, v)        # [cu_gpu, max_seqlen, plan]: 여러 이미지 묶음 (SS_VIT_BATCH)
            cu_seqlens = cu_seqlens[0]                      # 여러 시퀀스: 원래 백엔드(텐서 형식)로
        return self.orig.forward(q=q, k=k, v=v, cu_seqlens=cu_seqlens, bsz=bsz, seq_len=seq_len, **kwargs)


def _install_vit_batching(runner) -> bool:
    """mm_utils._get_chunked_prefill_embedding 을 감싼다: 프리필 배치에서 ViT 가 필요한 이미지를 먼저 모아 한 번(또는 패치 상한
    단위로 몇 번)에 계산해 두고, 원래 함수에는 "이미 계산된 값이 있으면 그걸 돌려주는" 임베딩 함수를 넘긴다. 어떤 이미지를
    인코딩할지, 캐시, 청크 자르기는 전부 원래 코드가 그대로 한다. 준비 단계에서 무엇이든 어긋나면 원래 경로로 돈다."""
    import sys

    mm = sys.modules.get("sglang.srt.managers.mm_utils")
    if mm is None or getattr(mm, "_ss_vb_installed", False):
        return mm is not None
    orig = getattr(mm, "_get_chunked_prefill_embedding", None)
    if orig is None:
        _p("BATCH OFF: mm_utils._get_chunked_prefill_embedding not found")
        return False
    st = {"calls": 0, "imgs": 0, "vit_calls": 0, "skipped": 0, "errs": 0}

    def precompute(data_embedding_func, embedding_items, items_size, prefix_length, extend_length, items_offset_list, device):
        if getattr(data_embedding_func, "__name__", "") != "get_image_feature":
            return None
        cand = []
        for i in range(min(len(items_size) - 1, len(prefix_length))):
            if items_size[i] == items_size[i + 1]:
                continue
            its = embedding_items[items_size[i]: items_size[i + 1]]
            offs = items_offset_list[i]
            if offs is None or all(e < prefix_length[i] for _, e in offs):
                continue
            if not all(len(it.offsets) == 1 for it in its):
                continue
            ext = extend_length[i] if i < len(extend_length) else 0
            if ext <= 0:
                continue
            cs, ce = prefix_length[i], prefix_length[i] + ext
            for it, (a, e) in zip(its, offs):
                if not (e >= cs and a < ce):
                    continue
                g = getattr(it, "image_grid_thw", None)
                f = getattr(it, "feature", None)
                if g is None or not isinstance(f, torch.Tensor) or f.dim() != 2 or g.shape[0] != 1:
                    continue
                if mm.embedding_cache.get_single(it.hash) is not None:
                    continue
                t, h, w = (int(x) for x in g[0].tolist())
                M = t * h * w
                if M != f.shape[0] or M // 4 != e - a + 1:
                    continue
                cand.append((it, M, e - a + 1))
        if len(cand) < _SS_VB_MIN:
            st["skipped"] += 1
            return None
        chunks, cur, tok = [], [], 0
        for c in cand:
            if cur and tok + c[1] > _SS_VB_MAXTOK:
                chunks.append(cur)
                cur, tok = [], 0
            cur.append(c)
            tok += c[1]
        chunks.append(cur)
        pre = {}
        for ch in chunks:
            if len(ch) < 2:
                continue
            items = [c[0] for c in ch]
            mm._move_items_to_device(items, device)
            emb = data_embedding_func(items)
            emb = emb.reshape(-1, emb.shape[-1])
            counts = [c[2] for c in ch]
            if emb.shape[0] != sum(counts):
                raise RuntimeError(f"batched ViT returned {emb.shape[0]} tokens, expected {sum(counts)}")
            for it, e in zip(items, torch.split(emb, counts, dim=0)):
                pre[id(it)] = e
            st["vit_calls"] += 1
            st["imgs"] += len(items)
        return pre or None

    def batched(data_embedding_func, embedding_items, items_size, prefix_length, extend_length, items_offset_list, input_ids):
        pre = None
        if runner.batch_ok:
            try:
                pre = precompute(data_embedding_func, embedding_items, items_size, prefix_length, extend_length,
                                 items_offset_list, input_ids.device)
            except Exception as e:
                st["errs"] += 1
                if st["errs"] <= 3:
                    _p(f"BATCH error ({type(e).__name__}: {str(e)[:300]}); this batch uses the per-image path")
                if st["errs"] >= 3:
                    runner.batch_ok = False
                    _p("BATCH OFF: 3 errors, back to the per-image path for good")
                pre = None
        if not pre:
            return orig(data_embedding_func, embedding_items, items_size, prefix_length, extend_length, items_offset_list, input_ids)
        st["calls"] += 1
        if st["calls"] in (1, 10) or st["calls"] % 50 == 0:
            _p(f"BATCH usage: prefill batches={st['calls']} images={st['imgs']} vit calls={st['vit_calls']} "
               f"(avg {st['imgs'] / max(st['vit_calls'], 1):.1f} img/call) small batches left alone={st['skipped']}")

        def func(items):
            got = [pre.get(id(it)) for it in items]
            if all(g is not None for g in got):
                return got[0] if len(got) == 1 else torch.cat(got, dim=0)
            return data_embedding_func(items)

        return orig(func, embedding_items, items_size, prefix_length, extend_length, items_offset_list, input_ids)

    mm._get_chunked_prefill_embedding = batched
    mm._ss_vb_installed = True
    _p(f"BATCH installed: min={_SS_VB_MIN} maxtok={_SS_VB_MAXTOK} ratio={_SS_VB_RATIO}")
    return True
EAGER_LIST_VAR = "SS_GLM_VIT_EAGER_LIST"
CHECK_VAR = "SS_GLM_VIT_GRAPH_CHECK"


class VitGraphSettings(NamedTuple):
    maxm: int  # graphs for M = 4, 8, .., maxm; 0 = off
    requested: int  # SS_GLM_VIT_GRAPH_MAXM as given (maxm is it rounded down to a multiple of 4)
    eager_list: bool
    check: bool


def _parse_maxm(env: Mapping[str, str]) -> int:
    raw = env.get(MAXM_VAR, "")
    if raw == "":
        return 0
    if not re.fullmatch(r"[0-9]+", raw):
        raise ValueError(
            f"{MAXM_VAR}={raw!r}: expected the largest patch count per image as decimal digits (e.g. 2048); "
            f"unset, empty or 0 turns the GLM-OCR ViT CUDA graphs off"
        )
    return int(raw)


def _parse_flag(env: Mapping[str, str], name: str, default: bool) -> bool:
    raw = env.get(name, "")
    if raw == "":
        return default
    if raw not in ("0", "1"):
        raise ValueError(f"{name}={raw!r}: expected 0 or 1 (unset or empty = {int(default)})")
    return raw == "1"


def glm_vit_graph_maxm(env: Optional[Mapping[str, str]] = None) -> int:
    """SS_GLM_VIT_GRAPH_MAXM rounded down to a multiple of 4 (0 = off); ValueError if malformed. Reads only that variable
    (layers/attention/vision.py calls it at import for every vision model, so the two flags are not validated there)."""
    m = _parse_maxm(os.environ if env is None else env)
    return m - m % 4


def vit_graph_settings(env: Optional[Mapping[str, str]] = None) -> VitGraphSettings:
    """All three settings, strictly parsed (ValueError naming the variable on a malformed value)."""
    env = os.environ if env is None else env
    requested = _parse_maxm(env)
    return VitGraphSettings(
        maxm=requested - requested % 4,
        requested=requested,
        eager_list=_parse_flag(env, EAGER_LIST_VAR, True),
        check=_parse_flag(env, CHECK_VAR, True),
    )


def describe_settings(s: VitGraphSettings) -> str:
    if s.maxm <= 0:
        why = "unset or 0" if s.requested == 0 else f"{s.requested} rounds down to 0"
        return f"{MAXM_VAR} {why} -> off (the original eager ViT forward)"
    note = "" if s.maxm == s.requested else f" (rounded down from {s.requested} to a multiple of 4)"
    return (f"{MAXM_VAR}={s.maxm}{note} -> graphs for M = 4..{s.maxm} step 4 ({s.maxm // 4}); "
            f"{EAGER_LIST_VAR}={int(s.eager_list)}; {CHECK_VAR}={int(s.check)}")


_settings_reported = False


def report_settings(s: VitGraphSettings) -> None:
    """Print the parsed settings once per process."""
    global _settings_reported
    if not _settings_reported:
        _settings_reported = True
        _p(f"settings: {describe_settings(s)}")


def _p(msg: str) -> None:  # print: the in-process Engine logs at level "error", so logger.info would be invisible
    print(f"[ss-vit-graph] {msg}", flush=True)


def _mem() -> Tuple[int, int]:
    return torch.cuda.memory_allocated(), torch.cuda.memory_reserved()


def _drop_frames(exc: BaseException) -> None:
    """Clear the locals of the finished frames an exception (and its cause / context chain) keeps alive: a half-captured
    graph, its output and the side stream would otherwise stay referenced, and their memory unreleasable, for as long as
    the exception object lives."""
    seen = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        traceback.clear_frames(exc.__traceback__)  # skips frames still executing (the caller's)
        exc = exc.__cause__ or exc.__context__


_USAGE_AT = frozenset((1, 10, 100))


class GlmVitGraphRunner:
    def __init__(self, vis, settings: VitGraphSettings):
        self.vis = vis
        self.maxm = settings.maxm
        # graphs[M] = (graph, its output, its cu_seqlens): see _capture_all for why cu_seqlens stays in the tuple
        self.graphs: Dict[int, Tuple[torch.cuda.CUDAGraph, torch.Tensor, torch.Tensor]] = {}
        self.eager_list_ok = settings.eager_list
        self.check = settings.check
        self.n_replay = 0
        self.n_eager_list = 0
        self.n_eager_orig = 0
        self.n_other_thread = 0
        self.dropped: List[int] = []
        self.X = self.C = self.S = None
        self._ss_rot_cache = {}
        self.pool = None
        # The thread that builds the runner (load_weights) is the one that captures and, in SGLang, the one that runs
        # every model forward afterwards (see run()).
        self._owner = threading.get_ident()
        self.sdpa = False          # True 가 되면 블록 백엔드가 _SsOneSeqSdpa 로 감싸진 상태
        self.batch_ok = False      # True: 여러 이미지를 묶은 호출에 _SsBatchPlan 을 쓴다 (SS_VIT_BATCH=1 + 자가 검사 통과)
        self.n_batch = 0
        self.n_batch_imgs = 0
        self._t_sum = 0.0
        self._t_n = 0
        self._t_m = 0

    # ------------------------------------------------------------------ the forward body (== GlmOcrVisionModel.forward)
    def _body(self, x, cu_list, cos, sin):
        # KEEP IN SYNC with GlmOcrVisionModel._ss_forward_orig (models/glm_ocr.py, upstream's GlmOcrVisionModel.forward)
        # from `x = self.patch_embed(x)` to the end, minus the prologue the callers prepare (dtype / device cast, rotary
        # cos / sin, cu_seqlens). Guards: the startup self-check (torch.equal against _ss_forward_orig for every captured
        # M and the eager-list shapes) and an AST comparison in trida's inference/gravityocr/test_gravityocr_vit_graph.py.
        vis = self.vis
        x = vis.patch_embed(x)
        x = x.unsqueeze(1)
        for blk in vis.blocks:
            x = blk(x, cu_seqlens=cu_list, rotary_pos_emb_cos=cos, rotary_pos_emb_sin=sin)
        x = vis.post_layernorm(x)
        x = x.view(-1, vis.spatial_merge_size, vis.spatial_merge_size, x.shape[-1])
        x = x.permute(0, 3, 1, 2)
        x = vis.downsample(x).view(-1, vis.out_hidden_size)
        x = vis.merger(x)
        return x

    def _rot(self, grid_thw):
        cos, sin, _ = self.vis.rot_pos_emb(grid_thw)
        return torch.cat([cos, cos], dim=-1), torch.cat([sin, sin], dim=-1)

    def _eager_list(self, x, grid_thw):
        vis = self.vis
        x = x.to(device=vis.device, dtype=vis.dtype)  # patch_embed runs inside _body
        cos, sin = self._rot(grid_thw)
        g = grid_thw.cpu() if grid_thw.is_cuda else grid_thw
        cu = torch.repeat_interleave(g[:, 1] * g[:, 2], g[:, 0]).cumsum(dim=0, dtype=torch.int32)
        cu = torch.cat([cu.new_zeros(1), cu])
        lens = (cu[1:] - cu[:-1]).tolist()
        max_seqlen = int(max(lens))
        if self.batch_ok and len(lens) > 1:
            self.n_batch += 1
            self.n_batch_imgs += len(lens)
            return self._body(x, [cu.to(vis.device), max_seqlen, _SsBatchPlan(lens, vis.device, _SS_VB_RATIO)], cos, sin)
        return self._body(x, [cu.to(vis.device), max_seqlen], cos, sin)

    def _eager_orig(self, x, grid_thw):
        return self.vis._ss_forward_orig(x, grid_thw)

    def _ref(self, x, grid_thw):
        """Self-check reference. FA3: the original eager forward (bitwise). SDPA mode: the eager list path, i.e. the
        same SDPA kernels run eagerly; the original forward uses the Triton kernel there and cannot be bitwise equal."""
        return self._eager_list(x, grid_thw) if self.sdpa else self.vis._ss_forward_orig(x, grid_thw)

    # ------------------------------------------------------------------ serving entry point
    def run(self, x: torch.Tensor, grid_thw: torch.Tensor) -> torch.Tensor:
        if not _SS_TIME:
            return self._run_inner(x, grid_thw)
        torch.cuda.synchronize()
        t = time.perf_counter()
        y = self._run_inner(x, grid_thw)
        torch.cuda.synchronize()
        self._t_sum += time.perf_counter() - t
        self._t_n += 1
        self._t_m += int(x.shape[0])
        if self._t_n in (1, 10, 50) or self._t_n % 100 == 0:
            _p(f"time: calls={self._t_n} total={self._t_sum:.2f}s avg={self._t_sum / self._t_n * 1e3:.1f}ms "
               f"avgM={self._t_m / self._t_n:.0f} | replay={self.n_replay} eager_list={self.n_eager_list} "
               f"eager_orig={self.n_eager_orig} sdpa={int(self.sdpa)} batched={self.n_batch}({self.n_batch_imgs} img)")
        return y

    def _run_inner(self, x: torch.Tensor, grid_thw: torch.Tensor) -> torch.Tensor:
        # Single caller. Replays share per-process state: the static inputs X / C / S, one graph pool and each graph's
        # output tensor, so two concurrent run() calls could overwrite each other's inputs or outputs. In SGLang the ViT
        # is reached only from the model forward (GlmOcrVisionModel.forward <- Glm4vForConditionalGeneration
        # .get_image_feature <- the multimodal embedding step of the forward), which runs on the scheduler process's
        # event-loop thread: run_scheduler_process builds the Scheduler (model load, load_weights, this capture) and then
        # runs its event loop on the same thread, for the normal, overlap and speculative (v1 / v2) loops alike. DP
        # replicas are separate processes with their own runner, the DP encoder (mm_enable_dp_encoder) gets no runner
        # (models/glm_ocr.py), and the scheduler's other threads never call the model. A call from another thread is
        # served by the original eager forward, which shares nothing with the graphs.
        if threading.get_ident() != self._owner:
            return self._run_other_thread(x, grid_thw)
        n = self.n_replay + self.n_eager_list + self.n_eager_orig
        if n and (n % 1000 == 0 or n in _USAGE_AT):
            _p(f"usage: calls={n} replay={self.n_replay} eager_list={self.n_eager_list} eager_orig={self.n_eager_orig}"
               f"{f' (other thread {self.n_other_thread})' if self.n_other_thread else ''}")
        if self.graphs and grid_thw.shape[0] == 1:
            t, h, w = (int(v) for v in grid_thw[0].tolist())
            M = t * h * w
            if t == 1 and M in self.graphs and x.shape[0] == M:
                self.n_replay += 1
                return self._replay(x, grid_thw, M)
        if self.eager_list_ok:
            self.n_eager_list += 1
            return self._eager_list(x, grid_thw)
        self.n_eager_orig += 1
        return self._eager_orig(x, grid_thw)

    def _run_other_thread(self, x, grid_thw):
        if not self.n_other_thread:
            _p(f"run() called from thread {threading.get_ident()}, not the capture thread {self._owner}: such calls use "
               f"the original eager forward (the graphs' static buffers serve one thread)")
        self.n_other_thread += 1
        self.n_eager_orig += 1
        return self._eager_orig(x, grid_thw)

    def _load_static(self, M, x, grid_thw):
        if _SS_PF_ASYNC:
            # [team RCO] SS_PF_ASYNC=1: the rotary cos / sin rows of an (h, w) grid are built once (stock rot_pos_emb: index
            # tensors on the CPU, a pageable host->device copy = a stream sync, two gathers) and kept on the device in the
            # layout of the static buffers; later calls are two device copies. Same values.
            key = (int(grid_thw[0, 1]), int(grid_thw[0, 2]))
            cs = self._ss_rot_cache.get(key)
            if cs is None:
                if len(self._ss_rot_cache) >= 2048:
                    self._ss_rot_cache.clear()
                cos, sin, _ = self.vis.rot_pos_emb(grid_thw)
                cs = self._ss_rot_cache[key] = (torch.cat([cos, cos], dim=-1).to(self.C.dtype).clone(),
                                                torch.cat([sin, sin], dim=-1).to(self.S.dtype).clone())
            self.X[:M].copy_(x)
            self.C[:M].copy_(cs[0])
            self.S[:M].copy_(cs[1])
            return
        cos, sin, _ = self.vis.rot_pos_emb(grid_thw)
        d = cos.shape[-1]
        self.X[:M].copy_(x)
        self.C[:M, :d].copy_(cos)
        self.C[:M, d:].copy_(cos)
        self.S[:M, :d].copy_(sin)
        self.S[:M, d:].copy_(sin)

    def _replay(self, x, grid_thw, M):
        # single caller only (see run()): the static inputs and the graph's output are shared per process
        gr, out = self.graphs[M][:2]
        self._load_static(M, x, grid_thw)
        gr.replay()
        return out.clone()

    # ------------------------------------------------------------------ startup: capture + self-check, with fallback
    def setup(self) -> bool:
        """Capture (and self-check) the graphs at startup. True: route the model's forward through run(). False: keep
        the original eager forward, with every graph, buffer and pool of a failed capture released.

        A malformed or impossible setting raises ValueError before anything is allocated. A failure while capturing (out
        of memory, a CUDA or capture error) is not fatal, because the graphs only change speed: everything captured so
        far is released and the eager forward stays. If the device cannot even be synchronised after the failure (the
        CUDA context is unusable, e.g. after a device-side assert), the original error is raised."""
        if _SS_PF_MIN > 0:
            try:
                _install_prefill_gate()
            except Exception as e:
                print(f"[ss-gate] install failed: {type(e).__name__}: {e}", flush=True)
        if _SS_PROF:
            try:
                _install_sched_prof()
            except Exception as e:   # 계측 실패가 서버를 죽이면 안 된다
                _pp(f"install failed: {type(e).__name__}: {e}")
        self._check_maxm()
        mem0 = _mem()
        failed = None
        try:
            self.capture()
        except Exception as e:
            failed = e
            _drop_frames(e)
        if failed is not None:
            # Released only here, after the except block: inside it the interpreter's handled-exception state and the
            # traceback still reference capture()'s frames, so synchronize + empty_cache there could free nothing.
            msg = (str(failed).strip().splitlines() or [""])[0][:400]
            try:
                self.release()
            except Exception:
                raise failed  # the CUDA context is unusable: not recoverable here
            mem1 = _mem()
            _p(f"OFF: capture failed ({type(failed).__name__}: {msg}); released the partial graphs and buffers "
               f"(mem {(mem1[0] - mem0[0]) / 1e9:+.2f} GB alloc / {(mem1[1] - mem0[1]) / 1e9:+.2f} GB reserved vs before "
               f"the capture); using the original eager forward")
            return False
        if os.environ.get("SS_HEAD_BENCH", "0") == "1":
            try:
                self._head_bench()
            except Exception as e:
                _p(f"HEAD bench failed ({type(e).__name__}: {str(e)[:200]})")
        if _SS_VB:
            try:
                self._setup_batching()
            except Exception as e:      # 묶음 처리는 속도만 바꾼다. 실패하면 끄고 계속 간다
                self.batch_ok = False
                _p(f"BATCH OFF: setup failed ({type(e).__name__}: {str(e)[:300]})")
        if self.graphs or self.eager_list_ok:
            return True
        if _SS_TIME:
            _p("TIME: no graphs; runner kept only to time the original eager forward")
            return True
        if self.X is not None:  # captured, but nothing usable passed the self-check (capture() reported the other OFFs)
            _p("OFF: no graph passed the self-check and the eager-list fallback is off; using the original eager forward")
            self.release()
        return False

    def _head_bench(self) -> None:
        """SS_HEAD_BENCH=1 (측정 전용): 디코드 forward 한 번에서 출력층(lm_head 행렬곱 + argmax)이 차지하는 시간을 잰다.
        같은 크기의 임의 가중치로 재므로 모델에는 손대지 않는다. 행 수 = 배치 x 33 (드래프트나 검증 forward 하나)."""
        import json

        from sglang.srt.server_args import get_global_server_args

        cfg = json.load(open(os.path.join(get_global_server_args().model_path, "config.json")))
        tc = cfg.get("text_config", cfg)
        V, H, Lyr = int(tc["vocab_size"]), int(tc["hidden_size"]), int(tc.get("num_hidden_layers", 0))
        dev, dt = self.vis.device, self.vis.dtype
        _p(f"HEAD config: vocab={V} hidden={H} layers={Lyr} tie={tc.get('tie_word_embeddings', cfg.get('tie_word_embeddings'))} dtype={dt}")
        with torch.no_grad():
            for bs in (8, 32, 64):
                rows = bs * 33
                h = torch.randn(rows, H, device=dev, dtype=dt)
                line = []
                for frac in (1.0, 0.33):
                    v = int(V * frac)
                    w = torch.randn(v, H, device=dev, dtype=dt)
                    # now  : 지금 경로 (행렬곱 -> float32 로 복사 -> argmax). logits_processor._copy_logits_to_buffer 가 float 로 바꾼다
                    # nofp : float32 복사 없이 bf16 그대로 argmax (값이 같으므로 결과도 같다)
                    # mm   : 행렬곱만
                    fns = {"now": lambda: torch.matmul(h, w.T).float().argmax(-1),
                           "nofp": lambda: torch.matmul(h, w.T).argmax(-1),
                           "mm": lambda: torch.matmul(h, w.T)}
                    for name, fn in fns.items():
                        for _ in range(3):
                            fn()
                        torch.cuda.synchronize()
                        t = time.perf_counter()
                        for _ in range(20):
                            fn()
                        torch.cuda.synchronize()
                        line.append(f"{name}@{v}: {(time.perf_counter() - t) / 20 * 1e3:.2f} ms")
                    del w
                _p(f"HEAD bench bs={bs} ({rows} rows): " + " | ".join(line))
        torch.cuda.empty_cache()

    def _setup_batching(self) -> None:
        """SS_VIT_BATCH=1: 자가 검사(묶어서 계산한 값 vs 한 장씩 계산한 값) + 간이 시간 비교 뒤에 mm_utils 훅을 건다."""
        if not (self.sdpa and self.eager_list_ok):
            _p(f"BATCH OFF: needs SS_GLM_VIT_SDPA=1 and the eager-list path (sdpa={int(self.sdpa)} eager_list={int(self.eager_list_ok)})")
            return
        vis = self.vis
        dev = vis.device
        d_in = vis.patch_embed.proj.weight.numel() // vis.patch_embed.hidden_size
        prev_dtype = torch.get_default_dtype()
        torch.set_default_dtype(torch.float32)
        try:
            with torch.no_grad():
                # 1) 값 비교: 길이가 다른 5장 (1장짜리 묶음, 패딩 묶음, 같은 길이 포함)
                grids = [(26, 26), (12, 14), (20, 30), (36, 36), (26, 26)]
                xs = [self._rand(h * w + 7 * j, d_in, dev)[: h * w] for j, (h, w) in enumerate(grids)]
                g_all = torch.tensor([[1, h, w] for h, w in grids])
                singles = [self._eager_list(x, torch.tensor([[1, h, w]])) for x, (h, w) in zip(xs, grids)]
                self.batch_ok = True
                n0, i0 = self.n_batch, self.n_batch_imgs
                both = self._eager_list(torch.cat(xs, dim=0), g_all)
                ref = torch.cat(singles, dim=0)
                if both.shape != ref.shape:
                    raise RuntimeError(f"shape {tuple(both.shape)} != {tuple(ref.shape)}")
                diff = (both.float() - ref.float()).abs()
                mx, mean, scale = float(diff.max()), float(diff.mean()), float(ref.float().abs().mean())
                # 이미지별 평균 차이도 본다: 마스크나 색인이 틀리면 특정 이미지만 크게(수십 %) 어긋난다. 커널이 달라서 생기는
                # bf16 반올림 차이는 24개 블록을 지나며 평균 3% 안팎이 된다 (SDPA vs 원본 Triton 때 0.00091 / 0.0323 과 같은 수준).
                per, o = [], 0
                for r in singles:
                    n = r.shape[0]
                    per.append(float(diff[o:o + n].mean()) / max(float(r.float().abs().mean()), 1e-9))
                    o += n
                _p(f"BATCH vs single: 5 images max|diff|={mx:.4f} mean|diff|={mean:.5f} (ref mean|x|={scale:.4f}) "
                   f"per-image rel {[round(v, 3) for v in per]}")
                if mx != mx or max(per) > 0.10:
                    raise RuntimeError(f"batched output differs from the single-image output (per-image rel {per})")
                # 2) 시간 비교: 480 패치 안팎 9장. 묶음 1회 vs 한 장씩 9회(그래프 재생)
                bg = [(20, 24), (22, 22), (18, 26), (16, 30), (24, 24), (14, 28), (20, 20), (26, 26), (12, 20)]
                bx = [self._rand(h * w, d_in, dev) for h, w in bg]
                bcat, bgt = torch.cat(bx, dim=0), torch.tensor([[1, h, w] for h, w in bg])
                for _ in range(2):
                    self._eager_list(bcat, bgt)
                torch.cuda.synchronize()
                t = time.perf_counter()
                for _ in range(5):
                    self._eager_list(bcat, bgt)
                torch.cuda.synchronize()
                t_b = (time.perf_counter() - t) / 5
                r0, e0, o0 = self.n_replay, self.n_eager_list, self.n_eager_orig
                t = time.perf_counter()
                for _ in range(5):
                    for x, (h, w) in zip(bx, bg):
                        self._run_inner(x, torch.tensor([[1, h, w]]))
                torch.cuda.synchronize()
                t_s = (time.perf_counter() - t) / 5
                self.n_replay, self.n_eager_list, self.n_eager_orig = r0, e0, o0
                self.n_batch, self.n_batch_imgs = n0, i0
                _p(f"BATCH timing (9 images, {sum(h * w for h, w in bg)} patches): batched {t_b * 1e3:.1f} ms vs one-by-one {t_s * 1e3:.1f} ms")
        except Exception:
            self.batch_ok = False
            raise
        finally:
            torch.set_default_dtype(prev_dtype)
        if not _install_vit_batching(self):
            self.batch_ok = False

    def _check_maxm(self) -> None:
        # The largest graph is captured with the grid (1, 2, MAXM // 2): its rotary positions run to MAXM // 2 - 1, and
        # rot_pos_emb indexes a table of rotary_pos_emb.cos_sin_cache.shape[0] positions (8192 for GLM-OCR), so a larger
        # MAXM would index past the table on the device.
        rows = int(self.vis.rotary_pos_emb.cos_sin_cache.shape[0])
        if self.maxm // 2 > rows:
            raise ValueError(f"{MAXM_VAR}={self.maxm}: at most {2 * rows} (2x the ViT's {rows}-position rotary table; the "
                             f"largest graph is captured with the grid (1, 2, {MAXM_VAR} / 2))")

    def release(self) -> None:
        """Drop every graph, its output and cu_seqlens, the static buffers and the graph pool, and hand their memory back
        to the device."""
        self.graphs.clear()
        self.X = self.C = self.S = None
        self._ss_rot_cache = {}
        self.pool = None
        torch.cuda.synchronize()
        torch.cuda.empty_cache()

    def _fa3_backend_name(self) -> Optional[str]:
        """None when every ViT block attends with FA3 (the list path the graphs need), else the backend's class name."""
        from sglang.srt.layers.attention.vision import VisionFlash3Attention

        for b in self.vis.blocks:
            if not isinstance(b.attn.qkv_backend, VisionFlash3Attention):
                return type(b.attn.qkv_backend).__name__
        return None

    def capture(self) -> None:
        backend = self._fa3_backend_name()
        if backend is not None and _SS_SDPA:
            for b in self.vis.blocks:
                if not isinstance(b.attn.qkv_backend, _SsOneSeqSdpa):
                    b.attn.qkv_backend = _SsOneSeqSdpa(b.attn.qkv_backend)
            self.sdpa = True
            _p(f"SDPA: ViT attention backend is {backend}; wrapped {len(self.vis.blocks)} blocks with the one-sequence "
               f"SDPA path, capturing graphs without fa3")
        elif backend is not None:
            _p(f"OFF: ViT attention backend is {backend}, graphs need fa3")
            self.eager_list_ok = False
            return
        if self.maxm < 4:
            _p("OFF: MAXM < 4")
            return
        prev_dtype = torch.get_default_dtype()
        torch.set_default_dtype(torch.float32)  # = the serving context (load_weights runs under set_default_torch_dtype)
        try:
            # no_grad, NOT inference_mode: the first CUDA-graph capture of the process lazily creates the CUDA
            # generator's graph-state tensors; created under inference_mode they become inference tensors and the
            # LLM's CudaGraphRunner capture (outside inference_mode) then dies with "Inplace update to inference
            # tensor outside InferenceMode". The kernels do not depend on the mode.
            with torch.no_grad():
                self._capture_all(self.vis.device)
        finally:
            torch.set_default_dtype(prev_dtype)
            self._ss_rot_cache = {}   # drop the capture / self-check grids; serving fills it with the grids it sees

    def _capture_all(self, dev):
        vis = self.vis
        t_all = time.perf_counter()
        d_in = vis.patch_embed.proj.weight.numel() // vis.patch_embed.hidden_size
        # Warm the eager path twice before any capture with one small image: 26x26 = 676 patches, a typical crop. It
        # only compiles the dynamic-shape rotary kernel and creates the cuBLAS handles, which must not happen inside a
        # capture; the size itself does not matter.
        g0 = torch.tensor([[1, 26, 26]])
        for _ in range(2):
            vis._ss_forward_orig(torch.zeros(676, d_in, device=dev, dtype=vis.dtype), g0)
        torch.cuda.synchronize()
        cos0, _ = self._rot(torch.tensor([[1, 2, self.maxm // 2]]))  # only for the rotary width and dtype
        rot_d = cos0.shape[-1]
        mem0 = _mem()
        self.X = torch.zeros(self.maxm, d_in, device=dev, dtype=vis.dtype)
        self.C = torch.zeros(self.maxm, rot_d, device=dev, dtype=cos0.dtype)
        self.S = torch.zeros(self.maxm, rot_d, device=dev, dtype=cos0.dtype)
        self.pool = torch.cuda.graph_pool_handle()
        cur = torch.cuda.current_stream()
        side = torch.cuda.Stream()
        Ms = [4 * k for k in range(self.maxm // 4, 0, -1)]  # largest -> smallest
        refs: Dict[int, torch.Tensor] = {}
        t_cap = 0.0
        t_chk = 0.0
        for M in Ms:
            a = time.perf_counter()
            # Capture grid (1, 2, M // 2): the smallest valid h (h and w must be even for the 2x2 merge) makes every
            # M = 4k capturable. Any grid with the same M replays this graph: cos / sin are graph inputs.
            g = torch.tensor([[1, 2, M // 2]])
            cos, sin = self._rot(g)
            xs, cs, ss = self.X[:M], self.C[:M], self.S[:M]
            cs.copy_(cos)
            ss.copy_(sin)
            cu = torch.tensor([0, M], dtype=torch.int32, device=dev)
            side.wait_stream(cur)
            gr = torch.cuda.CUDAGraph()
            with torch.cuda.stream(side):
                self._body(xs, [cu, M], cs, ss)  # warm run of this M (Triton specialisation, cuBLAS heuristics)
                side.synchronize()
                # capture_begin/end directly: torch.cuda.graph() would add gc.collect() + empty_cache() per graph
                gr.capture_begin(pool=self.pool, capture_error_mode="thread_local")
                try:
                    out = self._body(xs, [cu, M], cs, ss)
                finally:
                    gr.capture_end()
            cur.wait_stream(side)
            torch.cuda.synchronize()
            # Keep every graph and its output referenced (they live in the shared pool), and also cu: the captured FA3
            # kernels read cu_seqlens from this tensor's device memory at every replay, so it must outlive the graph.
            self.graphs[M] = (gr, out, cu)
            t_cap += time.perf_counter() - a
            if self.check:
                a = time.perf_counter()
                rnd = self._rand(M, d_in, dev)
                ref = self._ref(rnd, g)
                y = self._replay(rnd, g, M)
                if not torch.equal(y, ref):
                    self.dropped.append(M)
                else:
                    refs[M] = ref
                t_chk += time.perf_counter() - a
        for M in self.dropped:
            self.graphs.pop(M, None)
        n_shuf = n_grid = n_el = 0
        bad_shuf, bad_grid, bad_el = [], [], []
        if self.check:
            a = time.perf_counter()
            order = list(refs.keys())
            random.Random(1).shuffle(order)
            for M in order:  # arbitrary replay order after ALL captures (shared-pool aliasing)
                g = torch.tensor([[1, 2, M // 2]])
                y = self._replay(self._rand(M, d_in, dev), g, M)
                n_shuf += 1
                if not torch.equal(y, refs[M]):
                    bad_shuf.append(M)
            refs.clear()
            rng = random.Random(2)
            cand = []
            for M in (16, 144, 360, 576, 1024, 1536, 2048):
                if M in self.graphs:
                    hs = [h for h in range(4, 200, 2) if M % h == 0 and (M // h) % 2 == 0]
                    if hs:
                        h = rng.choice(hs)
                        cand.append((M, h, M // h))
            for (M, h, w) in cand:  # same M, grid != capture grid
                g = torch.tensor([[1, h, w]])
                rnd = self._rand(M, d_in, dev)
                ref = self._ref(rnd, g)
                y = self._replay(rnd, g, M)
                n_grid += 1
                if not torch.equal(y, ref):
                    bad_grid.append((M, h, w))
            if self.sdpa:
                # 정보용: SDPA 경로와 원래(Triton) 경로의 출력 차이. 비트 동일은 아니고 bf16 반올림 수준이어야 한다.
                for (h, w) in ((26, 26), (36, 36), (46, 46)):
                    g = torch.tensor([[1, h, w]])
                    rnd = self._rand(h * w, d_in, dev)
                    a_ = self._eager_list(rnd, g).float()
                    b_ = vis._ss_forward_orig(rnd, g).float()
                    _p(f"SDPA vs original: grid {h}x{w} max|diff|={(a_ - b_).abs().max().item():.4f} "
                       f"mean|diff|={(a_ - b_).abs().mean().item():.5f} (ref mean|x|={b_.abs().mean().item():.4f})")
            if self.eager_list_ok and not self.sdpa:
                # Eager-list fallback shapes: 46x46 = 2116, 50x60 = 3000 and 64x64 = 4096 patches are above the default
                # MAXM 2048 (calls that get no graph); 2x1100 = 2200 is the extreme aspect ratio (a single merge row,
                # rotary positions far beyond any captured grid).
                for (h, w) in ((46, 46), (50, 60), (64, 64), (2, 1100)):
                    g = torch.tensor([[1, h, w]])
                    rnd = self._rand(h * w, d_in, dev)
                    ref = vis._ss_forward_orig(rnd, g)
                    y = self._eager_list(rnd, g)
                    n_el += 1
                    if not torch.equal(y, ref):
                        bad_el.append((h, w))
                # Two images in one call (600 + 256 patches): the multi-image cu_seqlens list and its max_seqlen.
                gm = torch.tensor([[1, 20, 30], [1, 16, 16]])
                rnd = self._rand(856, d_in, dev)
                ref = vis._ss_forward_orig(rnd, gm)
                y = self._eager_list(rnd, gm)
                n_el += 1
                if not torch.equal(y, ref):
                    bad_el.append("2img")
                if bad_el:
                    self.eager_list_ok = False
            t_chk += time.perf_counter() - a
            for M in bad_shuf:
                self.graphs.pop(M, None)
                self.dropped.append(M)
            for (M, h, w) in bad_grid:
                self.graphs.pop(M, None)
                self.dropped.append(M)
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        mem1 = _mem()
        _p(f"ON: {len(self.graphs)} graphs (M 4..{self.maxm}, step 4) in {time.perf_counter() - t_all:.1f} s "
           f"(capture {t_cap:.1f} s, self-check {t_chk:.1f} s, check={int(self.check)}), mem +{(mem1[0] - mem0[0]) / 1e9:.2f} GB alloc "
           f"/ +{(mem1[1] - mem0[1]) / 1e9:.2f} GB reserved; dropped M: {sorted(set(self.dropped))}; "
           f"shuffled {n_shuf} bad {bad_shuf}; other-grid {n_grid} bad {bad_grid}; "
           f"eager_list={'on' if self.eager_list_ok else 'off'} (checked {n_el}, bad {bad_el}); load {os.getloadavg()[0]:.0f}")

    def _rand(self, M, d_in, dev):
        gen = torch.Generator(device=dev).manual_seed(1000 + M)
        return torch.randn(M, d_in, device=dev, dtype=self.vis.dtype, generator=gen)
