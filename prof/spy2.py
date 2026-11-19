#!/usr/bin/env python3
"""spy2.py <raw> : 스케줄러 메인 스레드 표본을 단계별(프리필 forward / ViT / 디코드 / 결과처리 / 배치선정)로 나눈다."""
import sys, collections
ph = collections.Counter(); sub = collections.defaultdict(collections.Counter); tot = 0
for line in open(sys.argv[1], errors="replace"):
    stack, _, n = line.rstrip().rpartition(" ")
    try: n = int(n)
    except ValueError: continue
    fr = stack.split(";")
    if not any("event_loop_normal" in f for f in fr): continue
    s = " ".join(fr)
    if "recv_requests" in s and "run_batch" not in s: k = "idle/recv_requests"
    elif "process_input_requests" in s: k = "process_input_requests"
    elif "get_next_batch_to_run" in s: k = "get_next_batch_to_run(선정+filter+merge)"
    elif "process_batch_result" in s: k = "process_batch_result"
    elif "forward_extend" in s or "is_extend" in s:
        if "_move_items_to_device" in s: k = "prefill: 픽셀 H2D(pageable, 동기)"
        elif "_adjust_embedding_length" in s: k = "prefill: mask.sum().item() (ViT GPU 대기)"
        elif "Glm4Model.forward" in s: k = "prefill: 디코더 16층 eager forward (커널 발사)"
        elif "embed_mm_inputs" in s or "general_mm_embed_routine" in s: k = "prefill: ViT 그래프 호출+임베딩 조립(호스트)"
        else: k = "prefill: 기타(forward_extend)"
    elif "_draft_block" in s: k = "decode: draft 발사"
    elif "Event.synchronize" in s: k = "decode: readback 대기(GPU)"
    elif "_fast_commit_round" in s or "_fulldraft_verify" in s: k = "decode: verify 발사+commit 호스트"
    elif "run_batch" in s: k = "run_batch 기타"
    else: k = "기타 루프"
    ph[k] += n; tot += n
    # 하위: 끝에서 3프레임
    sub[k][" < ".join(f.split(" (")[0][-38:] + ":" + f.rsplit(":", 1)[-1].rstrip(")") for f in fr[-3:][::-1])] += n
busy = tot - ph["idle/recv_requests"]
print(f"메인 스레드 표본 {tot}, 일하는 표본 {busy} (250Hz 기준 {busy/250:.2f}s)")
for k, n in ph.most_common():
    if k.startswith("idle"): continue
    print(f"{100*n/busy:5.1f}% {n/250*1e3:6.0f}ms  {k}")
    if "-v" in sys.argv:
        for kk, nn in sub[k].most_common(6): print(f"          {100*nn/busy:4.1f}%  {kk}")
