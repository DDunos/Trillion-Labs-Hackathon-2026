#!/usr/bin/env python3
"""fe_report.py <raw> : 전처리 프로세스 표본을 단계별로 나눈다 (요청 처리 중인 표본만)."""
import sys, collections
ph = collections.Counter(); leaf = collections.Counter(); tot = 0; allc = 0
KEYS = [("_ss_downscale", "PIL 리사이즈(_ss_downscale)"), ("load_mm_data", "이미지 로드(b64+PNG 디코드+RGB)"), ("_load_single_item", "이미지 로드(b64+PNG 디코드+RGB)"),
        ("get_rope_index", "mrope 위치 계산"), ("_preprocess", "HF 이미지 프로세서"), ("process_and_combine_mm_data", "HF 프로세서 기타(토크나이즈, 조립)"),
        ("_ss_process_sync", "전처리 기타"), ("_tokenize", "토크나이즈"), ("wrap_shm_features", "shm 포장"), ("send_pyobj", "스케줄러로 전송(pickle+zmq)"), ("pickle", "pickle"),
        ("v1_chat_completions", "HTTP/요청 처리 기타"), ("_handle_", "HTTP/요청 처리 기타"), ("handle_loop", "응답 수신 루프"), ("uvicorn", "HTTP 서버(uvicorn)")]
for line in open(sys.argv[1], errors="replace"):
    stack, _, n = line.rstrip().rpartition(" ")
    try: n = int(n)
    except ValueError: continue
    allc += n
    fr = stack.split(";"); s = " ".join(fr)
    if "select" in fr[-1] or "epoll" in fr[-1] or "wait" in fr[-1].split(" ")[0].lower() and "_ss_" not in s: k = "(대기)"
    else:
        k = "기타"
        for key, name in KEYS:
            if key in s: k = name; break
    ph[k] += n
    if k != "(대기)": leaf[fr[-1][:95]] += n; tot += n
print(f"표본 {allc}, 대기 제외 {tot}")
for k, n in ph.most_common(): print(f"  {100*n/max(allc,1):5.1f}%  {k}")
print("말단 상위:")
for k, n in leaf.most_common(22): print(f"  {100*n/max(tot,1):5.1f}%  {k}")
