import json, os, struct, collections, sys
tag, thr = sys.argv[1], int(sys.argv[2])
R = os.path.expanduser("~/runs"); D = os.path.expanduser("~/dev-set")
a = {c["id"]: c for c in json.load(open(f"{R}/x00/score/details.json"))["dev"]["crops"]}
b = {c["id"]: c for c in json.load(open(f"{R}/{tag}/score/details.json"))["dev"]["crops"]}
man = {m["id"]: m for m in map(json.loads, open(f"{D}/manifest.jsonl"))}
def px(i):
    with open(f"{D}/{man[i]['image']}", "rb") as f:
        w, h = struct.unpack(">II", f.read(24)[16:24])
    return w * h
by = collections.defaultdict(lambda: [0.0, 0.0, 0, 0.0, 0])
for i in a:
    t = a[i]["task"]
    by[t][0] += a[i]["score"]; by[t][1] += b[i]["score"]; by[t][2] += 1
    if px(i) > thr: by[t][3] += b[i]["score"] - a[i]["score"]; by[t][4] += 1
print(f"== {tag} (상한 {thr})")
for t, (sa, sb, n, dbig, nbig) in sorted(by.items()):
    print(f"{t:8s} 기준 {sa/n:.2f} -> 새 {sb/n:.2f} ({(sb-sa)/n:+.2f}) | 줄어든 크롭 {nbig:3d}개, 점수 기여 {dbig/n:+.2f}")
print("줄어든 크롭 중 가장 많이 떨어진 것:")
for d, i in sorted((b[i]["score"] - a[i]["score"], i) for i in a if px(i) > thr)[:8]:
    print(f"  {d:+7.1f}  {a[i]['task']:8s} {px(i)/1e3:7.0f}k px  {i}")
