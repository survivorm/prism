import os
print("DIAG_START", flush=True)
base = "/kaggle/input/datasets"
print("=== base", base, "exists:", os.path.isdir(base), flush=True)
if os.path.isdir(base):
    for e1 in sorted(os.listdir(base)):
        d1 = os.path.join(base, e1)
        print(f"  L1: {e1!r} (dir={os.path.isdir(d1)})", flush=True)
        if os.path.isdir(d1):
            for e2 in sorted(os.listdir(d1)):
                d2 = os.path.join(d1, e2)
                print(f"    L2: {e2!r} (dir={os.path.isdir(d2)})", flush=True)
                if os.path.isdir(d2):
                    for e3 in sorted(os.listdir(d2)):
                        d3 = os.path.join(d2, e3)
                        sz = os.path.getsize(d3) if os.path.isfile(d3) else '-'
                        print(f"      L3: {e3!r} size={sz}", flush=True)
print("DIAG_DONE", flush=True)
