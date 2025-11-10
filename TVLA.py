import numpy as np
import os
import matplotlib.pyplot as plt

#-------------------------------------------------------------------------------
# Legacy: Load traces from files in a folder
def get_traces(path, files):
    traces = {}
    count = 0
    for f in files:
        if not f.startswith("wave") or not f.endswith(".csv"):
            continue
        try:
            with open(os.path.join(path, f)) as tfile:
                trace = []
                for line in tfile:
                    if line[0] != "#":
                        raw_data = float(line.strip())
                        scaled = raw_data * 0.00141351  # scale factor from contest
                        trace.append(scaled)
                if len(trace) == 3253:
                    trace_id = int(f.split("_")[4][2:])
                    traces[trace_id] = trace
        except Exception:
            continue
        count += 1
        if count % 1000 == 0:
            print(f"loaded {count} traces")
    return traces

#-------------------------------------------------------------------------------
# Legacy: Preprocess dictionary of traces into aligned matrices
def preprocess(d1, d2, attack_order):
    trace1 = []
    trace2 = []

    for time_t1 in range(len(next(iter(d1.values())))):
        temp1 = [t[time_t1] for t in d1.values()]
        trace1.append(temp1)

    for time_t2 in range(len(next(iter(d2.values())))):
        temp2 = [t[time_t2] for t in d2.values()]
        trace2.append(temp2)

    trace1 = np.power(trace1, attack_order)
    trace2 = np.power(trace2, attack_order)

    return np.array(trace1), np.array(trace2)

#-------------------------------------------------------------------------------
# Welch's t-test
def TVLA(trace1, trace2):
    n1 = trace1.shape[1]
    n2 = trace2.shape[1]

    mean1 = np.mean(trace1, axis=1)
    mean2 = np.mean(trace2, axis=1)
    var1 = np.var(trace1, axis=1)
    var2 = np.var(trace2, axis=1)

    t_stat = (mean1 - mean2) / np.sqrt((var1 / n1) + (var2 / n2))
    return t_stat

#-------------------------------------------------------------------------------
# Legacy: Run TVLA from folders
def run(path1, path2, name, attack_order):
    files1 = os.listdir(path1)
    files2 = os.listdir(path2)

    t1 = get_traces(path1, files1)
    t2 = get_traces(path2, files2)

    if len(t1) == 0 or len(t2) == 0:
        print("⚠️ No traces loaded from one or both folders.")
        return

    t1, t2 = preprocess(t1, t2, attack_order)
    t_stat = TVLA(t1, t2)

    os.makedirs("results", exist_ok=True)
    plt.figure(figsize=(10, 4))
    plt.plot(t_stat, lw=0.8)
    plt.axhline(4.5, color="r", ls="--", lw=0.8)
    plt.axhline(-4.5, color="r", ls="--", lw=0.8)
    plt.title(f"TVLA order {attack_order} - {name}")
    plt.xlabel("Time Steps")
    plt.ylabel("t-statistic")
    plt.tight_layout()
    plt.savefig(f"results/first_order_{name}.png")
    plt.close()
    print(f"✅ Saved plot: results/first_order_{name}.png")

#-------------------------------------------------------------------------------
# NEW: Run TVLA directly on NumPy arrays
def run_arrays(G1, G2, name, attack_order):
    if G1.shape[0] == 0 or G2.shape[0] == 0:
        print("⚠️ One of the groups is empty. Skipping TVLA.")
        return

    G1 = np.power(G1, attack_order)
    G2 = np.power(G2, attack_order)

    n1 = G1.shape[0]
    n2 = G2.shape[0]

    mean1 = np.mean(G1, axis=0)
    mean2 = np.mean(G2, axis=0)
    var1 = np.var(G1, axis=0, ddof=1)
    var2 = np.var(G2, axis=0, ddof=1)

    denom = np.sqrt(var1 / n1 + var2 / n2)
    denom[denom == 0] = np.finfo(np.float32).eps

    t_stat = (mean1 - mean2) / denom

    os.makedirs("results", exist_ok=True)
    plt.figure(figsize=(10, 4))
    plt.plot(t_stat, lw=0.8)
    plt.axhline(4.5, color="r", ls="--", lw=0.8)
    plt.axhline(-4.5, color="r", ls="--", lw=0.8)
    plt.title(f"TVLA order {attack_order} - {name} (n1={n1}, n2={n2})")
    plt.xlabel("Sample index")
    plt.ylabel("t-statistic")
    plt.tight_layout()
    plt.savefig(f"results/first_order_{name}.png")
    plt.close()
    print(f"✅ Saved plot: results/first_order_{name}.png")
