import os
import aes
import numpy as np
import TVLA

# Path to your extracted traces folder
source_dir = "/content/v2_public_database/DPA_contest2_public_base_diff_vcc_a128_2009_12_23"

m = 4

def load_wave_csv(path):
    # Most contest CSVs are one sample per line or comma-separated values on one line.
    # Try robust loading: first attempt fast one-column, fall back to general CSV.
    try:
        # Single-column CSV (one sample per line)
        return np.loadtxt(path, dtype=np.float32)
    except Exception:
        # Generic CSV (multiple columns); take first column as waveform
        data = np.genfromtxt(path, delimiter=",", dtype=np.float32)
        # If 2D, use first column; if 1D, keep as is
        if data.ndim == 2:
            return data[:, 0]
        return data

def parse_meta_from_filename(filename):
    # Example:
    # wave_aist-aes-agilent_2010-01-01_05-27-27_n=337581_k=<...>_m=<...>_c=<...>.csv
    parts = filename.split("_")
    # last 3 parts contain n=..., k=..., m=..., c=... but positions vary due to date/time segments
    # safer: split on "_" then parse tokens with "="
    key_hex = None
    pt_hex = None
    ct_hex = None
    for token in parts:
        if token.startswith("k="):
            key_hex = token[2:]
        elif token.startswith("m="):
            pt_hex = token[2:]
        elif token.startswith("c="):
            # token may contain ".csv" trailing
            ct_hex = token[2:].replace(".csv", "")
    return key_hex, pt_hex, ct_hex

def route_by_test(intermediate_bits, bit, test):
    # intermediate_bits is (v1_bits, v2_bits) as strings of '0'/'1' length 128
    v1_bits, v2_bits = intermediate_bits
    if bit < 128:
        v1b = int(v1_bits[bit])
        v2b = int(v2_bits[bit])
    else:
        # if bit is a byte value for tests 3/4, it’s handled below
        v1b = 0
        v2b = 0

    if test == 1:
        return 2 if (v1b + v2b == 1) else 1
    elif test == 2:
        return 1 if v1b == 0 else 2
    elif test == 3:
        b = int(v1_bits[120:], 2)
        return 1 if b == bit else 2
    elif test == 4:
        b = int(v1_bits[112:120], 2)
        return 1 if b == bit else 2
    else:
        return 1

def run_test(bit, test, order, batch_size=500, max_files=5000):
    os.makedirs("results", exist_ok=True)

    # files = [f for f in os.listdir(source_dir) if f.endswith(".csv")][:max_files]
    files = [f for f in os.listdir(source_dir) if f.endswith(".csv")][:max_files]

    total_files = len(files)
    print(f"Found {total_files} CSV trace files (limited by max_files={max_files})")

    batch_idx = 0
    for batch_start in range(0, total_files, batch_size):
        batch_idx += 1
        batch = files[batch_start:batch_start+batch_size]
        print(f"Processing batch {batch_idx} ({len(batch)} files)...")

        group1_traces = []
        group2_traces = []

        routed_g1 = 0
        routed_g2 = 0

        for filename in batch:
            key_hex, pt_hex, ct_hex = parse_meta_from_filename(filename)
            if not key_hex or not pt_hex or not ct_hex:
                continue
            try:
                key = bytes.fromhex(key_hex)
                pt = bytes.fromhex(pt_hex)
                ct = bytes.fromhex(ct_hex)
            except ValueError:
                continue

            # Decrypt to get intermediate round states
            aes_obj = aes.AES(key)
            out, intermediate = aes_obj.decrypt_block(ct)
            if out != pt:
                # skip inconsistent entries
                continue

            # Convert round states m and m+1 to 128-bit strings
            v1 = intermediate[m]
            v2 = intermediate[m+1]
            v1_bits = format(int(v1, 16), "0>128b")
            v2_bits = format(int(v2, 16), "0>128b")

            # Decide which group this trace belongs to
            target_group = route_by_test((v1_bits, v2_bits), bit, test)

            # Load the waveform samples from CSV
            path = os.path.join(source_dir, filename)
            try:
                wave = load_wave_csv(path)
            except Exception as e:
                # if loading fails, skip
                # print(f"Skip {filename}: {e}")
                continue

            # Append to the chosen group
            if target_group == 1:
                group1_traces.append(wave)
                routed_g1 += 1
            else:
                group2_traces.append(wave)
                routed_g2 += 1

        print(f"Batch {batch_idx}: routed to group1={routed_g1}, group2={routed_g2}")

        # Skip if no usable traces
        if len(group1_traces) == 0 and len(group2_traces) == 0:
            print(f"Skipping TVLA for batch {batch_idx} (no loaded traces).")
            continue

        # TVLA expects arrays; provide numpy arrays of shape (num_traces, num_samples)
        # Pad/truncate to a common length if needed
        def to_matrix(traces):
            if len(traces) == 0:
                return np.empty((0, 0), dtype=np.float32)
            # Align lengths: take min length across traces for robust stacking
            min_len = min(len(t) for t in traces)
            if min_len == 0:
                return np.empty((0, 0), dtype=np.float32)
            return np.stack([t[:min_len] for t in traces], axis=0)

        G1 = to_matrix(group1_traces)
        G2 = to_matrix(group2_traces)

        if G1.size == 0 or G2.size == 0:
            print(f"Skipping TVLA for batch {batch_idx} (one group empty after alignment).")
            continue

        # Run TVLA on in-memory matrices
        TVLA.run_arrays(G1, G2, f"{bit}_{test}_batch{batch_idx}", order)

if __name__ == "__main__":
    test = int(input("Test: "))
    order = int(input("Attack Order: "))
    if test in (3, 4):
        byte = int(input("Comparison byte value: "))
        run_test(byte, test, order, batch_size=200, max_files=5000)
    else:
        bit = int(input("Bit: "))
        run_test(bit, test, order, batch_size=200, max_files=5000)
        

        
