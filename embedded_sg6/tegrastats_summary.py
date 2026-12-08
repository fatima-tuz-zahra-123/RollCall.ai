"""Summarise a tegrastats log (Jetson CPU / GPU / RAM / temperature / power) into the OEL resource table.

    python embedded_sg6/tegrastats_summary.py runs/jetson_bench/tegrastats.log
"""
import json
import re
import sys


def parse(line):
    ram = re.search(r"RAM (\d+)/(\d+)MB", line)
    cpu = re.search(r"CPU \[([^\]]*)\]", line)
    gpu = re.search(r"GR3D_FREQ (\d+)%", line)
    power = re.search(r"VDD_IN (\d+)mW", line)
    temps = {k: float(v) for k, v in re.findall(r"(\w+)@(-?[\d.]+)C", line)}
    if not ram:
        return None
    cores = [int(c) for c in re.findall(r"(\d+)%@", cpu[1])] if cpu else []
    return {"ram_mb": int(ram[1]), "ram_total_mb": int(ram[2]),
            "cpu_pct": sum(cores) / len(cores) if cores else None,
            "gpu_pct": int(gpu[1]) if gpu else None,
            "temp_c": temps.get("tj", max(temps.values(), default=None)),
            "power_mw": int(power[1]) if power else None}


def summarise(lines):
    rows = [r for r in map(parse, lines) if r]
    col = lambda k: [r[k] for r in rows if r[k] is not None]
    mean = lambda v: round(sum(v) / len(v), 1) if v else None
    return {"samples_s": len(rows), "ram_total_mb": rows[0]["ram_total_mb"] if rows else None,
            "ram_peak_mb": max(col("ram_mb"), default=None), "ram_mean_mb": mean(col("ram_mb")),
            "cpu_mean_pct": mean(col("cpu_pct")), "cpu_peak_pct": max(col("cpu_pct"), default=None),
            "gpu_mean_pct": mean(col("gpu_pct")), "gpu_peak_pct": max(col("gpu_pct"), default=None),
            "temp_end_c": col("temp_c")[-1] if col("temp_c") else None, "temp_peak_c": max(col("temp_c"), default=None),
            "power_mean_mw": mean(col("power_mw"))}


if __name__ == "__main__":
    if len(sys.argv) < 2:  # self-check on a JetPack 6 style line
        s = ("12-08-2026 15:00:01 RAM 3456/7620MB (lfb 2x4MB) SWAP 0/3810MB (cached 0MB) "
             "CPU [10%@1510,20%@1510,30%@1510,40%@1510,off,off] GR3D_FREQ 45% cpu@48.5C soc2@47.1C tj@49.2C "
             "VDD_IN 7000mW/6900mW")
        out = summarise([s, s.replace("RAM 3456", "RAM 3600").replace("tj@49.2C", "tj@51C"), "garbage"])
        assert out["samples_s"] == 2 and out["ram_peak_mb"] == 3600 and out["cpu_mean_pct"] == 25.0, out
        assert out["gpu_mean_pct"] == 45 and out["temp_peak_c"] == 51.0 and out["temp_end_c"] == 51.0, out
        print("tegrastats_summary self-check: OK")
    else:
        print(json.dumps(summarise(open(sys.argv[1], errors="ignore")), indent=2))
