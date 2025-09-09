import matplotlib.pyplot as plt
import numpy as np

# Parse results.out to extract data
def parse_results(file_path, algorithm_name):
    with open(file_path, "r") as file:
        lines = file.readlines()

    sequential_t_total = None
    gpu_data = []
    seq_data = {}

    for i, line in enumerate(lines):
        line = line.strip()

        if "Sequential Kmeans" in line:
            sequential_t_total_avg = float(lines[i + 5].split("=")[-1].strip().split()[0])
            sequential_t_alloc = float(lines[i + 2].split(":")[-1].strip().split()[0])
            sequential_t_total = sequential_t_alloc + float(lines[i + 4].split("=")[-1].strip().split()[0])
            seq_data.update({
                "total": sequential_t_total,
                "loop_average": sequential_t_total_avg
            })
        if algorithm_name in line:
            if algorithm_name == "Transpose GPU Kmeans":
                block_size = int(lines[i - 3].split("=")[-1].strip())
            else:
                block_size = int(lines[i - 14].split("=")[-1].strip())
            t_gpu_avg = float(lines[i + 13].split("=")[-1].strip().split()[0])
            t_transfers_avg = float(lines[i + 14].split("=")[-1].strip().split()[0])
            t_cpu_avg = float(lines[i + 12].split("=")[-1].strip().split()[0])
            t_naive_avg = float(lines[i + 9].split("=")[-1].strip().split()[0])
            t_total = float(lines[i + 8].split("=")[-1].strip().split()[0])
            t_alloc = float(lines[i + 2].split(":")[-1].strip().split()[0])
            t_alloc_gpu = float(lines[i + 4].split(":")[-1].strip().split()[0])
            t_get_gpu = float(lines[i + 6].split(":")[-1].strip().split()[0])
            t_naive_total = t_get_gpu + t_alloc_gpu + t_alloc + t_total

            gpu_data.append({
                "block_size": block_size,
                "t_gpu_avg": t_gpu_avg,
                "t_transfers_avg": t_transfers_avg,
                "t_cpu_avg": t_cpu_avg,
                "t_total": t_naive_total
            })
    return seq_data, gpu_data

# File paths for naive and transposed results
file_path_naive = "results.out"
file_path_transposed = "results_transpose.out"

seq_data_naive, gpu_data_naive = parse_results(file_path_naive, "Naive GPU Kmeans")
seq_data_transposed, gpu_data_transposed = parse_results(file_path_transposed, "Transpose GPU Kmeans")

# 1. Stacked Barplot
data_labels = [f"Block {d['block_size']}" for d in gpu_data_naive]
t_gpu_naive = [d["t_gpu_avg"] for d in gpu_data_naive]
t_gpu_transposed = [d["t_gpu_avg"] for d in gpu_data_transposed]
t_transfer = [d["t_transfers_avg"] for d in gpu_data_naive]
t_cpu = [d["t_cpu_avg"] for d in gpu_data_naive]

x = np.arange(len(data_labels))
width = 0.35

plt.figure(figsize=(12, 6))
plt.bar(x - width/2, t_gpu_naive, width, label="GPU Naive")
plt.bar(x - width/2, t_transfer, width, bottom=t_gpu_naive, label="Transfer Naive")
plt.bar(x - width/2, t_cpu, width, bottom=np.array(t_gpu_naive) + np.array(t_transfer), label="CPU Naive")

plt.bar(x + width/2, t_gpu_transposed, width, label="GPU Transposed")
plt.bar(x + width/2, t_transfer, width, bottom=t_gpu_transposed, label="Transfer Transposed")
plt.bar(x + width/2, t_cpu, width, bottom=np.array(t_gpu_transposed) + np.array(t_transfer), label="CPU Transposed")

plt.xticks(x, data_labels)
plt.ylabel("Time (ms)")
plt.title("Comparison of Naive and Transposed GPU KMeans (loop average)")
plt.legend()
plt.grid(axis="y", linestyle="--", alpha=0.7)
plt.tight_layout()
plt.savefig("stacked_barplot_comparison_naive_transposed.png")
plt.close()

# 2. Speedup Line Plot
block_sizes_naive = [d["block_size"] for d in gpu_data_naive]
block_sizes_transposed = [d["block_size"] for d in gpu_data_transposed]

speedups_naive = [seq_data_naive["total"] / d["t_total"] for d in gpu_data_naive]
speedups_transposed = [seq_data_naive["total"] / d["t_total"] for d in gpu_data_transposed]

x_positions = np.arange(len(block_sizes_naive))

plt.figure(figsize=(8, 5))
plt.plot(x_positions, speedups_naive, marker="o", color="skyblue", label="Naive")
plt.plot(x_positions, speedups_transposed, marker="x", color="orange", label="Transposed")

plt.xticks(x_positions, block_sizes_naive)
plt.xlabel("Block Size")
plt.ylabel("Speedup")
plt.title("Speedup Comparison of Naive and Transposed GPU KMeans")
plt.legend()
plt.grid(axis="y", linestyle="--", alpha=0.7)
plt.tight_layout()
plt.savefig("speedup_comparison.png")
plt.close()
