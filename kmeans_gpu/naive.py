import matplotlib.pyplot as plt
import numpy as np

# Parse results.out to extract data
def parse_results(file_path):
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
            sequential_t_total = sequential_t_alloc+float(lines[i + 4].split("=")[-1].strip().split()[0])
            seq_data.update({
                "total": sequential_t_total,
                "loop_average":sequential_t_total_avg
            })
        if "Naive GPU Kmeans" in line:
            block_size = int(lines[i - 14].split("=")[-1].strip())
            t_gpu_avg = float(lines[i + 13].split("=")[-1].strip().split()[0])
            t_transfers_avg = float(lines[i + 14].split("=")[-1].strip().split()[0])
            t_cpu_avg = float(lines[i + 12].split("=")[-1].strip().split()[0])
            t_naive_avg = float(lines[i + 9].split("=")[-1].strip().split()[0])
            t_total = float(lines[i + 8].split("=")[-1].strip().split()[0])
            t_alloc = float(lines[i + 2].split(":")[-1].strip().split()[0])
            t_alloc_gpu = float(lines[i + 4].split(":")[-1].strip().split()[0])
            t_get_gpu = float(lines[i + 6].split(":")[-1].strip().split()[0])
            t_naive_total = t_get_gpu+t_alloc_gpu+t_alloc+t_total

            gpu_data.append({
                "block_size": block_size,
                "t_gpu_avg": t_gpu_avg,
                "t_transfers_avg": t_transfers_avg,
                "t_cpu_avg": t_cpu_avg,
                "t_total": t_naive_total
            })
    return  seq_data, gpu_data

# File path to results.out
file_path = "results.out"
seq_data, gpu_data = parse_results(file_path)
# 1. Stacked Barplot
data_labels = ["Sequential"] + [f"Block {d['block_size']}" for d in gpu_data]
t_seq = [seq_data["loop_average"]] + [0 for _ in gpu_data]
t_gpu = [0]+[d["t_gpu_avg"] for d in gpu_data]
t_trasfer = [0] + [d["t_transfers_avg"] for d in gpu_data]
t_cpu = [0] + [d["t_cpu_avg"] for d in gpu_data]

x = np.arange(len(data_labels))
width = 0.5

plt.figure(figsize=(10, 6))
plt.bar(x, t_seq, width, label="sequential")
plt.bar(x, t_gpu, width, label="gpu execution time")
plt.bar(x, t_trasfer, width, bottom=t_gpu, label="Transfer time")
plt.bar(x, t_cpu, width, bottom=np.array(t_gpu) + np.array(t_trasfer), label="cpu execution time")

plt.xticks(x, data_labels)
plt.ylabel("Time (ms)")
plt.title("Time Metrics for Sequential and GPU KMeans(loop average)")
plt.legend()
plt.grid(axis="y", linestyle="--", alpha=0.7)
plt.tight_layout()
plt.savefig("stacked_barplot.png")
plt.close()

# 1. Stacked Barplot
data_labels = [f"Block {d['block_size']}" for d in gpu_data]
t_gpu = [d["t_gpu_avg"] for d in gpu_data]
t_trasfer = [d["t_transfers_avg"] for d in gpu_data]
t_cpu =[d["t_cpu_avg"] for d in gpu_data]

x = np.arange(len(data_labels))
width = 0.5

plt.figure(figsize=(10, 6))
plt.bar(x, t_gpu, width, label="gpu execution time")
plt.bar(x, t_trasfer, width, bottom=t_gpu, label="Transfer time")
plt.bar(x, t_cpu, width, bottom=np.array(t_gpu) + np.array(t_trasfer), label="cpu execution time")

plt.xticks(x, data_labels)
plt.ylabel("Time (ms)")
plt.title("Time Metrics for GPU KMeans(loop average)")
plt.legend()
plt.grid(axis="y", linestyle="--", alpha=0.7)
plt.tight_layout()
plt.savefig("stacked_barplot_gpu.png")
plt.close()

# 2. Speedup Line Plot
block_sizes = [d["block_size"] for d in gpu_data]
naive_gpu_t_loop_avg = [d["t_total"] for d in gpu_data]  # Assume equal loop avg for all blocks (adjust if needed)
speedups = [seq_data["total"] / naive_gpu_t_loop_avg[i] for i in range(len(naive_gpu_t_loop_avg))]

# Create evenly spaced x-axis values
x_positions = np.arange(len(block_sizes))

plt.figure(figsize=(8, 5))

# Plot line with markers
plt.plot(x_positions, speedups, marker="o", color="skyblue", label="Speedup")

# Set xticks to match block sizes
plt.xticks(x_positions, block_sizes)
plt.xlabel("Block Size")
plt.ylabel("Speedup")
plt.title("Speedup of GPU KMeans Relative to Sequential")
plt.grid(axis="y", linestyle="--", alpha=0.7)
plt.tight_layout()

# Save the plot as an image
plt.savefig("speedup_lineplot.png")
plt.close()