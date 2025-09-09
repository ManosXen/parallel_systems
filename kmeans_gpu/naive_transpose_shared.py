import matplotlib.pyplot as plt
import numpy as np

# Parse results.out to extract data
def parse_results(file_path):
    with open(file_path, "r") as file:
        lines = file.readlines()

    sequential_t_total = None
    sequential_t_total_avg = None
    seq_data = {}
    gpu_data = {
        "shared": [],
        "naive": [],
        "transpose": []
    }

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

        if "Shared GPU Kmeans" in line:
            block_size = int(lines[i - 3].split("=")[-1].strip())
            t_gpu_avg = float(lines[i + 13].split("=")[-1].strip().split()[0])
            t_transfers_avg = float(lines[i + 14].split("=")[-1].strip().split()[0])
            t_cpu_avg = float(lines[i + 12].split("=")[-1].strip().split()[0])
            t_shared_avg = float(lines[i + 9].split("=")[-1].strip().split()[0])
            t_total = float(lines[i + 8].split("=")[-1].strip().split()[0])
            t_alloc = float(lines[i + 2].split(":")[-1].strip().split()[0])
            t_alloc_gpu = float(lines[i + 4].split(":")[-1].strip().split()[0])
            t_get_gpu = float(lines[i + 6].split(":")[-1].strip().split()[0])
            t_shared_total = t_get_gpu+t_alloc_gpu+t_alloc+t_total
            gpu_data["shared"].append({
                "block_size": block_size,
                "t_gpu_avg": t_gpu_avg,
                "t_transfers_avg": t_transfers_avg,
                "t_cpu_avg": t_cpu_avg,
                "t_total": t_shared_total
            })

        if "Naive GPU Kmeans" in line:
            block_size = int(lines[i - 3].split("=")[-1].strip())
            t_gpu_avg = float(lines[i + 13].split("=")[-1].strip().split()[0])
            t_transfers_avg = float(lines[i + 14].split("=")[-1].strip().split()[0])
            t_cpu_avg = float(lines[i + 12].split("=")[-1].strip().split()[0])
            t_naive_avg = float(lines[i + 9].split("=")[-1].strip().split()[0])
            t_total = float(lines[i + 8].split("=")[-1].strip().split()[0])
            t_alloc = float(lines[i + 2].split(":")[-1].strip().split()[0])
            t_alloc_gpu = float(lines[i + 4].split(":")[-1].strip().split()[0])
            t_get_gpu = float(lines[i + 6].split(":")[-1].strip().split()[0])
            t_naive_total = t_get_gpu+t_alloc_gpu+t_alloc+t_total

            gpu_data["naive"].append({
                "block_size": block_size,
                "t_gpu_avg": t_gpu_avg,
                "t_transfers_avg": t_transfers_avg,
                "t_cpu_avg": t_cpu_avg,
                "t_total": t_naive_total
            })

        if "Transpose GPU Kmeans" in line:
            block_size = int(lines[i - 3].split("=")[-1].strip())
            t_gpu_avg = float(lines[i + 13].split("=")[-1].strip().split()[0])
            t_transfers_avg = float(lines[i + 14].split("=")[-1].strip().split()[0])
            t_cpu_avg = float(lines[i + 12].split("=")[-1].strip().split()[0])
            t_transpose_avg = float(lines[i + 9].split("=")[-1].strip().split()[0])
            t_total = float(lines[i + 8].split("=")[-1].strip().split()[0])
            t_alloc = float(lines[i + 2].split(":")[-1].strip().split()[0])
            t_alloc_gpu = float(lines[i + 4].split(":")[-1].strip().split()[0])
            t_get_gpu = float(lines[i + 6].split(":")[-1].strip().split()[0])
            t_transpose_total = t_get_gpu+t_alloc_gpu+t_alloc+t_total

            gpu_data["transpose"].append({
                "block_size": block_size,
                "t_gpu_avg": t_gpu_avg,
                "t_transfers_avg": t_transfers_avg,
                "t_cpu_avg": t_cpu_avg,
                "t_total": t_transpose_total
            })

    return seq_data, gpu_data

# File path to results.out
file_path = "./results.out"
seq_data, gpu_data = parse_results(file_path)

# 1. Stacked Barplot (Shared, Naive, and Transpose)
data_labels = [f"Block {d['block_size']}" for d in gpu_data["shared"]]
x = np.arange(len(data_labels))
width = 0.25  # Adjust bar width to fit all datasets

# Extract times for Shared, Naive, and Transpose
t_gpu_shared = [d["t_gpu_avg"] for d in gpu_data["shared"]]
t_transfer_shared = [d["t_transfers_avg"] for d in gpu_data["shared"]]
t_cpu_shared = [d["t_cpu_avg"] for d in gpu_data["shared"]]

t_gpu_naive = [d["t_gpu_avg"] for d in gpu_data["naive"]]
t_transfer_naive = [d["t_transfers_avg"] for d in gpu_data["naive"]]
t_cpu_naive = [d["t_cpu_avg"] for d in gpu_data["naive"]]

t_gpu_transpose = [d["t_gpu_avg"] for d in gpu_data["transpose"]]
t_transfer_transpose = [d["t_transfers_avg"] for d in gpu_data["transpose"]]
t_cpu_transpose = [d["t_cpu_avg"] for d in gpu_data["transpose"]]

# Plot bars
plt.figure(figsize=(12, 8))

# Shared
#plt.bar(x - width, t_gpu_shared, width, label="Shared: GPU Time")
#plt.bar(x - width, t_transfer_shared, width, bottom=t_gpu_shared, label="Shared: Transfer Time")
#plt.bar(x - width, t_cpu_shared, width, bottom=np.array(t_gpu_shared) + np.array(t_transfer_shared), label="Shared: CPU Time")

# Naive
plt.bar(x, t_gpu_naive, width, label="Naive: GPU Time")
plt.bar(x, t_transfer_naive, width, bottom=t_gpu_naive, label="Naive: Transfer Time")
plt.bar(x, t_cpu_naive, width, bottom=np.array(t_gpu_naive) + np.array(t_transfer_naive), label="Naive: CPU Time")

# Transpose
#plt.bar(x + width, t_gpu_transpose, width, label="Transpose: GPU Time")
#plt.bar(x + width, t_transfer_transpose, width, bottom=t_gpu_transpose, label="Transpose: Transfer Time")
#plt.bar(x + width, t_cpu_transpose, width, bottom=np.array(t_gpu_transpose) + np.array(t_transfer_transpose), label="Transpose: CPU Time")

# Customize plot
plt.xticks(x, data_labels)
plt.ylabel("Time (ms)")
plt.title("Shared, Naive, and Transpose Kmeans {1024,32,64,10}")
plt.legend()
plt.grid(axis="y", linestyle="--", alpha=0.7)
plt.tight_layout()
plt.savefig("stacked_barplot_gpu_all_versions.png")
plt.close()

# 2. Speedup Line Plot
sequential_t_total = seq_data["total"]
block_sizes = [d["block_size"] for d in gpu_data["shared"]]
speedup_shared = [sequential_t_total / d["t_total"] for d in gpu_data["shared"]]
speedup_naive = [sequential_t_total / d["t_total"] for d in gpu_data["naive"]]
speedup_transpose = [sequential_t_total / d["t_total"] for d in gpu_data["transpose"]]

# Create evenly spaced x-axis values
x_positions = np.arange(len(block_sizes))

plt.figure(figsize=(10, 6))

# Plot speedup lines
plt.plot(x_positions, speedup_shared, marker="o", label="Shared Speedup", color="blue")
plt.plot(x_positions, speedup_naive, marker="o", label="Naive Speedup", color="green")
plt.plot(x_positions, speedup_transpose, marker="o", label="Transpose Speedup", color="orange")

# Customize plot
plt.xticks(x_positions, block_sizes)
plt.xlabel("Block Size")
plt.ylabel("Speedup")
plt.title("Speedup Comparison: Shared, Naive, and Transpose {1024,32,64,10}")
plt.legend()
plt.grid(axis="y", linestyle="--", alpha=0.7)
plt.tight_layout()
plt.savefig("speedup_lineplot_all_versions.png")
plt.close()