<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/NEOPIC-framework/neopic/main/doc/logo/neopic_logo_dark.svg">
    <img alt="NEOPIC" src="https://raw.githubusercontent.com/NEOPIC-framework/neopic/main/doc/logo/neopic_logo_light.svg" width="360">
  </picture>
</p>

---

This repository contains implementations, experimental scripts, and documentation related to **[NEOPIC](https://arxiv.org/abs/2610.40528)** — a framework for learning the field operator in particle-based methods applied to kinetic plasma simulations.

---

## Installation

### ✅ Base Environment

- Python 
- OpenMPI
- CUDA 
- PyTorch  
- Python dependencies listed in [requirements.txt](requirements.txt)

### 🔧 Code Setup Instructions

```bash
# Create and activate virtual environment
export NEOPIC_VENV=<venv path>
python3 -m venv $NEOPIC_VENV
source $NEOPIC_VENV/bin/activate

# Clone the repository
git clone https://github.com/NEOPIC-framework/neopic.git
cd neopic

# Install dependencies
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

# Optional: Install the package in editable mode
python -m pip install -e .
```
**Note**: To install the environment on [JURECA-DC](https://apps.fz-juelich.de/jsc/hps/jureca/index.html) follow the instructions in [env/README.md](./env/README.md#jureca-dc-tested-setup).

### 🧪 Regression tests

Every PR that changes the code should pass the GPU regression tests in [tests/regression](tests/regression/README.md). The test data (checkpoints, inputs, baselines) is downloaded automatically from the Hugging Face dataset [NEOPIC-framework/neopic-regression](https://huggingface.co/datasets/NEOPIC-framework/neopic-regression).

---

## 🚀 Distributed Data Parallel (DDP) Training

Model training can be accelerated using **Distributed Data Parallel (DDP)**, implemented with [PyTorch DDP](https://pytorch.org/docs/stable/notes/ddp.html#distributed-data-parallel). The model is replicated across GPUs, trained in parallel on different data samples, and synchronized at each step.

### 🔧 Enable DDP in Configuration

Edit your `config.yaml` to include:

```yaml
parallel_strategy:
  ddp: True              # Enable Distributed Data Parallel
  gpus_per_node: 4       # Number of GPUs per node
```

## Particle Sharding (TP)

For NEOPIC data can be parallelised along particle dimension (tensor parallel/ input sharding) in addition to time step dimension which is parallelised with DDP as `(timestep/dp_ranks, channels, nparticle/tp_ranks)` 

### 🔧 Enable DDP + TP in Configuration
Edit your `config.yaml` to include:

```yaml
parallel_strategy:
  ddp: true     # Distributed Data Parallel
  tp : true     # Tensor Parallel(Only for PIC-DSE)
  tp_size: 2    # must be divisible by nParticle          
  gpus_per_node: 4
```
### 🖥️ Launching Distributed Jobs via SLURM

Distributed jobs can be launched using `torchrun` within a SLURM environment:

```bash
##### Network parameters #####
MASTER_ADDR=$(scontrol show hostnames $SLURM_JOB_NODELIST | head -n 1)
MASTER_PORT=6000
GPUS_PER_NODE=4

###### JSC System specifics #####
export SRUN_CPUS_PER_TASK=${SLURM_CPUS_PER_TASK}
export CUDA_VISIBLE_DEVICES=0,1,2,3
export OMP_NUM_THREADS=1
export NCCL_SOCKET_IFNAME=ib0
MASTER_ADDR="${MASTER_ADDR}i"

srun python -u -m torch.distributed.run   \
    --nproc_per_node $GPUS_PER_NODE   \
    --nnodes $SLURM_JOB_NUM_NODES  \
    --node_rank $SLURM_PROCID   \
    --rdzv_endpoint $MASTER_ADDR:$MASTER_PORT \
    --rdzv_backend c10d    \
    --rdzv_conf=is_host=$(if ((SLURM_NODEID)); then echo False; else echo True; fi)  \
    --max_restarts 0     \
    --tee 3 \
    $python_file  
```

## 🔍 Profiling 

To enable profiling using Nsight systems or Torch profiler add a `profile` section into the config:

```bash
profile:
  enableProfiler: True
  profiler: nsys               # or torch
  profileDir: profileLog
  evalOnly: false             # profile only inference using torch profiler 
  input_shape: [1,3,10000]    # relevant only if eval_only=true
  use_amp: 1                  # enable mixed precision
  benchmark: true             # run profiling in benchmark mode
  compile_eval: 1             # use torch.compile on model inference
  compile_train: 0            # use torch.compile on training (set to 1, if compile_eval=0)
  comipile_mode: default      # compiler mode 
```


## Paper, Code, Models

To reproduce the results of the original NEOPIC paper ([arXiv:2610.40528](https://arxiv.org/abs/2610.40528)) use tags `neopic-arxiv-v1` and `neopic-arxiv-v1-nufft`. The configurations used for the NEOPIC papers are available in `config/neopic_paper/` in the corresponding Git tags.

The results are not reproduced exactly by the current codebase due to two implementation differences:

- **Position normalization**: Normalized positions are mapped using 2π instead of 6.28.

- **Fourier mode ordering**: The 2D Fourier modes of the Vandermonde transform are ordered consistently with the NUFFT implementation, without the previous x/y permutation.

**Numerical precision**: the paper results used TF32 for NEOPIC inference, which is also the default of the PIC evaluation on GPUs that support it (`tf32: true` in the `eval` section of the config). Set `tf32: false` for full FP32 inference, as in the regression tests.

## Citing

If you use this code, please cite:

```bibtex
@misc{muralikrishnan2026neopic,
  title         = {{NEOPIC}: A Neural Operator Framework for Particle-based Kinetic Plasma Simulations},
  author        = {Muralikrishnan, Sriramkrishnan and John, Chelsea Maria and Kelling, Jeffrey and Bussmann, Michael and Speck, Robert and Gibbon, Paul},
  year          = {2026},
  eprint        = {2610.40528},
  archivePrefix = {arXiv}
}
```

## Acknowledgement

The project A Neural Operator Framework for Particle-based Kinetic Plasma Simulations - NEOPIC (INF funding code: ZT-I-PF-5-242) underlying this codebase is funded by the Initiative and Networking Fund of the Helmholtz Association in the framework of the Helmholtz AI project call.

## Logo

The NEOPIC logo was designed by Jeffrey Kelling (Helmholtz-Zentrum Dresden-Rossendorf).
