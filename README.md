# Training one model with several processes (PyTorch DDP)

A very small learning project that splits the training of a tiny network across 2 or 4 processes on a CPU, to practise how training across several GPUs works.

**There are no GPUs here.** Each CPU process stands in for one GPU.

## What happens

1. `torchrun` starts the processes.
2. Each process gets its own slice of the same data (`DistributedSampler`).
3. PyTorch's `DistributedDataParallel` keeps the model the same in all of them by sharing the gradients (the corrections computed at each step).
4. The loss (how wrong the model is) is averaged across processes, and only the first one prints it.

## Run it

Tested on macOS, CPU only:

```bash
git clone https://github.com/abyyworld/ddp-distributed-training.git
cd ddp-distributed-training
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt

GLOO_SOCKET_IFNAME=lo0 OMP_NUM_THREADS=1 torchrun \
  --master_addr=127.0.0.1 --master_port=29500 --nproc_per_node=2 ddp_train.py
```

Change `--nproc_per_node=2` to `4` for four processes. You should see three lines, `epoch 0` to `epoch 2`, with the loss going down.

`GLOO_SOCKET_IFNAME=lo0` keeps the processes talking inside your own machine. On Linux that network is usually called `lo`, which was not tested.

The shorter `torchrun --standalone` command did not finish on the Mac used to check this page.

## What is real and what isn't

* The data is random numbers made up by the code. The task is to say whether they add up to more than zero.
* Nothing is measured for speed. This does not show that more processes train faster.
* Runs on one machine only.

The earlier version of this page: [docs/details.md](docs/details.md).

## Licence

There is no licence file yet.
