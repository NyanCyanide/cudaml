# Study guide: CUDA and this project

This explains how CUDA runs code in parallel, using the real kernels in this repo.
For how to run things, see [README.md](README.md).

1. [What we did](#1-what-we-did)
2. [CPU and GPU: who does what](#2-cpu-and-gpu-who-does-what)
3. [GPU, SM, block, warp, thread](#3-gpu-sm-block-warp-thread)
4. [What a kernel is](#4-what-a-kernel-is)
5. [The index variables](#5-the-index-variables)
6. [One thread, one output](#6-one-thread-one-output)
7. [How blocks reach the SMs](#7-how-blocks-reach-the-sms)
8. [Convolution](#8-convolution)
9. [The network](#9-the-network)
10. [One training step](#10-one-training-step)
11. [Every kernel](#11-every-kernel)
12. [How we checked it](#12-how-we-checked-it)
13. [What could be faster](#13-what-could-be-faster)
14. [Glossary](#14-glossary)

## 1. What we did

![What we did](docs/images/01-what-we-did.png)

We built a classifier for CIFAR-10: small colour photos in 10 classes.

1. **First version.** Three conv layers reached 79.64%.
2. **Final version.** The goal was 80-90%. Three changes took it to 87.28%:
   - six conv layers instead of three;
   - random shifts of up to 4 pixels, on top of the random flips, so the network rarely sees
     exactly the same picture twice;
   - 40 epochs, with a learning rate that shrinks smoothly from 0.01 towards 0.

The three were changed together, so we don't know how much each one contributed.

All training ran on a Tesla T4 GPU in Google Colab, because Macs can't run CUDA.

## 2. CPU and GPU: who does what

A `.cu` file mixes two kinds of code. `nvcc` compiles ordinary functions for the CPU
(the *host*) and functions marked `__global__` or `__device__` for the GPU (the *device*).

| | CPU | GPU |
|---|---|---|
| Good at | a few complicated tasks | the same simple task, a huge number of times |
| In this repo | read files, shuffle, build batches, print | all the network maths |
| Memory | normal RAM (`malloc`) | its own memory (`cudaMalloc`) |

The two memories are separate, so data must be copied:

```c
cudaMalloc(&x, bytes);                                  // reserve GPU memory
cudaMemcpy(x, images, bytes, cudaMemcpyHostToDevice);   // CPU -> GPU
cudaMemcpy(probs, p, bytes, cudaMemcpyDeviceToHost);    // GPU -> CPU
```

Copies are slow compared with the GPU's own memory. That is why the weights stay on the GPU
during training, and only images, labels and the final probabilities travel.

## 3. GPU, SM, block, warp, thread

![GPU hierarchy](docs/images/02-gpu-hierarchy.png)

Some of these are **hardware** and some are **ways of grouping work**.

| Name | What it is | Who decides | On a T4, in this repo |
|---|---|---|---|
| GPU | the whole chip | hardware | 2,560 CUDA cores |
| SM | streaming multiprocessor, an independent processor | hardware | 40 SMs with 64 cores each |
| Grid | all the blocks of one kernel launch | you | 1 to 36,896 blocks |
| Block | a group of threads that stays on one SM | you | 256 threads |
| Warp | 32 threads that execute together | hardware | 8 per block |
| Thread | one run of the kernel code | you choose how many | up to 9,445,376 per launch |

**SM.** Each SM has its own cores, registers and schedulers. It can hold at most 1,024 threads
at once on a T4, which is 4 of our 256-thread blocks. It holds more threads than it has cores
on purpose: when one warp is waiting for memory, the SM switches to another that is ready.

**Block.** A block is placed on one SM and never moves. Threads in the same block could share
fast on-chip memory (`__shared__`) and wait for each other (`__syncthreads()`). Our kernels
need neither, so here a block is simply a chunk of 256 threads.

**Warp.** The threads of a warp run the same instruction at the same time on different data.
If an `if` sends some of them one way and some another, the warp has to run both paths, one
after the other. This is called *divergence*. Our kernels have only small `if`s, such as the
image-edge check, so they lose little to it.

**Thread.** A GPU thread is very light, unlike a CPU thread. Launching two million is normal.

## 4. What a kernel is

A kernel is a function that runs on the GPU, once per thread. This is one of the
simplest in `cifar.cu`. It passes the error back through the last layer:

```c
__global__ void linear_error(const float *d, const float *W, float *din, int B) {
    int t = THREAD_ID; if (t >= B * FEAT) return;      // 1. who am I? is there work for me?
    float s = 0;
    for (int j = 0; j < OUT; j++)                      // 2. t / FEAT = image, t % FEAT = feature
        s += d[t / FEAT * OUT + j] * W[t % FEAT * OUT + j];   // 3. do the maths
    din[t] = s;                                        // 4. write my one result
}
```

Every kernel here follows the same four steps. Notice there is **no loop over images or
features**. On a CPU there would be three nested loops; here the two outer loops have become
threads, and only the inner sum remains.

The CPU starts it with triple angle brackets:

```c
linear_error<<<number_of_blocks, threads_per_block>>>(dp, W[CONVS], da[CONVS], B);
```

A macro in the code fills in both numbers, rounding the block count up:

```c
#define BLOCKS(n) (((n) + 255) / 256), 256
linear_error<<<BLOCKS(B * FEAT)>>>(...)   // 64 * 2048 = 131072 threads -> 512 blocks of 256
```

Rounding up can create spare threads. `output_error` needs 64 × 10 = 640 threads but
gets 3 blocks, or 768. The extra 128 stop at `if (t >= ...) return`. Without that line they
would write outside the array.

A launch returns immediately and the CPU carries on. Kernels still run in the order they were
launched, and `cudaMemcpy` to the CPU waits until they are done.

## 5. The index variables

CUDA gives every thread some built-in variables:

| Variable | Meaning | Range in our kernels |
|---|---|---|
| `threadIdx.x` | my position inside my block | 0 to 255 |
| `blockIdx.x` | my block's position in the grid | 0 to number of blocks - 1 |
| `blockDim.x` | threads per block | 256 |
| `gridDim.x` | number of blocks | not used by us |

They also have `.y` and `.z` for 2D and 3D layouts. We use only `.x` and work out rows and
columns ourselves.

`threadIdx.x` alone is not unique, because every block has a thread 5. Combining it with the
block number is:

```c
#define THREAD_ID (blockIdx.x * blockDim.x + threadIdx.x)
```

![Thread index](docs/images/03-thread-index.png)

It is like a street address: `blockIdx` is the building, `blockDim` is how many flats each
building has, and `threadIdx` is the flat.

**From one number to a position.** Arrays are stored as one long line, row after row. For
`din[image][feature]` with 2,048 features per image:

- `t / 2048` is the image (how many full rows come before me);
- `t % 2048` is the feature (how far along my row I am).

Thread 4613 therefore gets image 2, feature 517, and `2 * 2048 + 517 = 4613` takes you back.

## 6. One thread, one output

![One thread, one output](docs/images/04-one-thread-one-output.png)

This is the main design rule of the repo: **give each output number its own thread.**

The alternative is one thread per *input*, which adds its contribution to many outputs. Then
two threads can update the same number at once, and one update gets lost. That is a *race
condition*, and avoiding it needs slower atomic operations. If each thread reads many values
but writes only its own, races cannot happen.

Two variations:

- `linear_softmax` uses one thread per **image**, which writes all 10 of that
  image's probabilities.
- `relu_pool_error` uses one thread per **pooling window**, which writes to one pixel in its
  own window. Windows don't overlap, so this is safe too.

## 7. How blocks reach the SMs

![Block scheduling](docs/images/05-block-scheduling.png)

The first CIFAR-10 convolution launches 8,192 blocks, but a T4 can hold about 160 at a time
(40 SMs × 4). The rest wait. As each block finishes, the hardware gives that SM another.

So there are three levels of parallelism:

1. **SMs** work on different blocks at the same time.
2. **Warps** inside an SM take turns, which hides time spent waiting for memory.
3. **Threads** inside a warp run together, 32 at a time.

"40,960 threads loaded" does not mean 40,960 calculations in the same instant. The T4 has
2,560 cores, and the loaded threads share them.

Blocks run in no fixed order, so a kernel must never depend on another block finishing first.

## 8. Convolution

![Convolution](docs/images/06-convolution.png)

A convolution slides a small filter over the image. Each output pixel is a weighted sum of the
3x3 window around it, over all input channels. One thread handles one output pixel.

Data is stored as `[image][channel][y][x]`, so the thread number is unpacked from the right:

```c
int x = t % S, y = t / S % S, o = t / (S * S) % O, i = t / (S * S * O);
```

`S` is the image width and height, and `O` the number of output channels. Windows at the edge
stick out of the image; those positions are skipped, which is the same as padding with zeros.

After each convolution, `relu_pool` does two things:

- **ReLU** turns negative numbers into 0, which lets the network learn more than straight lines.
- **Max pooling** keeps only the largest value of each 2x2 window and halves the image size.
  It happens after every second conv layer; the others use a 1x1 window, meaning no pooling.

## 9. The network

Six conv layers and one linear layer, with 307,498 weights in total.

![Network](docs/images/07-network.png)

The threads column shows how the work changes shape. Early layers have many threads doing a
little each. Later ones have fewer threads doing more each.

The last layer gives 10 scores, and **softmax** turns them into probabilities that add up to 1.
The highest is the prediction.

## 10. One training step

![Training step](docs/images/08-training-step.png)

1. **Forward.** Run 64 images through the network to get probabilities.
2. **Loss.** Measure how wrong they are: `-log(probability of the right answer)`. The CPU
   does this only to print progress; the GPU doesn't need the value.
3. **Backward.** Start from the output error, `probability - correct answer`, and pass it back
   through each layer using the chain rule. This tells every weight how it affected the error.
4. **Update.** Move each weight a little in the direction that reduces the error.

The update is:

```c
V[t] = MOM * V[t] - lr * s;     // s = gradient + a small pull towards zero (weight decay)
W[t] += V[t];                   // momentum: keep some of the previous movement
```

**Order matters.** The error must be passed back through a layer *before* that layer's weights
are updated, because it has to use the weights that made the prediction.

**Splitting the conv gradient.** One weight's gradient is a sum over every pixel of every
image. The first layer has only 896 weights, so one thread per weight would mean 896 threads
with about 65,000 additions each: far too few threads for a GPU. Instead, `conv_grad` uses one
thread per *(image, weight)* pair, and `update` adds up the 64 images. That gives 64 times more
threads, each with 64 times less work.

An epoch is one pass over the 50,000 training images: 781 steps.

## 11. Every kernel

`cifar10/cifar.cu`

| Kernel | One thread per | Threads for 64 images |
|---|---|---|
| `conv` | output pixel | 524,288 to 2,097,152 |
| `relu_pool` | pooled pixel | 131,072 to 2,097,152 |
| `linear_softmax` | image | 64 |
| `output_error` | image and class | 640 |
| `linear_error` | image and feature | 131,072 |
| `linear_grad` | image and weight | 1,311,360 |
| `relu_pool_error` | pooled pixel | 131,072 to 2,097,152 |
| `conv_error` | input pixel | 262,144 to 2,097,152 |
| `conv_grad` | image and weight | 57,344 to 9,445,376 |
| `update` | weight | 896 to 147,584 |

These are the threads that do work, before rounding up to whole blocks.

## 12. How we checked it

Hand-written gradients are easy to get wrong, and a network can still learn a little with wrong
ones. So we compared our gradients with a numerical estimate: move one weight slightly
up and down, and see how much the loss changes.

```
gradient ≈ (loss(w + e) - loss(w - e)) / (2e)
```

We did this for 200 weights in each of the 7 layers. The largest difference was 1.35%. Some
difference is expected, because the estimate itself is not exact.

Accuracy is always measured on 10,000 test images that are never used for training. The results
quoted are from the last epoch, not the best one.

## 13. What could be faster

The code is written to be easy to read. Known ways to speed it up, none of them tried here:

- **Use a library.** cuBLAS and cuDNN have highly tuned matrix and convolution kernels.
- **Reuse memory reads.** Neighbouring threads load the same pixels and weights. Shared memory
  would let a block load them once.
- **Copy less.** All the images could stay on the GPU instead of being sent batch by batch.
- **Split the linear layer.** `linear_softmax` uses just 64 threads, so most of the GPU is idle
  while it runs.

## 14. Glossary

| Word | Meaning |
|---|---|
| Host / device | the CPU / the GPU |
| Kernel | a function that runs on the GPU, once per thread |
| Grid | all blocks of one launch |
| SM | streaming multiprocessor, one of the GPU's processors |
| Warp | 32 threads that execute together |
| Global memory | the GPU's large main memory, where our arrays live |
| Registers | tiny, very fast storage for each thread's own variables, like `s` and `t` |
| Race condition | two threads writing the same place, giving unpredictable results |
| Batch | images processed together, 64 here |
| Epoch | one pass over all training images |
| Gradient | how much the error changes when a weight changes |
| Learning rate | how big each weight update is |

More: [NVIDIA CUDA documentation](https://docs.nvidia.com/cuda/cuda-programming-guide/)
