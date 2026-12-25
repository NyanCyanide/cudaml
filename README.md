# cudaml

A CIFAR-10 image classifier trained and run in plain C + CUDA, with no ML libraries.
The forward pass, gradients and optimizer are all hand-written.

![What we did](docs/images/01-what-we-did.png)

It sorts 32x32 colour photos into 10 classes: airplane, automobile, bird, cat, deer, dog,
frog, horse, ship and truck. The network has 6 conv layers and 1 linear layer. It reaches
**87.28% test accuracy** after 40 epochs, which took 23 minutes on a Colab T4.

You need an NVIDIA GPU and `nvcc` (the CUDA toolkit). Macs can't run CUDA; use Colab, below.

For the full explanation of the code and of CUDA itself, read **[STUDY.md](STUDY.md)**.

## Files

```
cifar10/cifar.cu                  the model, training and inference
cifar10/get_data.sh               downloads the dataset
cifar10/model.bin                 trained weights
cifar10/cifar_cuda.ipynb          Colab notebook
cifar10/cifar_cuda_output.ipynb   the same notebook with saved outputs
docs/                             diagrams (HTML) and their screenshots
STUDY.md                          detailed explanation of CUDA and the code
```

## How it works, in pictures

**1. A GPU is many small processors.** A GPU contains SMs. An SM runs blocks, a block is
split into warps of 32, and a warp is made of threads.

![GPU, SM, block, warp, thread](docs/images/02-gpu-hierarchy.png)

**2. Every thread runs the same code but gets a different number.** That number, built from
`blockIdx` and `threadIdx`, tells it which output to compute.

![Thread index](docs/images/03-thread-index.png)

**3. One thread computes one output.** Threads never write to the same place, so they can all
work at the same time.

![One thread, one output](docs/images/04-one-thread-one-output.png)

**4. The GPU spreads the blocks over its SMs.** When one block finishes, the next one starts.

![Block scheduling](docs/images/05-block-scheduling.png)

**5. A convolution works the same way.** One thread looks at one 3x3 window and writes one pixel.

![Convolution](docs/images/06-convolution.png)

**6. The network** stacks six convolutions and one linear layer.

![Network](docs/images/07-network.png)

**7. Training repeats one step:** predict, measure the error, work backwards, adjust the weights.

![Training step](docs/images/08-training-step.png)

The pictures are screenshots of [docs/diagrams.html](docs/diagrams.html), which you can open in a browser.

## Run on a machine with an NVIDIA GPU

```sh
cd cifar10
sh get_data.sh                 # 162 MB download
nvcc -O3 -o cifar cifar.cu
./cifar infer 42               # classify test image 42 (0-9999) with model.bin
./cifar train                  # train from scratch; overwrites model.bin
```

`infer` picks images from the dataset's test set by number; it does not read your own image files.

## Run on Google Colab from the terminal

These use the `colab` command. Always finish with `colab stop`: an open session keeps
using compute units.

Infer with the saved weights (from `cifar10/`):

```sh
colab new -s cifar --gpu T4
for f in cifar.cu get_data.sh model.bin; do colab upload -s cifar $f /content/$f; done
echo '!cd /content && sh get_data.sh && nvcc -O3 -o cifar cifar.cu && ./cifar infer 42' | colab exec -s cifar --timeout 300
colab stop -s cifar
```

Train from scratch, then download the new weights (from `cifar10/`):

```sh
colab new -s cifar --gpu T4
colab exec -s cifar --timeout 300 -f cifar_cuda.ipynb
colab download -s cifar /content/model.bin model.bin
colab stop -s cifar
```

You can also upload `cifar_cuda.ipynb` at colab.research.google.com, pick a GPU runtime and
choose Run all. The notebook contains its own copy of the code, so if you edit
`cifar.cu`, update the notebook too.

## Changing the training settings

Edit the `#define` lines at the top of `cifar.cu` (`EPOCHS`, `LR`, `BATCH`) and rebuild.
If you change the layer sizes, retrain: the old `model.bin` will no longer fit.
