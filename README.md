# MathOptAI Hackathon at the 2027 Los Alamos Winter Grid School

For reference: Upload your hackathon results at
[this Google Drive folder](https://drive.google.com/drive/u/0/folders/1m5-kF1qbB2tv7IetHu9UsdTeE1OuvB_R)
(access permissions will be granted closer to the day of the hackathon).
When uploading data, please prefix your CSV files with your name or initials
to reduce the likelihood of overwriting somebody else's data!

### Agenda

0. Preparation: Follow the instructions below to install and test your
  Python and Julia dependencies. **Please complete this step before
  the hackathon!**
1. Brief introduction to MathOptAI: What does it mean to embed neural networks
  into optimization problems and why is it interesting?
2. Hacking time! Experiment with different network architectures, activation
  functions, and formulations on the MNIST example.
3. Demonstration (if time): Adversarial attack on CANOS-PF model
4. Wrap-up: Common pitfalls and interesting research directions

### Prerequisites
This tutorial assumes basic programming experience and basic familiarity with the
concept of mathematical optimization, where we implement an optimization model
in an algebraic modeling environment then solve it with a model-agnostic
solver. We will use the Python and Julia programming languages. Basic familiarity
with Python environments and packaging (i.e., `python -m venv ...` and `pip install ...`)
are assumed. Some understanding of Julia package management will be helpful,
but the instructions below hopefully give sufficient detail for anybody to follow.

The hackathon itself will require basic familiarity with the Julia programming
language. If you have not used Julia before, we recommend JuMP's
[Getting started with Julia](https://jump.dev/JuMP.jl/stable/tutorials/getting_started/getting_started_with_julia/#Getting-started-with-Julia)
tutorial.

**You will need a Google account to upload your hackathon results to the
[shared Google drive folder](https://drive.google.com/drive/u/0/folders/1m5-kF1qbB2tv7IetHu9UsdTeE1OuvB_R).**
This is not _required_ for participation, but it make the hackathon a bit more interactive and
allow us to crowd-source learnings from each others' experiments.

## Preparation
Please follow the instructions below to install all dependencies needed for
this hackathon. **Run the corresponding script(s) for each section to make
sure your dependencies are installed correctly!**

### Clone this repository

Before following any of the instructions below, you should clone this repository
with the following command:
```
git clone https://github.com/lanl-ansi/WGS2027-MathOptAI.git
```
Then navigate into the folder you just created:
```
cd WGS2027-MathOptAI
```
For the purpose of these instructions, we will assume you are running
code from the root of this repository. I.e., most of the relevant code
you will run will be in the `MNIST` folder under the working directory.
You may find it convenient, however, to navigate into `MNIST` and run
code from there instead.

### Install Python dependencies
We require the following Python dependencies:
1. Torch
2. TorchVision (only necessary for obtaining the MNIST data)

To install Python, turn on your computer. It is probably already installed.
Then follow the following instructions to install our dependencies:
1. Locate your Python executable. This is likely `python`, `python3`,
  or `python3.XX` depending on your OS and the Python version you would like to
  use. I will just refer to this executable as `python`.
2. Create a virtual environment for this package: `python -m venv env`
3. Activate the virtual environment:

| OS | Command |
| -  | -       |
| Windows (CMD) | `.\env\Scripts\activate.bat` |
| Windows (PowerShell) | `.\env\Scripts\Activate.ps1` |
| Mac/Linux | `source env/bin/activate` |

4. Pip-install dependencies: `pip install numpy torch torchvision`
5. Download the MNIST dataset of handwritten images:
  `python MNIST/download_mnist.py`. This downloads the dataset into
  an `MNIST` directory inside our existing `MNIST` directory.

> [!NOTE]
> Sometimes the sites that host the MNIST data go down temporarily.
> If this download step fails, please open an issue and I will distribute the
> data in some other way.

You should now have all necessary Python dependencies installed.
You should have a directory structure something like this:
```
.
├── env
├── LICENSE
├── MNIST
│   ├── download_mnist.py
│   ├── MNIST
│   ├── ...
│   └── train_mnist.py
├── ...
└── README.md
```

Now that all Python dependencies are installed, let's train a quick classifier
for MNIST digits to make sure everything is working.
To do this, run:
```
python MNIST/train_mnist.py
```
This will train a dense, fully-connected multi-layer perceptron
neural network with 4 hidden layers, 128 neurons per hidden layer, and Tanh
activation functions to classify the MNIST images as digits 0-9.
The script will save the Python/Torch object for the trained neural
network in a `.pt` file in the `MNIST/weights` subdirectory.
You should now have the following file:
```
.
└── MNIST
    └── weights
        └── mnist-tanh128nodes4layers.pt
```

### Install Julia dependencies
To install Julia, we recommend using [`juliaup`](https://github.com/julialang/juliaup).
This will make it easy to upgrade to new versions of Julia later.
We will install Julia dependencies in an environment specific to our MNIST experiments.
To do this, every time we run Julia, we will use the `--project=MNIST` argument.
After installing Julia, run the following with `julia --project=MNIST`.
```julia
import Pkg
Pkg.instantiate()
```

This installs dependencies that are listed in the `MNIST/Project.toml` and
`MNIST/CondaPkg.toml` files. You should also see a `Manifest.toml` file in this
directory after completing this step.

> [!NOTE]
> We have installed CondaPkg and PythonCall in order to call Python from Julia.
> This creates a Conda environment to manage our Python dependencies that is independent
> of the Python environment we created earlier. This is usually convenient, but not
> strictly necessary. For example, if we are on an HPC system with a pre-installed Python
> we would like to use, we can set the environment variable `JULIA_CONDAPKG_BACKEND="Null"`
> to force Julia to use whatever Python is found on the executable path.
> **If you encounter errors when calling Python from Julia, e.g., when importing PyTorch,
> setting `JULIA_CONDAPKG_BACKEND="Null"` is usually the easiest workaround.**

Now let's make sure our Python-from-Julia setup is working correctly.
For a basic test, run:
```
julia --project=MNIST MNIST/test-PythonCall.jl
```
This should print some basic version about our Python dependencies.
This script will also print some information about a neural network
saved to a `.pt` file if we provide it as a command-line argument:
```
julia --project=MNIST MNIST/test-PythonCall.jl MNIST/weights/mnist-tanh128nodes4layers.pt
```
This should print the numbers of inputs, outputs, and trained parameters in our
neural network:
```
N. inputs:             784
N. outputs:            10
N. trained parameters: 167818
```

Congratulations! You have just called Python from Julia. Now let's run a quick test
to make sure we have JuMP, IPOPT, and MathOptAI installed correctly. Run the following
to construct a small model using JuMP and MathOptAI and solve it using IPOPT:
```
julia --project=MNIST MNIST/test-JuMP.jl
```

Finally, let's put it all together and run a small test that embeds our neural network
from above into an optimization problem:
```
julia --project=MNIST MNIST/test-MathOptAI-PythonCall.jl
```

If you are curious, this is a solve that minimizes the magnitude
of inputs (finds the closest-to-blank image) that our NN recognizes
as a "1" with 70% confidence. But we will go over this in more detail
during the tutorial. For now, if you have successfully solved this optimization
problem, you have successfully set up your environment!

### Optional licensed dependencies

#### HSL linear solvers
IPOPT uses MUMPS as its default linear solver. However, you may be able to
achieve better performance using HSL linear solvers such as MA57 or MA86.
To do this, obtain an HSL license and download `HSL_jll.jl` from
[https://licences.stfc.ac.uk/products/Software/HSL/LibHSL](https://licences.stfc.ac.uk/products/Software/HSL/LibHSL).
Then run the following Julia code (with `--project=MNIST`) to install `HSL_jll`
in this project.
```julia
import Pkg
Pkg.develop(path = "/full/path/to/HSL_jll.jl")
```

#### MINLP solvers
Even though neural networks with ReLU activation functions are MIP-representable,
we have chosen to use the NLP solver IPOPT because (a) many of our neural networks
will have SoftMax as the last layer and (b) we would like to use a "grey box"
formulation, where Pytorch is used for function and derivative evaluations.
However, if you would like to compare local and global optimization with compatible
formulations, you can install MINLP solvers by running the following Julia
code:
```julia
import Pkg
Pkg.add("SCIP")
Pkg.add("Gurobi")
```
