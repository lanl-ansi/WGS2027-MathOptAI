import DataFrames: DataFrame
import CSV
include("test-PythonCall.jl")
include("adversarial-image.jl")
# TODO: If you are going to run this script, train all these NNs first!
fnames = [
    # Run smallest network twice for precompilation
    "mnist-tanh128nodes4layers.pt",
    "mnist-tanh128nodes4layers.pt",
    "mnist-tanh512nodes4layers.pt",
    "mnist-tanh1024nodes4layers.pt",
    # The two largest NNs don't converge with MUMPS...
    "mnist-tanh2048nodes4layers.pt",
    "mnist-tanh4096nodes4layers.pt",
]
fpaths = joinpath.("MNIST/weights", fnames)
image_index = 100
data = []
for (i, fpath) in enumerate(fpaths)
    println("STARTING NN $i: $(basename(fpath))")
    nhidden = hidden_dim(fpath)
    nlayers = num_layers(fpath)
    x, results = solve_adversarial_image(
        fpath; image_index, gray_box = true,
        optimizer_attributes = [("max_iter", 100)],
    )
    # Here we are using the solver's self-reported feasibility status
    info = (;
        file = basename(fpath),
        hidden_dim = nhidden,
        num_layers = nlayers,
        image = image_index,
        build_time = results.build_time,
        solve_time = results.solve_time,
        num_iterations = results.num_iterations,
        primal_status = results.primal_status,
        objective = results.objective,
    )
    push!(data, info)
end
df = DataFrame(data)
println(df)
CSV.write("rbp-hiddendim-graybox-experiment.csv", df)

import Plots
time_per_iter = df.solve_time ./ df.num_iterations
plot = Plots.plot(
    df.hidden_dim, time_per_iter;
    title = "Time per iteration vs. hidden dimension",
    linewidth = 3,
    xlabel = "Hidden dimension",
    ylabel = "Time (s)",
    legend = false,
)
Plots.savefig(plot, "rbp-hiddendim-graybox.svg")
