import DataFrames: DataFrame
import CSV
include("adversarial-image.jl")
file = "MNIST/weights/mnist-tanh16nodes4layers.pt"
thresholds = [0.6, 0.7, 0.8, 0.9, 0.99, 0.999, 1.0]
image_index = 123
data = []
for threshold in thresholds
    x, results = solve_adversarial_image(file; image_index, threshold)
    # Here we are using the solver's self-reported feasibility status
    info = (;
        file = basename(file),
        image = image_index,
        solver = "ipopt",
        linear_solver = "mumps",
        threshold,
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
CSV.write("rbp-threshold-experiment.csv", df)
