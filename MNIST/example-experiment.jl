import DataFrames: DataFrame
import CSV
include("adversarial-image.jl")
file = "MNIST/weights/mnist-tanh16nodes4layers.pt"
thresholds = [0.6, 0.7, 0.8, 0.9, 0.95, 0.99, 0.995, 0.999, 1.0]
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

using Plots

feas   = df[string.(df.primal_status) .== "FEASIBLE_POINT", :]
infeas = df[string.(df.primal_status) .!= "FEASIBLE_POINT", :]

# Vertical line halfway between last feasible and first infeasible threshold
last_feas    = maximum(feas.threshold)
first_infeas = minimum(infeas.threshold)
xline        = (last_feas + first_infeas) / 2

# Axis ranges with a little padding
pad(lo, hi; f = 0.1) = (lo - f * (hi - lo), hi + f * (hi - lo))
xlims_ = (minimum(df.threshold) - 0.01, maximum(df.threshold) + 0.01)
ylo = pad(extrema(feas.objective)...)     # lower panel: feasible range
yhi = pad(extrema(infeas.objective)...)   # upper panel: infeasible range

function add_data!(p)
    scatter!(p, feas.threshold, feas.objective;
             marker = :circle, color = :blue, markersize = 6,
             markerstrokecolor = :blue, label = "")
    scatter!(p, infeas.threshold, infeas.objective;
             marker = :x, color = :red, markersize = 7,
             markerstrokewidth = 2, label = "")
    vline!(p, [xline]; color = :red, linestyle = :dash, linewidth = 1.5, label = "")
end

# Upper panel (infeasible range)
p_top = plot(; ylims = yhi, xlims = xlims_,
             xaxis = false, xticks = false,
             bottom_margin = -2Plots.mm,
             legend = false, framestyle = :box)
add_data!(p_top)

# Lower panel (feasible range)
p_bot = plot(; ylims = ylo, xlims = xlims_,
             xlabel = "Threshold",
             top_margin = -2Plots.mm,
             legend = false, framestyle = :box)
add_data!(p_bot)

# Dummy series so the legend shows the marker meanings (on the top panel)
scatter!(p_top, [NaN], [NaN]; marker = :circle, color = :blue, label = "Feasible")
scatter!(p_top, [NaN], [NaN]; marker = :x, color = :red, markerstrokewidth = 2, label = "Infeasible")
plot!(p_top; legend = :topleft)

# Combine: top panel gets ~1/3 of the height, bottom gets ~2/3
p = plot(p_top, p_bot;
         layout = grid(2, 1, heights = [0.35, 0.65]),
         link = :x, size = (700, 500),
         plot_title = "")
plot!(p; left_margin = 8Plots.mm)

# Shared y label spanning both panels
annotate!(p[1], xlims_[1] - 0.09 * (xlims_[2] - xlims_[1]),
          yhi[1] - 0.05 * (yhi[2] - yhi[1]), text("Objective", 11, :black, rotation = 90))

savefig(p, "objective-vs-threshold.svg")
