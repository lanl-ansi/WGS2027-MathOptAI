import ArgParse
import Ipopt
import JuMP
import Plots

# May be necessary in certain environments, e.g., HPC
#ENV["JULIA_CONDAPKG_BACKEND"] = "Null"
import PythonCall
import MathOptAI as MOAI
import MLDatasets
using Printf

DATADIR = joinpath("MNIST", "MNIST", "raw")

function get_mnist_image(image_index)
    test_data = MLDatasets.MNIST(; split = :test, dir = DATADIR)
    x = test_data[image_index].features
    target_label = test_data[image_index].targets
    return x, target_label
end

get_mnist_label(image_index) = get_mnist_image(image_index)[2]

OPTIMIZER_LOOKUP = Dict(
    "ipopt" => Ipopt.Optimizer,
)
OPTIMIZER_ATTRIBUTES_LOOKUP = Dict(
    "ipopt"  => [
        "tol" => 1e-6,
        "acceptable_tol" => 1e-4,
        # Recommended if you have HSL_jll installed. You may have to
        # `import HSL_jll` above to use this.
        #"linear_solver" => "ma57",
        "print_user_options" => "yes",
        "print_timing_statistics" => "yes",
    ],
)

ADVERSARIAL_LABEL_LOOKUP = Dict(
    0 => 8,
    1 => 9,
    2 => 1,
    3 => 8,
    4 => 9,
    5 => 6,
    6 => 8,
    7 => 1,
    8 => 9,
    9 => 4,
)
function get_adversarial_label(target::Int)
    return ADVERSARIAL_LABEL_LOOKUP[target]
end

function evaluate_nn(nnfile::String, x::Matrix)
    torch = PythonCall.pyimport("torch")
    nn = torch.load(nnfile; weights_only = false, map_location = "cpu")
    # Vec stacks x by column
    pyinput = torch.tensor(vec(x))
    pyoutput = nn(pyinput).detach().numpy()
    output = PythonCall.pyconvert(Array, pyoutput)
    # Indices of `output` are 1-indexed, but predictions are 0-indexed
    #prediction = argmax(output) - 1
    return output
end

"""
Parameters
----------

reduced_space::Bool
    Use a reduced-space formulation. Note that this actually uses the MathOptAI
    GrayBox formulation, for (a) performance and (b) compatibility with ReLU.
        
"""
function build_adversarial_image_model(
    nnfile::String;
    image_index::Int = 7,
    adversarial_label::Int = get_adversarial_label(get_mnist_label(image_index)),
    threshold::Float64 = 0.6,
    reduced_space::Bool = false,
    gray_box::Bool = false,
    device::String = "cpu",
    hessian::Bool = true,
    relu_relaxation_parameter::Float64 = 1e-6,
)
    _t = time()
    # Network is trained so that outputs represent 0-9
    adversarial_target_index = adversarial_label + 1
    predictor = MOAI.PytorchModel(nnfile)

    # TODO: Configurable data dir
    test_data = MLDatasets.MNIST(; split = :test, dir = DATADIR)
    #dt = time() - _t; println("[$(@sprintf("%1.2f", dt))] Load MNIST")

    length_dim, height_dim = size(test_data[1].features)
    xref = test_data[image_index].features
    target_label = test_data[image_index].targets
    #dt = time() - _t; println("[$(@sprintf("%1.2f", dt))] Get target")

    #println("LABEL FOR IMAGE $(image_index): $(target_label)")
    #println("LOADING NN FROM FILE: $nnfile")
    torch = PythonCall.pyimport("torch")
    nn = torch.load(nnfile; weights_only = false, map_location = "cpu")
    #dt = time() - _t; println("[$(@sprintf("%1.2f", dt))] Load into pytorch")
    pyinput = torch.tensor(vec(xref))
    pyoutput = nn(pyinput).detach().numpy()
    output = PythonCall.pyconvert(Array, pyoutput)
    # Indices of `output` are 1-indexed, but predictions are 0-indexed
    prediction = argmax(output) - 1
    #dt = time() - _t; println("[$(@sprintf("%1.2f", dt))] Get prediction")
    #println("NN PREDICTS: $output")
    # How can I make sure my Julia and Python matrices are not transposes of each other?
    # This is really something that should be documented by the packages that convert the
    # images to arrays.
    #
    # In MLDatasets, images are indexed by width, then height. I.e. they are column-major.
    # Fortunately, `vec` stacks matrices by column, so it gives us the correct flattened
    # vector.

    if reduced_space || gray_box
        config = Dict()
    else
        config = Dict(:ReLU => MOAI.ReLUQuadratic(; relaxation_parameter = relu_relaxation_parameter))
    end

    m = JuMP.Model()
    #JuMP.@variable(m, 0.0 <= x[1:height_dim, 1:length_dim] <= 1.0, start = 0.5)
    JuMP.@variable(m, 0.0 <= x[i in 1:height_dim, j in 1:length_dim] <= 1.0, start = xref[i, j])
    y, formulation = MOAI.add_predictor(
        m,
        predictor,
        vec(x);
        config,
        reduced_space = reduced_space,
        gray_box = gray_box,
        hessian = hessian,
        device,
    )
    #dt = time() - _t; println("[$(@sprintf("%1.2f", dt))] Add predictor")
    # VNO only supports adding constraints as `y = NN(x)`.
    # For consistency (i.e., so reduced-space, gray-box, and VNO all have the
    # same number of variables), we add output variables if reduced-space is
    # specified. Note that this adds a small number of variables compared to
    # the number of intermediate variables that are in the full-space formulation.
    if reduced_space
        y_expr = y
        y = JuMP.@variable(m, y[1:length(y_expr)])
        JuMP.@constraint(m, y .== y_expr)
        # TODO: Potentially add inequality constraints to bound y_expr?
    end
    JuMP.@constraint(m, 0.0 .<= y .<= 1.0)

    # Initialize intermediate variables to 0.5
    #for var in JuMP.all_variables(m)
    #    if !JuMP.has_start_value(var)
    #        JuMP.set_start_value(var, 0.5)
    #    end
    #end
    #dt = time() - _t; println("[$(@sprintf("%1.2f", dt))] Initialize intermediate variables")

    # Minimize 1-norm of deviation from reference image using slack variables
    JuMP.@variable(m, slack_pos[1:height_dim, 1:length_dim] >= 0.0)
    JuMP.@variable(m, slack_neg[1:height_dim, 1:length_dim] >= 0.0)
    JuMP.@constraint(m, x .- xref .== slack_pos .- slack_neg)
    JuMP.@objective(m, Min, sum(slack_pos .+ slack_neg))

    JuMP.@constraint(m, y[adversarial_target_index] >= threshold)
    #dt = time() - _t; println("[$(@sprintf("%1.2f", dt))] Construct model")

    return m, y, formulation
end

function solve_adversarial_image(
    nnfile::String;
    optimizer_name::String = "ipopt",
    optimizer_attributes::Vector{<:Tuple} = Vector{Tuple}(),
    kwds...,
)
    _t = time()
    m, y, formulation = build_adversarial_image_model(nnfile; kwds...)
    build_time = time() - _t
    attributes = OPTIMIZER_ATTRIBUTES_LOOKUP[optimizer_name]
    for (key, val) in optimizer_attributes
        push!(attributes, key => val)
    end
    optimizer = JuMP.optimizer_with_attributes(
        OPTIMIZER_LOOKUP[optimizer_name],
        attributes...,
    )
    JuMP.set_optimizer(m, optimizer)
    JuMP.optimize!(m)
    predicted_adversarial_output = JuMP.value.(y)
    adversarial_x = JuMP.value.(m[:x])
    # TODO: return solve time, iteration count, etc.
    info = (;
        # TODO: Numbers of variables, constraints, and nonzeros
        build_time,
        solve_time = JuMP.solve_time(m),
        primal_status = JuMP.primal_status(m),
        termination_status = JuMP.termination_status(m),
        num_iterations = JuMP.barrier_iterations(m), 
        objective = JuMP.objective_value(m),
    )
    return adversarial_x, info
end

function plot_image(x::Matrix; kwargs...)
    return Plots.heatmap(
        x'[size(x, 1):-1:1, :];
        xlims = (1, size(x, 2)),
        ylims = (1, size(x, 1)),
        aspect_ratio = true,
        legend = false,
        xaxis = false,
        yaxis = false,
        kwargs...,
    )
end

function plot_images(image_index::Int, adversarial_image::Matrix, adversarial_label::Int)
    original, label = get_mnist_image(image_index)
    return Plots.plot(
        plot_image(original; title = "MNIST image, label = $label"),
        plot_image(adversarial_image; title = "Adversarial, prediction = $adversarial_label");
        layout = (1, 2),
        titlefontsize = 17,
        clims = (0, 1),
        size = (800, 400),
    )
end

function main(args = ARGS)
    settings = ArgParse.ArgParseSettings(
        description = "Find an MNIST image perturbation that reaches a target digit probability.",
    )
    ArgParse.@add_arg_table! settings begin
        "nnfile"
            help = "path to the neural network .pt file"
            required = true
        "--threshold"
            help = "minimum probability for the target digit (0–1)"
            arg_type = Float64
            default = 0.6
            range_tester = value -> 0.0 <= value <= 1.0
        "--image-index"
            help = "one-based index of the MNIST test image"
            arg_type = Int
            default = 7
            range_tester = value -> value > 0
        "--target-label"
            help = "target digit (0–9)"
            arg_type = Int
            default = 1
            range_tester = value -> 0 <= value <= 9
        "--display"
            help = "display the original and adversarial images side by side"
            action = :store_true
        "--image-file"
            help = "Save the comparison image to a file"
            arg_type = Union{Nothing,String}
            default = nothing
    end
    options = ArgParse.parse_args(args, settings)
    nnfile = options["nnfile"]
    image_index = options["image-index"]

    x, _ = solve_adversarial_image(
        nnfile;
        image_index,
        adversarial_label = options["target-label"],
        threshold = options["threshold"],
    )
    if options["display"]
        prediction = argmax(evaluate_nn(nnfile, x)) - 1
        display(plot_images(image_index, x, prediction))
        if stdin isa Base.TTY
            println("Press Enter to exit.")
            readline()
        end
    elseif options["image-file"] !== nothing
        prediction = argmax(evaluate_nn(nnfile, x)) - 1
        plot = plot_images(image_index, x, prediction)
        Plots.savefig(plot, options["image-file"])
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
