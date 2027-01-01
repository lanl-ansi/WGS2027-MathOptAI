import PythonCall
println("Python version: $(PythonCall.pyimport("sys").version)")
println("Numpy version:  $(PythonCall.pyimport("numpy").__version__)")

torch = PythonCall.pyimport("torch")
println("Torch version:  $(torch.__version__)")
println("Cuda available: $(torch.cuda.is_available())")

function num_parameters(nn::PythonCall.Py)
    return sum(p.numel() for p in nn.parameters() if Bool(p.requires_grad))
end

function num_inputs(nn::PythonCall.Py)
    for layer in nn
        if Bool(PythonCall.pybuiltins.isinstance(layer, torch.nn.Linear))
            return PythonCall.pyconvert(Int, layer.in_features)
        end
    end
    error("No linear layers")
end

function num_outputs(nn::PythonCall.Py)
    x = torch.zeros(num_inputs(nn))
    y = nn(x)
    # For some reason, length works here without converting to a Julia type
    return length(y)
end

function num_layers(nn::PythonCall.Py)
    # By the convention we use in train_mnist.py, we only count linear layers
    n = 0
    for child in nn.children()
        if PythonCall.pyconvert(String, PythonCall.pytype(child).__name__) == "Linear"
            n += 1
        end
    end
    # By our convention, we only count intermediate layers, i.e., linear layers
    # between two "hidden layers"
    return n - 2
end

function hidden_dim(nn::PythonCall.Py)
    sizes = Int[]
    for child in nn.children()
        if PythonCall.pyconvert(String, PythonCall.pytype(child).__name__) == "Linear"
            push!(sizes, PythonCall.pyconvert(Int, child.out_features))
        end
    end
    length(sizes) < 2 && return 0
    return maximum(sizes[1:end-1])
end

function hidden_dim(file::String)
    nn = torch.load(file; weights_only = false, map_location = "cpu")
    return hidden_dim(nn)
end

function num_layers(file::String)
    nn = torch.load(file; weights_only = false, map_location = "cpu")
    return num_layers(nn)
end

function activation_functions(nn::PythonCall.Py)
    acts = String[]
    for child in nn.children()
        cls     = PythonCall.pytype(child)
        modname = PythonCall.pyconvert(String, cls.__module__)
        name    = PythonCall.pyconvert(String, cls.__name__)
        if modname == "torch.nn.modules.activation" && name != "MultiheadAttention"
            if name ∉ acts
                push!(acts, name)
            end
        else
            # Not an activation: it may be a container, so look inside it
            for a in activation_functions(child)
                if name ∉ acts
                    push!(acts, name)
                end
            end
        end
    end
    return acts
end

function activation_functions(file::String)
    nn = torch.load(file; weights_only = false, map_location = "cpu")
    return activation_functions(nn)
end

if abspath(PROGRAM_FILE) == @__FILE__
    if !isempty(ARGS) && isfile(ARGS[1])
        fname = ARGS[1]
        println("Loading NN from file: $(fname)")
        nn = torch.load(fname; weights_only = false)
        println(nn)
        nparam = num_parameters(nn)
        ninputs = num_inputs(nn)
        noutputs = num_outputs(nn)
        nlayers = num_layers(nn)
        nhidden = hidden_dim(nn)
        acts = activation_functions(nn)
        acts = join(acts, "+")
        println("N. inputs:             $ninputs")
        println("N. outputs:            $noutputs")
        println("N. layers:             $nlayers")
        println("Hidden dim:            $nhidden")
        println("N. trained parameters: $nparam")
        println("Activation functions:  $acts")
    end
end
