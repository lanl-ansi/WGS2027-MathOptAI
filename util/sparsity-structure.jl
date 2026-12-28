import MathOptInterface as MOI
import Plots
import SparseArrays

function get_evaluator(model)
    nlp = MOI.Nonlinear.Model()
    variables = JuMP.all_variables(model)
    constraints = JuMP.all_constraints(model; include_variable_in_set_constraints = true)
    eq_cons = []
    for (i, cref) in enumerate(constraints)
        @assert cref.shape == JuMP.ScalarShape()
        con = JuMP.constraint_object(cref)
        # We only want equality constraints for this demo
        if con.set isa MOI.EqualTo
            MOI.Nonlinear.add_constraint(nlp, con.func, con.set)
            push!(eq_cons, con)
        end
    end
    MOI.Nonlinear.set_objective(nlp, JuMP.objective_function(model))
    evaluator = MOI.Nonlinear.Evaluator(nlp, MOI.Nonlinear.SparseReverseMode(), JuMP.index.(variables))
    MOI.initialize(evaluator, [:Grad, :Jac, :Hess])
    return evaluator, variables, eq_cons
end

function get_structural_jacobian(model)
    evaluator, variables, constraints = get_evaluator(model)
    structure = MOI.jacobian_structure(evaluator)
    values = ones(length(structure))
    rows = first.(structure)
    cols = last.(structure)
    m = length(constraints)
    n = length(variables)
    jac = SparseArrays.sparse(rows, cols, values, m, n)
    return jac
end

function get_structural_hessian(model)
    evaluator, variables, _ = get_evaluator(model)
    structure = MOI.hessian_lagrangian_structure(evaluator)
    values = ones(length(structure))
    rows = first.(structure)
    cols = last.(structure)
    n = length(variables)
    hess = SparseArrays.sparse(rows, cols, values, n, n)
    return hess + hess'
end

"""Return a plot with a square at each nonzero entry of A."""
function plot_sparsity(A::AbstractMatrix; kwargs...)
    m, n = size(A)
    entries = findall(!iszero, A)
    return Plots.scatter(
        getindex.(entries, 2), getindex.(entries, 1);
        xlims = (0.5, max(n, 1) + 0.5),
        ylims = (0.5, max(m, 1) + 0.5),
        yflip = true,
        xmirror = true,
        xticks = 1:max(1, cld(n, 12)):n,
        yticks = 1:max(1, cld(m, 12)):m,
        tickfontsize = 11,
        tick_direction = :none,
        aspect_ratio = :equal,
        markershape = :square,
        markersize = 10,
        markerstrokewidth = 0,
        legend = false,
        grid = false,
        framestyle = :box,
        kwargs...,
    )
end

"""Plot sparsity patterns side by side, with independent axes for each matrix."""
function plot_sparsity(A::AbstractMatrix, B::AbstractMatrix, rest::AbstractMatrix...; kwargs...)
    panels = map(plot_sparsity, (A, B, rest...))
    n = length(panels)
    return Plots.plot(panels...; layout = (1, n), size = (600 * n, 400), kwargs...)
end
