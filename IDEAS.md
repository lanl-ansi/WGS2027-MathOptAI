## Trends you could investigate during this hackathon

1. For a fixed formulation, image, and target label, compare runtime as you
   increase either nodes or layers.
2. For a fixed NN, image, and target label, compare build time and run time of
   different formulations (see gotchas if using reduced-space formulation).
3. Test the variation in runtime and iteration count for different MNIST images
   and target labels.
4. For different images, compare solve time and convergence status as you
   increase the probability threshold for the target label. Can any image/NN
   combination converge with a target probability of 1.0?
5. Investigate a different norm (other than the default 1-norm) for the
   objective function, $\lVert x - x_{ref}\rVert$. Do the resulting images look
   different? This will require modifying the JuMP model.
6. Investigate different objective functions and/or constraints. What are the
   most-blank or most-filled (largest or smallest sum of all $x$ values) images
   that "look like" a particular number. Are these images interesting? This
   will require modification of the JuMP model.
7. Investigate the impact of different solvers. Can you solve any of these
   models globally? Do the images look different?
8. Investigate the impact of different activation functions. Are any activation
   functions (e.g., Sigmoid vs. Tanh vs. ReLU) harder or easier to train or optimize?
   Does the relative behavior of these formulations change with different formulations?
9. Investigate the breakdown of solve time between function/derivative evaluation and 
   other computation (assume dominated by matrix factorizations in IPOPT) for different
   formulations. This will require either some advanced JuMP/MathOptInterface knowledge
   (i.e., accessing the timer fields in the MathOptInterface IPOPT interface) or parsing
   IPOPT's logs.

## Pitfalls/gotchas
1. The reduced-space formulation (the pure-JuMP formulation, not using `gray_box=true`)
  is extremely slow to both build the model and compute derivatives (i.e., solve the model
  with IPOPT). If you are using this formulation, start with very small NNs and increase
  their size slowly.
2. The ReLU activation function is by default implemented as a non-differentiable `max`
  function. This violates assumptions made by nonlinear optimization solvers, although
  we have had some success using ReLUs in the gray-box formulation. If using ReLU with
  the full-space formulation, you may want to use the `MathOptAI.ReLUQuadratic` formulation
  (pass `config = Dict(:ReLU => MathOptAI.ReLUQuadratic)` to `add_predictor`), which
  implements the same function using an intermediate variable and complementarity constraints,
  i.e., `y * z = 0`. These constraints also violate assumptions made by IPOPT
  (i.e., the Mangasarian-Fromovitz Constraint Qualification), so they can be relaxed by a small
  parameter, which you may want to investigate.
