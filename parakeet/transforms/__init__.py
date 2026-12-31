"""Program transformations that are more than a property of the frontend.

The frontend hands over operator statements (`IndexMap`, `IndexReduce`);
`.pipeline` runs the passes over them (`.fusion`, `.tiling`)
and `.lowering` turns what is left into loops.  Vertical fusion is not
here: array expressions are fused as they are elaborated (see
`parakeet.frontend.arrays`).  Reverse-mode differentiation
(`.autodiff`) also still runs during elaboration.
"""
