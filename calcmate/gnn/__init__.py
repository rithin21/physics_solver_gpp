"""Case GNN: a GAT over the WL case graph, with attention-based kNN voting
on recipe parts. It only suggests; ``compose.RecipeComposer`` and the case
fallback build and verify the actual recipe.

Heavy imports (torch, sentence-transformers) stay inside the submodules so
importing this package is cheap.
"""
