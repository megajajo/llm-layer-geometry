# Agent instructions

- Never commit or push. Make the changes and leave committing to the researcher.

## Code and comments

- Let names and structure explain the code. Comment only what the code cannot say: a non-obvious why (workaround, numerical pitfall), a source locator (paper, version, section/equation), or a research choice where the source is silent.
- No history or narrative in code: no agreement dates, timings, what failed before, what an earlier version did, or why alternatives were rejected. Raise those in chat.
- No comments that restate the code or defend a decision.
- Docstrings are one line unless the module defines a method or its conventions.
- Prefer one shared helper over near-duplicate code; keep scripts thin over `src/layergeom`.
