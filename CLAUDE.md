# cuvis-ai-wur-course

The WUR 2026 course notebooks ("AI for spectral and hyperspectral data processing", Liza Genke and
Puneet Mishra) rebuilt as a cuvis-ai plugin: tested nodes, pipeline YAMLs, trainrun YAMLs and three
teaching notebooks that end in a reproduction table against the course numbers. README.md names the
sources and licences; CHANGELOG.md tracks the work.

## Layout

- `cuvis_ai_wur_course/node/`: one module per node family (regression, metrics, losses, pca,
  pretreatment, fusion, kiwi, features, models, unet, maps, source).
- `cuvis_ai_wur_course/data/`: the `wur_course_npz` data module; `prepare_data.py` is the
  `prepare-course-data` CLI (Click).
- `cuvis_ai_wur_course/upstream/`: vendored study and course code, never edited here.
- `plugins/cuvis_ai_wur_course.yaml`: the manifest. After a node or port change, regenerate its
  metadata with `uv run --with ruamel.yaml python -m scripts.emit_metadata --manifest plugins/cuvis_ai_wur_course.yaml`.
- `pipelines/`, `trainruns/`: the YAMLs the notebooks mirror. `tools/build_pipelines.py` regenerates
  every pipeline YAML and PNG; edit the builder, not the YAML.
- `notebooks/`: the three notebooks and `utils.py` (plotting and tables only). Re-bake with
  `uv run jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=3600 notebooks/<name>.ipynb`
  from the repository root; a failed cell leaves the file untouched.
- `tests/`: pytest with synthetic tensors and no downloads; `-m "not slow"` skips the pipelines that
  load SAM3, YOLO, ResNet-18 or the U-Net weights.
- `data/`, `outputs/`: local and ignored. `tools/make_synthetic_course_data.py` writes a stand-in
  with the course shapes when the course folder is absent.

## Build and test

- `uv sync --all-extras` (uv, never pip; the `plugins` extra brings sam3 and ultralytics).
- `uv run pytest -q -m "not slow"`, `uv run ruff format`, `uv run ruff check --fix`; line length 100.
- Plugin catalogs for every `restore-pipeline` or `restore-trainrun` call:
  `--plugins-dir plugins --plugins-dir .venv/Lib/site-packages/cuvis_ai/configs/plugins`.
  A trainrun resolves `pipeline` and `splits_path` relative to its file and `universe_csv` relative
  to the working directory, so run from the repository root.

## Conventions

- Nodes inherit `cuvis_ai_core.node.Node`, declare `INPUT_SPECS` and `OUTPUT_SPECS`, forward only
  their own constructor names to `super().__init__`, and omit the `Node` suffix. Unbacked symbolic
  dims are `-1`: a string dim resolves as a node attribute.
- The pipeline fills any unconnected input port named like a batch key (`mask`, `wavelengths`,
  `target`) from the batch. Connect optional ports explicitly or leave them out.
- The SAM3 node emits its mask and object ids on the cpu whatever device the pipeline runs on;
  nodes that combine that mask with pipeline tensors move the small input onto the big one's device.
- Test first on every node (red test, pure tensors, then the code); notebooks, YAML and docs are
  exempt.
- No ticket ids, phase names or AI mentions in code, comments, commits or docs.

<!-- codegraph:start -->
## Code graph (codegraph)

This repo is indexed locally with [codegraph](https://github.com/colbymchenry/codegraph) (MIT). The
index lives in `.codegraph/` inside each checkout, and git ignores it.

Setup, once per machine:

- `npm i -g @colbymchenry/codegraph@1.6.7`
- set `DO_NOT_TRACK=1` as a user environment variable, so codegraph sends no telemetry
- register `codegraph serve --mcp --no-telemetry` as an MCP server named `codegraph` in your MCP
  client, with `DO_NOT_TRACK=1` and `CODEGRAPH_MCP_TOOLS=explore,node,search,callers,impact` in its
  environment (without that list the server offers only `codegraph_explore`)
- in each checkout or worktree: `codegraph init --local-only`

Use it like this:

- Before editing a function, class or method, run `codegraph impact <symbol>` (MCP tool
  `codegraph_impact`) and look at its dependents. Before a commit, do the same for the symbols your
  diff touches.
- The MCP server keeps the index of its own checkout fresh. Before a CLI query, or an MCP query on
  another checkout, run `codegraph sync` in that checkout.
- `codegraph callers <symbol>` lists the call sites. Renames go through it plus a text search;
  codegraph has no rename tool.
- `codegraph explore "<question>"` answers questions about how a part of the code works.
- codegraph does not see QML usage, gRPC calls between repos, or class names written as strings in
  YAML pipelines and manifests. Use grep for those.
- Zero callers does not prove a symbol is unused. Confirm with grep before deleting anything.
- Without codegraph installed, do the same checks with grep.
<!-- codegraph:end -->
