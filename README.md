# xo-lang/llm

Language model inference, serving, an agent harness and training scripts,
written in Xo (https://github.com/xo-lang/xo). Private. Moved out of the xo
repository with its history (xo task #1055, xw decision #516); the design
decisions it relies on stay in xo's knowledgebase/decisions (0754, 0766,
0770, 0771, 0773).

| Directory | What | Module |
|---|---|---|
| engine/ | Metal kernels, model code and chat templates (metal/, mlx/, inkref/, tokcheck/, chat/) | github.com/xo-lang/llm/engine |
| serve/ | the API server (proxy/); requires engine | github.com/xo-lang/llm/serve |
| agent/ | the agent harness; talks to serve over HTTP only, requires neither | github.com/xo-lang/llm/agent |
| training/ | the LoRA training and eval Python (a copy of a local script source) | |
| bench/ | AI benchmark scripts and results files | |
| docs/ | engine notes | |

serve imports engine's chat package (never the reverse); the committed
xo.work builds the three modules from their directories. Build with an xo from xo's main:

    cd engine/metal && ./build.sh && xo build .
    cd engine/mlx && ./build.sh && xo build .
    cd serve/proxy && xo build .
    cd agent && xo build .

engine/README.md is the engine's full guide.
