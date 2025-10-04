I would like to implement an experiment in which I make two AI agents "argue"
with each other, and compare the results to a simple question answering agent.

You may edit this file directly to edit next steps, keep track of the log, and to check off tasks.

## Next Steps

- [x] Hook up a real LLM client for `LLMAgent` (e.g., OpenAI, Anthropic) and add configuration for API keys + generation settings.
- [x] Build a runnable script or notebook that loads a SQuAD validation subset, runs both baseline and debate evaluations, and prints the metric summary.

## Task List

- [x] Look up question-answering datasets online. Ensure that they have an easy way to run the evaluation with custom agents.
- [x] Implement agent. Some design considerations:
  - [x] I would love it to be easy to test different "personalities". Maybe have multiple personalities (defensive, aggressive, passive, inventive, liar), and we can set up a tournament of some kind. 
- [x] Create an easy run script.
- [x] Create documentation for the repo.
- [x] Ensure that there's also a way to evaluate against "vanilla" agents (non-debating) as our baseline.
- [x] Set up a dockerfile that will create a docker image to contain and run the experiments.
- [x] Attempt to run `docker run -it moby-dangling@sha256:7b13d34ff45b41bb789db5818a636f4068eba9101a6cc07715c001af8f6776e6` and debug the error. (sandbox denies access to Docker daemon; see log)
- [x] Debug error in docker-error.log
- [x] Provide a few sample invocations in short .sh script forms. You can use `docker run -it argument-experiment` as the command prefix; pass flags after this prefix.

## Dataset Candidates

- **SQuAD 2.0**: Classic span-extraction QA with readily available loaders via `datasets.load_dataset('squad_v2')`. `lm-eval-harness` and `evaluate` both support it, and custom agents can answer via simple prompt-response hooks.
- **TriviaQA**: Supports both open- and verified-trivia settings; accessible through `datasets.load_dataset('trivia_qa', 'rc')` with clear evaluation metrics (exact match / F1). Works with retrieval-augmented or pure generative agents.
- **Natural Questions**: More long-form; available through `datasets.load_dataset('natural_questions', 'default')`. Paired with `lm-eval-harness`'s `nq` task for consistent scoring.
- **HotpotQA**: Multi-hop reasoning that can stress-test debate dynamics; loads via `datasets.load_dataset('hotpot_qa', 'fullwiki')` and uses EM/F1 metrics via `evaluate.load('hotpotqa')`.
- **ARC Challenge/Easy**: Multiple-choice science QA via `datasets.load_dataset('ai2_arc', 'ARC-Challenge')`. Works smoothly with `lm-eval-harness` or custom multiple-choice evaluators.

## Log

- 2025-10-04: Added sample Docker invocation scripts under `scripts/` covering quickstart, full-run, and Anthropic duel scenarios.
- 2025-10-03: Resolved dataclass field ordering in `LLMAgent`/`ToolAugmentedAgent` so Docker imports succeed without `non-default argument` errors. Docker run still blocked by sandboxed daemon access.
- 2025-10-03: Attempted to run `docker run moby-dangling@sha256:7b13d34ff45b41bb789db5818a636f4068eba9101a6cc07715c001af8f6776e6`; sandboxed environment rejected connection to `/Users/gussmith/.docker/run/docker.sock`, so further debugging requires host-level Docker access.
- 2025-10-02: Authored `README.md` with setup/usage guidance and added a Dockerfile plus pinned dependencies for reproducible runs.
- 2025-10-01: Wired up configurable OpenAI/Anthropic clients, shipped `run_experiment.py` for baseline vs. debate comparisons on SQuAD, and added judge/baseline personas plus CLI knobs for generation settings.
- 2025-09-30: Selected SQuAD 2.0 as the initial benchmark and implemented a modular agent/debate framework (`argument_experiment/`). Added preset personalities, debate orchestration, and evaluation runners for single-agent vs. debate comparisons.
- 2025-09-29: Compiled QA dataset options with notes on how to plug in custom agents via Hugging Face `datasets`/`evaluate` or `lm-eval-harness`; updated next steps toward selecting a benchmark and sketching the agent architecture.
