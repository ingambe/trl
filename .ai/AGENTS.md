# AGENTS.md

## Repository-specific guidance

### Main code vs experimental code

The repository is separated into **main code** and **experimental code**.

* **Main code** should remain stable, consistent, and well-tested.
* **Experimental code** may be less stable and may contain inconsistent patterns or limited testing.

Small non-invasive improvements that make experimental code more consistent with the main codebase are encouraged, but avoid large refactors.

### Paper implementations

If a PR implements a method, algorithm, or training approach from a research paper, it must also add a corresponding subsection to `paper_index.md`.

When reviewing such PRs, ensure that `paper_index.md` was updated.

### Code duplication and consistency

Trainers in this repository are **self-contained by design**. Shared logic (generation, reward computation, metric logging, weight syncing, etc.) is deliberately duplicated across trainers rather than abstracted into a shared base class.

This is intentional: each trainer must be readable, modifiable, and evolvable in isolation. The base class (`_BaseTrainer`) provides only minimal utilities (model card generation). Everything else — vLLM generation paths, `_get_per_token_logps_and_entropies`, `_calculate_rewards`, `_prepare_inputs`, metric logging — is copied in full.

**The tradeoff**: duplication is accepted, but **consistency is mandatory**. When the same logic appears in multiple trainers, the duplicated blocks must stay aligned:

- Same variable names (`self._last_loaded_step`, `self._metrics[mode]`, …)
- Same control flow structure (if/elif/else branches in the same order)
- Same comments (word-for-word when the logic is identical)
- Divergences only where the trainer's semantics require it (e.g., GRPO extracts logprobs from vLLM, RLOO discards them)

**Consistency over correctness**: this is a strong requirement. When duplicating code, reproduce it exactly — even if you believe the original has a bug. Do not silently fix the issue in your copy. Instead, keep your copy consistent with the source and report the problem so it can be fixed across all trainers in a dedicated PR. A correct-but-inconsistent codebase is harder to maintain than a consistently-wrong one that can be fixed in a single sweep.

**When modifying duplicated code**: if you change a pattern that exists in multiple trainers (e.g., the vLLM generation path in `_generate_single_turn`), apply the same change to all other trainers. A fix in GRPO often implies the same fix in RLOO, and vice versa. Not propagating a change is a bug.

Find every copy by grepping a distinctive line of the block:

```sh
grep -rn "self._last_loaded_step" trl/trainer/ trl/experimental/
```

After propagating, diff the corresponding regions to confirm they stayed aligned:

```sh
diff <(sed -n '/def _generate_single_turn/,/def /p' trl/trainer/grpo_trainer.py) \
     <(sed -n '/def _generate_single_turn/,/def /p' trl/trainer/rloo_trainer.py)
```

Remaining diffs must all be semantic divergences, not drift.

**When reviewing**: if a PR touches duplicated logic, verify that all copies are updated consistently. A common mistake is fixing one trainer and forgetting the others.

### Simplicity

This codebase values **leanness and simplicity above all**. Prefer straightforward, inline code over abstractions, helpers, or utilities — even at the cost of some robustness or generality.

Concretely:

- Do not add layers of indirection (registries, factory patterns, plugin systems). A contributor should be able to read a trainer top to bottom and understand the full flow.
- Prefer a simple implementation that covers 90% of cases over a complex one that covers 100%. A function that handles the common path in 20 lines is better than a catch-all that handles every edge case in 80.
- Do not add defensive code, fallback paths, or configuration options "just in case". Only handle cases that actually exist today.
- Avoid `hasattr` and `getattr`. Their use is almost always a symptom of overly defensive programming or a disguised version check (e.g., "this attribute was added in version X"). Instead, either drop the conditional entirely or express the version check explicitly with a version comparison. There is nearly always a cleaner alternative.
- When in doubt, prefer less code. Every new function, parameter, or branch is maintenance burden. The best abstraction is often no abstraction.
- Prefer an explicit call at each call site over a flag or context manager that changes what a method does.
- Put imports at module top; optional dependencies go under the existing guard, e.g. `if is_peft_available():`.
- Keep comments and docstrings short, matching the surrounding density. Don't document edge cases nobody hits, and don't add docs pages for internal behavior changes.

### Version checks

Compare against the release that ships the change: `Version(transformers.__version__) >= Version("5.23.0")`, never `Version("5.23.0.dev0")`. A dev build counts as the previous release, since `X.Y.0.dev0` spans a whole development cycle and matches no tag. A change that is only on the upstream main branch ships in the next minor release, because patch releases are cut from release branches.

### Tests

Tests exercise real objects: a tiny model from `trl-internal-testing`, a real tokenizer, config, and dataset. Do not use `SimpleNamespace`, `MagicMock`, `object.__new__` (building an instance without its `__init__`), or monkeypatched internals as stand-ins: they only have what the test author thought of, so the test keeps passing when the real code changes. Mock only what cannot run in the test environment, like a remote server.

Test behavior through the public API (the trainer, its config, public functions) rather than private methods: a test that calls a private method usually has to build the object around it by hand, and it breaks on any refactor of the internals. Call a private function directly only when its behavior cannot be reached deterministically otherwise, such as a pure helper.

Tests default to what most users run. They train on a conversational dataset rather than a standard one, unless the test is about dataset formats, and tests of online trainers (GRPO, RLOO, …) pass a reward function such as `str_length_reward`, not a reward model, unless the test is about reward models.

There are no `slow` tests: use tiny models, and put tests that need several GPUs in `tests/distributed`. Tests that need an optional dependency or specific hardware are gated by the `require_*` decorators in `tests/testing_utils.py`, so they skip where they cannot run.

A test parametrized over models or chat templates gives each case an id, and a model keeps the same id in every test: `pytest.param("trl-internal-testing/tiny-Qwen2ForCausalLM-2.5", id="qwen2.5")`. The id is the model's name in lowercase, hyphen-separated, with the version attached (`qwen2.5-vl`, `llama3.2`, `deepseek-v3-0528`); reuse the one other tests already give that model. A case that sets a chat template on a model is named after the template (`qwen3.8-v2`), since one model can carry several.

### Issues and assignment

Before working on an issue, check its assignees. If it is assigned to someone other than the user you are working for, do not open a PR that fixes it: tell the user, and suggest asking the assignee in the issue first.

### Focused fixes and clear tests

- Fix the caller that violates the contract before adding downstream safeguards.
- Pass required values directly; avoid flags used only to derive them.
- Handle demonstrated failures and trust established caller guarantees.
- Prefer one clear, focused regression test over many hard-to-understand tests.
- Keep setup and mocking helpers in `conftest.py` or a dedicated test utility; keep the test focused on the scenario and assertions.
- Exercise the faulty caller; mock external dependencies without bypassing the bug.
- Minimize the diff to changes required for the fix, regression coverage, or clarity. Avoid unrelated refactoring and renaming.

### Branches and commits

- Name branches `<fix|feat|perf|docs|experiment>/<kebab-description>`, with `issue-<N>-` for a fork issue and a `-upstream` suffix for branches based on huggingface/trl main; never use a `claude/` prefix.
- Squash each PR to a single commit before review.

## Documentation

### GitHub issues

- Lead with the affected workflow and concrete impact.
- Explain the cause with exact code links and the enclosing call flow or loop; use short annotated pseudocode when helpful.
- Include a minimal, self-contained, verified reproducer with adjacent **Observed** and **Expected** outputs.
- Put dependency versions and the affected revision in **System Info**; omit clone/install tutorials and branch-development history.
- Distinguish defects from intentional trade-offs. Keep necessary caveats brief; avoid speculative requirements and oversized acceptance checklists.

### Docstrings

Docstrings must follow the repository format below. Do **not** convert docstrings to other styles (Google, NumPy, etc.).

Rules:

* Types appear in backticks inside parentheses: (`str`)
* Optional parameters are marked with `*optional*`
* Defaults are written as: `defaults to <value>`
* When the default is `None`, prefer ```(`str`, *optional*)``` instead of ```(`str` or `None`, *optional*, defaults to `None`)```
* Union types use `or`: `str` or `None`
* References to classes use the format: [`~transformers.PreTrainedModel`]
* Class docstrings may group parameters using headers such as: `> Parameters for X:`

Example:

````python
def method(self, param1: str, param2: int = 1, param3: float | None = None):
    """
    Brief one-line description of what this does.

    Args:
        param1 (`str`):
            Description of required param.
        param2 (`int`, *optional*, defaults to `1`):
            Description of optional param with default.
        param3 (`float`, *optional*):
            Description of optional param without explicit default.

    Returns:
        `dict` with keys:
            - `key1` (`list[int]`):
                Description of this key.

    Examples:

    ```python
    >>> my_func("hello")
    ```
    """
````

### Links to papers

When linking to papers, use `https://huggingface.co/papers/<id>` instead of `https://arxiv.org/abs/<id>` (same ID suffix system).
