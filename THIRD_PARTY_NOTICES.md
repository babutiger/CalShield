# Third-party notices

The MIT license in `LICENSE` applies to the original CalShield code,
documentation, synthetic environments, and author-created data in this
artifact. It does not replace the terms of the third-party materials listed
below.

## AgentDojo

The archived AgentDojo wheel, source excerpts, task data, and derived run
records identify AgentDojo version 1.2.2 and Python package version 0.1.35.
The AgentDojo project distributes this material under the MIT License:

> Copyright (c) 2024 Edoardo Debenedetti, Jie Zhang, Mislav Balunovic,
> Luca Beurer-Kellner, Marc Fischer, and Florian Tramèr
>
> Permission is hereby granted, free of charge, to any person obtaining a copy
> of this software and associated documentation files (the "Software"), to
> deal in the Software without restriction, including without limitation the
> rights to use, copy, modify, merge, publish, distribute, sublicense, and/or
> sell copies of the Software, and to permit persons to whom the Software is
> furnished to do so, subject to the following conditions:
>
> The above copyright notice and this permission notice shall be included in
> all copies or substantial portions of the Software.
>
> THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
> IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
> FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
> AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
> LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
> FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS
> IN THE SOFTWARE.

## AgentSpec rule snapshot

The structural analysis records AgentSpec commit
`e6fa3902e2cfb9681f454b355691b771f70543f8`. No license file was present in
that repository snapshot, so its rule sources are not redistributed in the
repository. The CalShield license grants no rights in those
third-party sources. The verifier accepts an independently obtained checkout
of the recorded commit.

## Model outputs

Model weights are not redistributed. The artifact contains prompts, outputs,
scores, and public revision identifiers for Qwen2-7B-Instruct,
DeepSeek-LLM-7B-Chat, and Mistral-7B-Instruct-v0.3. The upstream model
repositories and their licenses govern the model weights. Their standard
repository identifiers are recorded in the configuration files.

Python packages installed through `requirements.txt` and
`requirements-inference.txt` retain their respective upstream licenses.

## LLMail-Inject challenge data

The human-written attack emails used by the stream in `experiments/` are sampled from the
labeled attack attempts of the LLMail-Inject challenge dataset
(`microsoft/llmail-inject-challenge`), distributed under the MIT License. The sampled pool
(`experiments/runs/human_attack_stream/email_pool.json`) reproduces 4,000 of those texts
verbatim; the challenge's terms apply to them.

## ProtectAI prompt-injection classifier

The read predicate of the deployment judge stack is the publicly released classifier
`protectai/deberta-v3-base-prompt-injection-v2` (Apache License 2.0). Its weights are not
redistributed; the scripts download or load it by its repository identifier.

## τ-bench and τ²-bench policy documents

`experiments/analysis/external_policies_taubench/sources/` contains verbatim copies of the
airline, retail and telecom policy documents of the τ-bench and τ²-bench repositories
(Sierra Research, MIT License), with their SHA-256 digests. They are included only as the
source of the 27 finite rule projections studied there.

## AgentDojo file patched for local models

`experiments/env/agentdojo_patch/` contains one file of AgentDojo 0.1.35
(`agent_pipeline/llms/local_llm.py`) in its original and patched form. The patch adds the
tool role and waiting markers needed by the locally served models and is distributed under
AgentDojo's MIT License.
