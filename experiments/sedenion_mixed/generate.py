"""Exercise the selected adapter in real cached greedy decoding."""

from contextvars import ContextVar
from time import monotonic

import numpy as np
import torch
from data import S
from evaluate import decision
from sed11.common import load, put, sha
from sed11.data import batches, student, teacher
from sed11.generate import free
from sed13.operator import operands

from experiments.sedenion_jepa.model import correction


def attach(net, d):
    top = d["selected"]
    if top == "base":
        return []
    choice = d["choices"][top]
    name = f"{top}-{choice['loss']}-{choice['seed']}"
    with np.load(S / "fits" / f"{name}.npz") as f:
        weights = torch.from_numpy(f["weights"].astype("float32"))
    states = ContextVar("sed15_position_states", default=())

    def first(_module, _args, output):
        states.set((output,))

    def second(_module, _args, output):
        (h10,) = states.get()
        states.set((h10, output))

    def finish(_module, args, _output):
        h10, h20 = states.get()
        h30 = args[0]
        states.set(())
        x, y, v, r = operands(h10, h20, h30)
        return correction((x, y, v, r, h30, None), weights, top, choice["seed"])[0]

    def clear(_module, _args, _output):
        states.set(())

    return [
        net.model.layers[9].register_forward_hook(first),
        net.model.layers[19].register_forward_hook(second),
        net.model.norm.register_forward_hook(finish),
        net.model.register_forward_hook(clear, always_call=True),
    ]


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    d = decision()
    records = load(S / "samples.json")
    prompts = {g: [r["tokens"][:-48] for r in records[g][:16]] for g in ("chat_F", "wiki_test")}
    model, tokenizer = student()
    eos = tokenizer.eos_token_id
    start = monotonic()
    traces = {"base": {g: free(model, seq, eos) for g, seq in prompts.items()}}
    print("base generation", round(monotonic() - start, 1), flush=True)
    handles = attach(model, d)
    top = d["selected"]
    if top == "base":
        chosen_name = "base"
    else:
        choice = d["choices"][top]
        chosen_name = f"{top}-{choice['loss']}-{choice['seed']}"
    checks = {}
    for group in ("chat_F", "wiki_test"):
        seq = [r["tokens"] for r in records[group]]
        ix, ids, pos = next(batches(seq, ids=list(range(4)), bs=4))
        got = model.model(ids, use_cache=False).last_hidden_state[pos]
        expected = torch.from_numpy(np.load(S / f"{group}-picked-{chosen_name}.npy").reshape(-1, 48, 576)[ix])
        maximum = float((got - expected).abs().max())
        assert maximum < 0.001, (group, maximum)
        checks[group] = {"full_forward_max_abs": maximum}
    traces["selected"] = {g: free(model, seq, eos) for g, seq in prompts.items()}
    print("selected generation", round(monotonic() - start, 1), flush=True)
    prompt = torch.tensor([prompts["chat_F"][0]], dtype=torch.long)
    first = model.model(prompt, use_cache=True)
    follow = torch.tensor([[traces["selected"]["chat_F"][0][0]]])
    step = model.model(follow, past_key_values=first.past_key_values, use_cache=True).last_hidden_state
    full = model.model(torch.cat((prompt, follow), 1), use_cache=False).last_hidden_state
    prefix_error = float((first.last_hidden_state - full[:, :-1]).abs().max())
    cache_error = float((step - full[:, -1:]).abs().max())
    assert max(prefix_error, cache_error) < 0.001
    for handle in handles:
        handle.remove()
    del model
    dense = teacher()
    traces["teacher"] = {g: free(dense, seq, eos) for g, seq in prompts.items()}
    print("teacher generation", round(monotonic() - start, 1), flush=True)
    texts = {
        name: {g: [tokenizer.decode(x, skip_special_tokens=True) for x in values[g][:2]] for g in prompts}
        for name, values in traces.items()
    }
    put(
        S / "generation.json",
        {
            "decision": sha(S / "decision.json"),
            "samples": sha(S / "samples.json"),
            "code": sha(__file__),
            "eos": eos,
            "selected": top,
            "prompts_per_domain": 16,
            "max_new_tokens": 32,
            "traces": traces,
            "first_two_texts": texts,
            "full_forward": checks,
            "future_max_abs": prefix_error,
            "cache_max_abs": cache_error,
        },
    )


if __name__ == "__main__":
    main()
