"""Check the inference hook against development captures before held-out scoring."""

import numpy as np
import torch
from data import S
from generate import attach
from sed11.common import load
from sed11.data import batches, student


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    records = load(S / "samples.json")["wiki_dev"]
    seq = [r["tokens"] for r in records]
    choice = {"selected": "ordered", "choices": {"ordered": {"loss": "state", "seed": 0}}}
    net, _ = student()
    hooks = attach(net, choice)
    ix, ids, pos = next(batches(seq, ids=list(range(4)), bs=4))
    got = net.model(ids, use_cache=False).last_hidden_state[pos]
    from data import captured

    from experiments.sedenion_jepa.model import correction

    data = captured("wiki_dev")
    selected = tuple(x.reshape(-1, 48, x.shape[-1])[ix].reshape(-1, x.shape[-1]) for x in data)
    with np.load(S / "fits/ordered-state-0.npz") as f:
        w = torch.from_numpy(f["weights"].astype("float32"))
    expected = correction(selected, w, "ordered", 0)[0].reshape(-1, 48, 576)
    err = float((got - expected).abs().max())
    assert err < 0.001, err
    prompt = torch.tensor([seq[0][:48]])
    first = net.model(prompt, use_cache=True)
    nxt = torch.tensor([[seq[0][48]]])
    cached = net.model(nxt, past_key_values=first.past_key_values, use_cache=True).last_hidden_state
    full = net.model(torch.cat((prompt, nxt), 1), use_cache=False).last_hidden_state
    future_error = float((full[:, :-1] - first.last_hidden_state).abs().max())
    cache_error = float((full[:, -1:] - cached).abs().max())
    assert max(future_error, cache_error) < 0.001
    for hook in hooks:
        hook.remove()
    print("Development hook parity", err, "future", future_error, "cache", cache_error, flush=True)


if __name__ == "__main__":
    main()
