def graph_lookup_greedy(model, prompt, budget, lookup_tokens, *, verifier, eos=(),
                        prefilled=False, on_tokens=None, thinking_budget=None, thinking_suffix=(),
                        stop_thinking_loop=False, stop_answer_loop=False):
    """Copy only verified token IDs to the CPU, where the prefix index already lives."""
    if prompt.ndim != 2 or prompt.shape[0] != 1 or not prompt.shape[1] or budget < 1 or lookup_tokens < 1:
        raise ValueError("Expected one nonempty prompt and positive lookup and output limits")
    if verifier.model is not model or verifier.max_width != lookup_tokens + 1:
        raise ValueError("Mismatched native decoder")
    if not prefilled:
        verifier.reset(prompt, budget, verifier.max_width)
    check_tail = verifier.repeating_tail
    anchor = verifier.prefill[0][:, -1].argmax(-1).item()
    endings = set(eos or ())
    output = []
    steps = proposed = accepted = 0
    answer_start = 0 if thinking_budget is None else None
    if thinking_budget is not None and (not thinking_suffix or thinking_budget + len(thinking_suffix) >= budget):
        raise ValueError("Thinking mode requires a closure and an independent answer budget")
    answer_budget = budget if thinking_budget is None else budget - thinking_budget - len(thinking_suffix)
    forced_end = None
    stopped_answer_loop = False
    while len(output) < budget:
        if answer_start is None and (len(output) >= thinking_budget or forced_end):
            forced_end = forced_end or "budget"
            for token in thinking_suffix:
                anchor = verifier.verify_tokens([token])[0]
                verifier.length += 1
                steps += 1
            output.extend(thinking_suffix)
            answer_start = len(output)
            if on_tokens is not None:
                on_tokens(list(thinking_suffix))
        remaining = ((thinking_budget - len(output)) if answer_start is None
                     else (answer_start + answer_budget - len(output)))
        if remaining <= 0:
            break
        incoming, target = verifier.verify_tree(anchor, remaining)
        proposed += verifier.proposed
        steps += 1
        committed = []
        stopped = False
        for token in incoming:
            if answer_start is None and token in endings:
                forced_end = "eos"
                break
            output.append(token)
            committed.append(token)
            if answer_start is None and token == thinking_suffix[0]:
                answer_start = len(output)
            if token in endings:
                stopped = True
                break
            if answer_start is not None and len(output) == answer_start + answer_budget:
                break
        if committed and on_tokens is not None:
            on_tokens(committed)
        accepted += max(0, len(committed) - 1)
        verifier.length += len(committed)
        if stopped:
            break
        if committed:
            anchor = target[len(committed) - 1]
            if answer_start is None and stop_thinking_loop and check_tail(output, 0):
                forced_end = "repetition"
            elif (answer_start is not None and stop_answer_loop
                  and check_tail(output, answer_start)):
                stopped_answer_loop = True
                break
    stats = {"verification_steps": steps, "proposed": proposed, "accepted": accepted}
    if thinking_budget is not None:
        stats["forced_thinking_end"] = forced_end
    if stop_answer_loop:
        stats["stopped_answer_loop"] = stopped_answer_loop
    return output, stats
